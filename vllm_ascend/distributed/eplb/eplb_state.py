# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Ascend-owned extensions for the upstream EPLB state."""

import inspect
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass, fields
from datetime import timedelta
from typing import Any

import numpy as np
import torch
from torch.distributed import (
    ReduceOp,
    all_gather_object,
    all_reduce,
    irecv,
    isend,
    reduce_scatter_tensor,
)
from vllm.config.utils import hash_config_cached
from vllm.distributed import get_ep_group, get_eplb_group
from vllm.distributed import parallel_state as _parallel_state
from vllm.distributed.eplb import eplb_state as _eplb_state
from vllm.distributed.eplb.policy import AbstractEplbPolicy
from vllm.distributed.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    in_the_same_node_as,
)
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.network_utils import get_ip
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

from vllm_ascend import ascend_config
from vllm_ascend.device.hardware_profile import MoECommPolicy, get_current_hardware_profile
from vllm_ascend.distributed.eplb.eplb_communicator import AscendHixlEplbCommunicator, _HixlSession
from vllm_ascend.distributed.eplb.placement import PlacementExporter
from vllm_ascend.distributed.eplb.policy import OwnedLayerLoadStats, PreparedLoadStats
from vllm_ascend.distributed.eplb.policy.factory import create_eplb_policy
from vllm_ascend.distributed.eplb.tensor_ops import (
    build_expert_replica_routing_table,
    count_allgather_tokens,
    make_allgather_mask,
)
from vllm_ascend.utils import vllm_version_is

ASYNC_EPLB_CYCLE_COMMITTED_LOG = "Ascend async EPLB cycle committed"
_EPLB_CLOSE_TIMEOUT_SECONDS = 300
_EPLB_EVENT_POLL_SECONDS = 0.1
EXPERT_MAPPING_EP_SIZE: ContextVar[int] = ContextVar("vllm_ascend_expert_mapping_ep_size", default=1)
# ForwardContext.additional_kwargs key holding one gathered AllGather source
# mask per micro-batch. Read directly rather than through _EXTRA_CTX: the
# proxy cannot create the list atomically, which DBO needs.
_ALLGATHER_SOURCE_MASK_SLOTS = "eplb_allgather_source_mask_slots"


@contextmanager
def _configured_upstream_policy(name: str, policy: AbstractEplbPolicy | None) -> Iterator[None]:
    """Expose an Ascend policy only while upstream initializes its state."""
    if not vllm_version_is("0.34.0"):
        yield
        return
    policies: dict[str, Any] = _eplb_state.EPLB_POLICIES
    if policy is None or name in policies:
        yield
        return
    policies[name] = policy
    try:
        yield
    finally:
        policies.pop(name)


def _upstream_from_mapping_accepts_valid_expert_count() -> bool:
    """Return whether the selected vLLM uses the release mapping contract."""
    return "num_valid_physical_experts" in inspect.signature(_eplb_state.EplbState.from_mapping).parameters


def _get_pp_topology() -> tuple[int, int, Any | None]:
    if getattr(_parallel_state, "_PP", None) is None and get_pp_group is _parallel_state.get_pp_group:
        return 0, 1, None
    try:
        pp_group = get_pp_group()
    except AssertionError:
        return 0, 1, None
    return pp_group.rank_in_group, pp_group.world_size, getattr(pp_group, "cpu_group", None)


@dataclass
class _ModelLoadSnapshot:
    """Frozen device-side load samples and placement snapshot for one model."""

    samples: torch.Tensor
    physical_to_logical_map: torch.Tensor
    local_slot_start: int
    local_slot_count: int
    generation: int
    num_layers: int
    num_logical_experts: int
    num_physical_experts: int
    num_expert_groups: int
    is_local_slice: bool
    sample_counts: np.ndarray | None = None
    is_binned: bool = False


@dataclass
class _SnapshotBufferLease:
    """Buffer lease owned by one foreground-frozen EPLB snapshot."""

    sample_buffers: dict[str, torch.Tensor]
    p2l_buffers: dict[str, torch.Tensor]
    released: threading.Event
    ack_event: Any = None
    capture_fence_failed: bool = False


@dataclass(frozen=True)
class _EplbProcessGroups:
    cpu_group: torch.distributed.ProcessGroup | None
    device_group: torch.distributed.ProcessGroup | None

    @classmethod
    def capture(cls, coordinator: Any) -> "_EplbProcessGroups":
        return cls(getattr(coordinator, "cpu_group", None), getattr(coordinator, "device_group", None))

    def was_replaced(self) -> bool:
        current = _get_eplb_group_safe()
        return current is not None and current.cpu_group is not self.cpu_group


@dataclass
class _AsyncStatsSnapshot:
    """One foreground-frozen EPLB snapshot awaiting background reduction."""

    model_snapshots: dict[str, _ModelLoadSnapshot]
    included_step_count: int
    num_gpus: int
    num_nodes: int
    ft_reset_epoch: int
    use_owner_shard: bool
    lease: _SnapshotBufferLease | None = None
    ready_event: Any = None
    groups: _EplbProcessGroups | None = None


@dataclass(frozen=True)
class _AsyncEplbCycle:
    snapshot: _AsyncStatsSnapshot | None
    groups: _EplbProcessGroups
    ft_reset_epoch: int


def _get_eplb_group_safe() -> Any | None:
    try:
        return get_eplb_group()
    except (AssertionError, AttributeError, RuntimeError):
        return None


def _get_group_rank_and_size(group: Any) -> tuple[int, int] | None:
    if group is None:
        return None
    rank_fn = getattr(group, "rank", None)
    size_fn = getattr(group, "size", None)
    if not callable(rank_fn) or not callable(size_fn):
        return None
    return int(rank_fn()), int(size_fn())


def _resolve_local_expert_slice(model_state: Any, window_width: int) -> tuple[int, int, bool]:
    moe_layers = getattr(getattr(model_state, "model", None), "moe_layers", None)
    if not moe_layers:
        return 0, window_width, False
    layers = list(moe_layers)
    if not layers:
        return 0, window_width, False
    first_state = getattr(layers[0], "eplb_state", None)
    if not isinstance(first_state, AscendEplbLayerState):
        return 0, window_width, False
    start = int(first_state.local_expert_start)
    count = int(first_state.local_expert_count)
    if start < 0 or count <= 0 or start + count > window_width:
        return 0, window_width, False
    for layer in layers[1:]:
        layer_state = getattr(layer, "eplb_state", None)
        if not isinstance(layer_state, AscendEplbLayerState):
            return 0, window_width, False
        if int(layer_state.local_expert_start) != start or int(layer_state.local_expert_count) != count:
            return 0, window_width, False
    return start, count, True


def _wait_device_event_on_current_stream(event: Any, device: torch.device) -> None:
    if event is None or device.type == "cpu":
        return
    torch.accelerator.current_stream().wait_event(event)


def _record_device_event(stream: Any, device: torch.device) -> Any:
    if device.type == "cpu":
        return None
    event = torch.Event()
    event.record(stream)
    return event


def _acquire_snapshot_pinned_cpu_buffer(
    model_state: Any,
    attr_name: str,
    shape: tuple[int, ...] | torch.Size,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Reuse a pinned CPU staging buffer for snapshot D2H copies."""
    buf = getattr(model_state, attr_name, None)
    target_shape = tuple(shape)
    if (
        isinstance(buf, torch.Tensor)
        and not buf.is_inference()
        and tuple(buf.shape) == target_shape
        and buf.dtype == dtype
        and buf.is_cpu
    ):
        return buf
    with torch.inference_mode(False):
        buf = torch.empty(target_shape, dtype=dtype, device="cpu")
        if PIN_MEMORY:
            with suppress(RuntimeError):
                buf = buf.pin_memory()
    setattr(model_state, attr_name, buf)
    return buf


def _copy_snapshot_tensor_to_cpu(
    model_state: Any,
    attr_name: str,
    src: torch.Tensor,
) -> tuple[torch.Tensor, bool]:
    if src.numel() == 0:
        with torch.inference_mode(False):
            return torch.empty(src.shape, dtype=src.dtype, device="cpu"), False
    dst = _acquire_snapshot_pinned_cpu_buffer(model_state, attr_name, src.shape, src.dtype)
    dst.copy_(src, non_blocking=src.device.type != "cpu")
    return dst, src.device.type != "cpu"


class AscendEplbLayerState(_eplb_state.EplbLayerState):
    """EPLB layer state with a graph-stable replica routing table."""

    def __init__(self) -> None:
        super().__init__()
        self.expert_replica_routing_table: torch.Tensor | None = None
        self.allgather_expert_replica_routing_table: torch.Tensor | None = None
        self.allgather_record_tensor: torch.Tensor | None = None
        self.allgather_source_is_padding: torch.Tensor | None = None
        self.local_expert_start = 0
        self.local_expert_count = 0
        self.load_recording_enabled = True

    @classmethod
    def from_upstream(
        cls,
        state: _eplb_state.EplbLayerState,
    ) -> "AscendEplbLayerState":
        ascend_state = cls()
        for field in fields(_eplb_state.EplbLayerState):
            setattr(ascend_state, field.name, getattr(state, field.name))
        if ascend_state.expert_load_view is not None:
            ascend_state._set_local_expert_range(ascend_state.expert_load_view)
        return ascend_state

    def _set_local_expert_range(self, expert_load_view: torch.Tensor) -> None:
        ep_group = get_ep_group()
        num_physical_experts = expert_load_view.shape[-1]
        if num_physical_experts % ep_group.world_size:
            raise ValueError("The number of physical experts must be divisible by EP size")
        self.local_expert_count = num_physical_experts // ep_group.world_size
        self.local_expert_start = ep_group.rank_in_group * self.local_expert_count

    def set_layer_state(
        self,
        moe_layer_idx: int,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        super().set_layer_state(
            moe_layer_idx,
            expert_load_view,
            logical_to_physical_map,
            logical_replica_count,
        )
        self._set_local_expert_range(expert_load_view)
        self.refresh_expert_replica_routing_table()

    def record_load(
        self,
        expert_tokens: torch.Tensor | None,
        group_list_type: int,
        *,
        topk_ids: torch.Tensor,
        num_source_tokens: int,
        is_sequence_parallel: bool = False,
        all_gather_mask: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """Record MRV2 load, constructing and gathering source eligibility when needed."""
        if not self.load_recording_enabled:
            return
        local_load = None
        if all_gather_mask is not None:
            assert self.num_unpadded_tokens_tensors is not None and self.should_record_tensor is not None
            num_unpadded_tokens = self.num_unpadded_tokens_tensors[dbo_current_ubatch_id()]
            # Every MoE layer of this model derives the same mask from the same
            # per-forward inputs, so gathering it in each one repeats a
            # collective as many times as the model has MoE layers. Hold it on
            # the forward context, which lives exactly as long as the mask is
            # valid: warmup, graph capture and draft forwards each enter their
            # own, and none of them passes through the EPLB controller.
            # ``setdefault`` because DBO runs its micro-batches on two threads
            # that share one context, and a lost list would leave the ranks
            # gathering a different number of times.
            ubatch = dbo_current_ubatch_id()
            forward_context = get_forward_context()
            slots = forward_context.additional_kwargs.setdefault(
                _ALLGATHER_SOURCE_MASK_SLOTS,
                [None] * len(self.num_unpadded_tokens_tensors),
            )
            token_mask = slots[ubatch]
            if token_mask is None:
                is_padding = self.allgather_source_is_padding
                if is_padding is None:
                    is_padding = getattr(forward_context, "is_padding", None)
                token_mask = make_allgather_mask(
                    num_source_tokens,
                    num_unpadded_tokens,
                    self.should_record_tensor,
                    is_padding=is_padding,
                    tp_size=get_tensor_model_parallel_world_size() if is_sequence_parallel else 1,
                    tp_rank=get_tensor_model_parallel_rank() if is_sequence_parallel else 0,
                )
                token_mask = all_gather_mask(token_mask)
                slots[ubatch] = token_mask
            local_load = count_allgather_tokens(topk_ids, token_mask, self.local_expert_start, self.local_expert_count)
            assert self.allgather_record_tensor is not None
            torch.maximum(
                self.allgather_record_tensor,
                token_mask.any().to(torch.int32),
                out=self.allgather_record_tensor,
            )
        if expert_tokens is None:
            raise RuntimeError("MRV2 EPLB requires operator-provided expert counts")
        expert_load_view = self.expert_load_view
        record_enabled = self.should_record_tensor
        if local_load is not None:
            expert_tokens = local_load
            assert self.allgather_record_tensor is not None
            record_enabled = self.allgather_record_tensor > 0
            group_list_type = 1
        if expert_load_view is None or record_enabled is None:
            raise RuntimeError("MRV2 EPLB load-recording state is not initialized")
        if expert_tokens.numel() != self.local_expert_count:
            raise RuntimeError(
                "MoE expert count does not match local EPLB experts: "
                f"{expert_tokens.numel()} != {self.local_expert_count}"
            )
        torch.ops.vllm.ascend_eplb_record_expert_tokens(
            expert_tokens,
            expert_load_view,
            record_enabled,
            group_list_type,
            self.local_expert_start,
        )

    def refresh_expert_replica_routing_table(self) -> None:
        logical_to_physical_map = self.logical_to_physical_map
        logical_replica_count = self.logical_replica_count
        if logical_to_physical_map is None or logical_replica_count is None:
            raise RuntimeError("Cannot build the replica routing table before EPLB layer state is initialized.")

        new_routing_table = build_expert_replica_routing_table(
            logical_to_physical_map,
            logical_replica_count,
            get_ep_group().rank_in_group,
        )
        if (
            self.expert_replica_routing_table is not None
            and self.expert_replica_routing_table.shape == new_routing_table.shape
        ):
            self.expert_replica_routing_table.copy_(
                new_routing_table,
                non_blocking=True,
            )
        else:
            self.expert_replica_routing_table = new_routing_table
        if get_current_hardware_profile().moe_comm_policy is MoECommPolicy.CAPACITY_AND_WORLD_SIZE:
            common_table = build_expert_replica_routing_table(logical_to_physical_map, logical_replica_count, ep_rank=0)
            if self.allgather_expert_replica_routing_table is None:
                self.allgather_expert_replica_routing_table = common_table
            else:
                self.allgather_expert_replica_routing_table.copy_(common_table, non_blocking=True)


def refresh_model_routing_tables(
    model_state: Any,
    layer_idx: int | None = None,
) -> None:
    """Refresh every routing table, or one table after an async commit."""
    layers = list(model_state.model.moe_layers)
    selected_layers = enumerate(layers) if layer_idx is None else ((layer_idx, layers[layer_idx]),)
    for _, layer in selected_layers:
        layer_state = layer.eplb_state
        if isinstance(layer_state, AscendEplbLayerState):
            layer_state.refresh_expert_replica_routing_table()
    if hasattr(model_state, "_allgather_physical_map"):
        current_map = model_state.physical_to_logical_map
        # Async layer refreshes follow changed-layer commits. Comparing the
        # device maps here would synchronize the foreground inference stream.
        if layer_idx is not None or not torch.equal(current_map, model_state._allgather_physical_map):
            if model_state._allgather_physical_map.shape == current_map.shape:
                model_state._allgather_physical_map.copy_(current_map)
            else:
                model_state._allgather_physical_map = current_map.clone()
            model_state.expert_load_pass.zero_()
            model_state.expert_load_window.zero_()
            if hasattr(model_state, "_load_mapping_generation"):
                model_state._load_mapping_generation += 1


def _raise_if_async_worker_stopped(state: Any) -> None:
    worker = getattr(state, "async_worker", None)
    if worker is not None and not worker.is_alive():
        error = RuntimeError("EPLB background worker terminated unexpectedly")
        session = getattr(state, "_hixl_session", None)
        if session is not None:
            # Device/stream setup can fail before the migration loop is entered.
            session._error = session._error or error
            session._usable = False
            state.raise_if_close_failed()
        raise error


class AscendEplbState(_eplb_state.EplbState):
    """Keep Ascend routing and load-recording state around upstream EPLB."""

    cuda_device_index: int | None
    device_index: int | None
    async_worker: threading.Thread | None

    def __init__(
        self,
        parallel_config,
        device: torch.device,
        policy: AbstractEplbPolicy | None = None,
    ) -> None:
        self._configured_policy = policy
        super().__init__(parallel_config, device)
        if policy is not None:
            self.policy = policy
        self.static_mode = False
        self._has_fresh_recorded_load = False
        self._is_load_sampling_step = False
        self._should_collect_local_load = False
        self.allgather_record_tensor: torch.Tensor | None = None
        self._uses_phase_filter = False
        # Main creates and resets this event in the upstream worker lifecycle.
        self._stop_async = threading.Event() if vllm_version_is("0.34.0") else self.async_worker_stop
        self._suspended = False
        self._close_error: Exception | None = None
        self._hixl_session: _HixlSession | None = None
        self._exporter: PlacementExporter | None = None
        self._placement_model_roles: dict[str, str] = {}
        self._last_included_load_steps: torch.Tensor | None = None
        self._pending_async_stats_snapshot: _AsyncStatsSnapshot | None = None
        self._snapshot_lock = threading.RLock()
        self._async_cycle_lock = threading.Lock()
        self._ft_recovering = False
        self._ft_retired_epoch = -1
        self._reusable_snapshot_lease: _SnapshotBufferLease | None = None
        self._active_snapshot_lease: _SnapshotBufferLease | None = None
        # vLLM main renamed ``EplbState.cuda_device_index`` to ``device_index``
        # (and passes it to EplbModelState on add_model), so keep both lanes
        # pointing at the attribute upstream actually reads.
        if self.device_index is None:
            with suppress(RuntimeError):
                self.device_index = torch.accelerator.current_device_index()

    def register_static_log_model(
        self,
        model: Any,
        model_config: Any,
        load_buf: torch.Tensor,
        p2l: torch.Tensor,
        l2p: torch.Tensor,
        rep: torch.Tensor,
        model_name: str | None = None,
    ) -> None:
        self.static_mode, self.is_async = True, False
        self.expert_rearrangement_step_interval = sys.maxsize
        ubatches = max(1, int(getattr(self.parallel_config, "num_ubatches", 1) or 1))
        unpadded = [torch.zeros((), dtype=torch.int32, device=self.device) for _ in range(ubatches)]
        self._propagate_shared_tensors(model, unpadded)
        if self.should_record_tensor is not None:
            self.should_record_tensor.fill_(False)
        self._should_record_value = False
        self.model_states[hash_config_cached(model_config)] = _eplb_state.EplbModelState(
            physical_to_logical_map=p2l,
            physical_to_logical_map_buffer=p2l,
            logical_to_physical_map=l2p,
            logical_replica_count=rep,
            expert_load_pass=load_buf,
            expert_load_pass_buffer=load_buf,
            expert_load_window=load_buf.unsqueeze(0).clone(),
            last_expert_load=torch.empty((0, 0), dtype=torch.int64, device=self.device),
            model_name=model_name or model_config.model,
            model=model,
            expert_buffer=None,
            rebalanced=False,
            eplb_stats=None,
            device_index=self.device_index,
            communicator=None,  # type: ignore[arg-type]
            num_unpadded_tokens_tensors=unpadded,
        )

    def create_policy(self) -> AbstractEplbPolicy:
        if self._configured_policy is not None:
            return self._configured_policy
        policy_name = self.parallel_config.eplb_config.policy or "stair"
        config = ascend_config._ASCEND_CONFIG
        stair_config = config.eplb_config.stair_config if config is not None else ascend_config.StairConfig()
        return create_eplb_policy(policy_name, stair_config)

    @property
    def uses_custom_load_stats(self) -> bool:
        """Whether the selected policy transforms temporal load samples."""
        return callable(getattr(getattr(self, "policy", None), "prepare_local_load_stats", None))

    @property
    def _tracks_load_sample_axis(self) -> bool:
        return self.uses_custom_load_stats or getattr(self, "_exporter", None) is not None

    def add_model(self, model, model_config, model_name: str | None = None) -> None:
        """Build the EP-aware layout and initialize custom load statistics."""
        if self._hixl_session is not None:
            raise RuntimeError("Cannot add EPLB models after HIXL initialization")
        token = EXPERT_MAPPING_EP_SIZE.set(get_ep_group().world_size)
        try:
            with _configured_upstream_policy(
                self.parallel_config.eplb_config.policy,
                self._configured_policy,
            ):
                super().add_model(model, model_config, model_name=model_name)
        finally:
            EXPERT_MAPPING_EP_SIZE.reset(token)
        # Snapshot the placement for every profile, not just AllGather. The load
        # history is keyed by physical slot, so a committed rearrangement that
        # moves a different logical expert into a slot invalidates it, and
        # refresh_model_routing_tables needs the previous placement to notice.
        # Seeding here rather than on first use also covers the first commit,
        # which already carries the new mapping by the time the tables refresh.
        key = hash_config_cached(model_config)
        model_state = self.model_states[key]
        model_state._allgather_physical_map = model_state.physical_to_logical_map.clone()
        if self._tracks_load_sample_axis:
            self._initialize_load_stats_state(model_state)
        role = "draft" if model_name is not None else "target"
        roles = getattr(self, "_placement_model_roles", None)
        if roles is None:
            roles = {}
            self._placement_model_roles = roles
        roles[key] = role
        exporter = getattr(self, "_exporter", None)
        if exporter is not None and exporter.is_stage_leader:
            with gpu_sync_allowed():
                model_state._placement_export_map = model_state.physical_to_logical_map.to("cpu", copy=True)
            model_state._on_placement_layer_committed = lambda r=role: exporter.mark_committed(r)

    def enable_placement_export(self, path: str) -> None:
        if getattr(self, "model_states", None):
            raise RuntimeError("EPLB placement export must be configured before registering models.")
        if not torch.distributed.is_initialized():
            raise RuntimeError("EPLB placement export requires initialized distributed worker groups.")
        ep_group = get_ep_group()
        pp_rank, pp_size, _ = _get_pp_topology()
        if ep_group.world_size * pp_size != torch.distributed.get_world_size():
            raise ValueError("EPLB placement export requires one EP group per PP stage covering all worker ranks.")
        self._placement_model_roles = {}
        self._exporter = PlacementExporter(
            ep_size=ep_group.world_size,
            pp_rank=pp_rank,
            pp_size=pp_size,
            is_stage_leader=ep_group.rank_in_group == 0,
            path=path,
        )

    def _get_role_model_state(self, role: str) -> Any | None:
        roles = getattr(self, "_placement_model_roles", {})
        return next((ms for key, ms in self.model_states.items() if roles.get(key) == role), None)

    def _build_local_role_entry(self, role: str) -> dict[str, Any] | None:
        ms = self._get_role_model_state(role)
        export_map = None if ms is None else getattr(ms, "_placement_export_map", None)
        if ms is None or export_map is None:
            return None
        num_logical = int(ms.model.num_logical_experts)
        return {
            "num_logical_experts": num_logical,
            "num_redundant_experts": int(ms.model.num_physical_experts) - num_logical,
            "physical_to_logical_map": export_map.tolist(),
        }

    def setup_pp_placement_export(self) -> None:
        exporter = getattr(self, "_exporter", None)
        if exporter is None or not exporter.is_stage_leader:
            return
        pp_rank, pp_size, pp_cpu_group = _get_pp_topology()
        if pp_size <= 1 or exporter._listener is not None or exporter._endpoint is not None:
            return
        if pp_cpu_group is None:
            raise RuntimeError("PP CPU group is required for multi-stage EPLB placement export.")
        endpoint = exporter.start_pp_listener(get_ip()) if pp_rank == 0 else None
        local_stage = {
            "pp_rank": pp_rank,
            "target": self._build_local_role_entry("target"),
            "draft": self._build_local_role_entry("draft"),
            "endpoint": endpoint,
        }
        gathered: list[Any] = [None] * pp_size
        all_gather_object(gathered, local_stage, group=pp_cpu_group)
        same_node = False
        with suppress(Exception):
            same_node_flags = in_the_same_node_as(pp_cpu_group, 0)
            same_node = pp_rank != 0 and bool(same_node_flags[pp_rank])
        exporter.configure_pp_stages(gathered, same_node)

    def _compute_model_window_ratio_stats(
        self,
        model_state: Any | None,
        included_steps: torch.Tensor | None = None,
    ) -> tuple[float, int] | None:
        window = None if model_state is None else getattr(model_state, "expert_load_window", None)
        if window is None:
            return None
        ep_group = get_ep_group()
        ep_size = ep_group.world_size
        if ep_size < 1 or window.shape[-1] % ep_size != 0:
            return None
        slots = window.shape[-1] // ep_size
        local_slice = slice(ep_group.rank_in_group * slots, (ep_group.rank_in_group + 1) * slots)
        if included_steps is not None:
            if included_steps.numel() == 0:
                return None
            phys_slots = self._physical_load_sample_slots[included_steps]
            local_load = torch.zeros(
                (included_steps.numel(), window.shape[1]), dtype=torch.float32, device=window.device
            )
            mask = phys_slots >= 0
            if mask.any():
                selected = window.index_select(0, phys_slots[mask].to(window.device))[:, :, local_slice]
                local_load[mask.to(window.device)] = selected.sum(dim=-1, dtype=torch.float32)
        else:
            local_load = window[:, :, local_slice].sum(dim=-1, dtype=torch.float32)
        if ep_size == 1:
            with gpu_sync_allowed():
                count = int((local_load > 0).sum().item())
            return (float(count), count) if count > 0 else None
        eplb_group = get_eplb_group()
        group = (
            eplb_group.cpu_group
            if local_load.is_cpu and getattr(eplb_group, "cpu_group", None) is not None
            else eplb_group.device_group
        )
        max_load, sum_load = local_load.clone(), local_load.clone()
        all_reduce(max_load, op=ReduceOp.MAX, group=group)
        all_reduce(sum_load, op=ReduceOp.SUM, group=group)
        mean_load = sum_load / float(ep_size)
        valid = mean_load > 0
        ratios = torch.where(valid, max_load.double() / mean_load.double().clamp_min(1e-12), 0.0)
        with gpu_sync_allowed():
            ratio_sum, valid_count = torch.stack((ratios.sum(), valid.sum().double())).tolist()
        count = int(valid_count)
        return (float(ratio_sum), count) if count > 0 else None

    def _maybe_evaluate_and_export_placement(self, included_steps: torch.Tensor | None = None) -> None:
        exporter = getattr(self, "_exporter", None)
        if exporter is None:
            return
        target_stats = self._compute_model_window_ratio_stats(self._get_role_model_state("target"), included_steps)
        draft_stats = self._compute_model_window_ratio_stats(self._get_role_model_state("draft"), included_steps)
        if target_stats is None and draft_stats is None:
            return
        if not exporter.is_stage_leader:
            if exporter.pp_size == 1 and target_stats is not None:
                ratio = target_stats[0] / target_stats[1]
                if exporter.min_peak_to_mean_ratio is None or ratio < exporter.min_peak_to_mean_ratio:
                    exporter.min_peak_to_mean_ratio = ratio
            return
        try:
            exporter.publish_evaluation(
                target_stats=target_stats,
                target_entry=self._build_local_role_entry("target"),
                draft_stats=draft_stats,
                draft_entry=self._build_local_role_entry("draft"),
            )
        except (OSError, EOFError, ValueError):
            logger.exception("Could not export committed EPLB placement")

    def _propagate_shared_tensors(self, model, num_unpadded_tokens_tensors) -> None:
        super()._propagate_shared_tensors(model, num_unpadded_tokens_tensors)
        if get_current_hardware_profile().moe_comm_policy is not MoECommPolicy.CAPACITY_AND_WORLD_SIZE:
            return
        if self.should_record_tensor is None:
            return
        if self.allgather_record_tensor is None:
            self.allgather_record_tensor = torch.full((), -1, dtype=torch.int32, device=self.device)
        for layer in model.moe_layers:
            if isinstance(layer.eplb_state, AscendEplbLayerState):
                layer.eplb_state.allgather_record_tensor = self.allgather_record_tensor

    def wait_for_rearrangement(self, stream) -> _AsyncEplbCycle | None:
        """Claim the task and consume its wakeup under the publication lock."""
        while not self._stop_async.is_set():
            if not self.rearrange_event._recorded.wait(_EPLB_EVENT_POLL_SECONDS):
                continue
            with self._get_snapshot_lock():
                if self._stop_async.is_set():
                    break
                if not self.rearrange_event._recorded.is_set():
                    continue
                snapshot = self._pop_pending_async_load_snapshot()
                self.rearrange_event.wait(stream=stream)
                if snapshot is not None and snapshot.groups is not None:
                    return _AsyncEplbCycle(snapshot, snapshot.groups, snapshot.ft_reset_epoch)
                current_groups = _EplbProcessGroups.capture(get_eplb_group())
                return _AsyncEplbCycle(snapshot, current_groups, self.ft_reset_epoch)
        return None

    def begin_async_ft_recovery(self) -> None:
        self._ft_recovering = True
        self._ft_retired_epoch = self.ft_reset_epoch
        with self._get_snapshot_lock():
            snapshot = self._pop_pending_async_load_snapshot()
            if snapshot is not None:
                self._release_snapshot_lease(snapshot.lease)
            self.rearrange_event._recorded.clear()

    def wait_for_async_ft_quiescence(self, timeout: float) -> None:
        """Wait for the old cycle before recovery replaces its communication groups."""
        if not self._async_cycle_lock.acquire(timeout=timeout):
            raise TimeoutError("EPLB worker still using its communication groups during FT recovery")
        try:
            with self._get_snapshot_lock():
                self._active_snapshot_lease = None
                self._reusable_snapshot_lease = None
            for model_state in self.model_states.values():
                model_state.pending_result = None
                model_state.__dict__.pop("_eplb_ready_work", None)
                model_state.__dict__.pop("_eplb_ready_flag", None)
        finally:
            self._async_cycle_lock.release()

    def end_async_ft_recovery(self) -> None:
        self._ft_recovering = False

    def async_cycle_is_current(self, epoch: int) -> bool:
        stop_event = getattr(self, "_stop_async", None)
        return (
            getattr(self, "ft_reset_epoch", 0) == epoch
            and not getattr(self, "_ft_recovering", False)
            and not (stop_event is not None and stop_event.is_set())
        )

    def stop_async_loop(self) -> None:
        worker = self.async_worker
        if worker is None:
            return
        _raise_if_async_worker_stopped(self)
        # Acknowledge pending results before stopping a worker waiting for consumption.
        self.drain_async()
        self._stop_async.set()
        worker.join(timeout=_EPLB_CLOSE_TIMEOUT_SECONDS)
        if worker.is_alive():
            raise TimeoutError("EPLB background worker could not be stopped; worker must terminate")
        self.async_worker = None

    def close(self) -> None:
        """Close EPLB while its CPU groups and NPU mappings are still alive."""
        self.raise_if_close_failed()
        try:
            self._suspended = True
            self.stop_async_loop()
            exporter = getattr(self, "_exporter", None)
            if exporter is not None:
                exporter.close()
            if self._hixl_session is not None:
                self._hixl_session.close()
        except Exception as error:
            self._close_error = error
            self.raise_if_close_failed()

    def raise_if_close_failed(self) -> None:
        if self._hixl_session is not None and self._hixl_session._error is not None:
            self._close_error = self._hixl_session._error
        if self._close_error is not None:
            logger.error("EPLB cleanup failed; terminating the worker: %s", self._close_error)
            # Ordinary RPC exceptions are caught by the upstream worker loop.
            # SystemExit reaches its process-death monitor and engine shutdown.
            raise SystemExit(
                "EPLB cleanup failed; worker must terminate before releasing registered memory"
            ) from self._close_error

    def start_async_loop(self, *args, **kwargs) -> None:
        if not self._suspended:
            communicators = {
                key: model_state.communicator
                for key, model_state in self.model_states.items()
                if isinstance(model_state.communicator, AscendHixlEplbCommunicator)
            }
            if communicators and self._hixl_session is None:
                self._hixl_session = _HixlSession(next(iter(communicators.values()))._cpu_group)
                self._hixl_session.initialize(communicators)
            if self._hixl_session is not None:
                self._hixl_session.check_usable()
            super().start_async_loop(*args, **kwargs)

    def _initialize_load_stats_state(self, model_state: Any) -> None:
        model_state._last_committed_mean_ratios = np.full(
            model_state.model.num_moe_layers,
            np.nan,
        )
        model_state._load_mapping_generation = 0
        model_state._observed_load_mapping_generation = 0
        if hasattr(self, "_local_load_collection_mask"):
            return
        self._local_load_collection_mask = torch.zeros(
            self.expert_load_window_size,
            dtype=torch.int32,
            device="cpu",
        )
        self._physical_load_sample_slots = torch.full(
            (self.expert_load_window_size,),
            -1,
            dtype=torch.long,
            device="cpu",
        )
        self._num_recorded_load_steps = 0
        self._load_stats_window_start_index = 0
        self._load_stats_window_write_index = 0

    def get_rank_node_ids(self) -> np.ndarray:
        """Return cached node ordinals in stage-local EPLB rank order."""
        rank_node_ids = getattr(self, "_rank_node_ids", None)
        if rank_node_ids is not None:
            return rank_node_ids

        cpu_group = get_eplb_group().cpu_group
        num_ranks = cpu_group.size()
        rank_node_ids = np.full(num_ranks, -1, dtype=np.int64)
        next_node_id = 0
        for source_rank in range(num_ranks):
            if rank_node_ids[source_rank] >= 0:
                continue
            same_node = np.asarray(
                in_the_same_node_as(cpu_group, source_rank),
                dtype=bool,
            )
            if same_node.shape != (num_ranks,) or not same_node[source_rank]:
                raise RuntimeError("EPLB node discovery returned an invalid rank mask")
            rank_node_ids[same_node] = next_node_id
            next_node_id += 1
        self._rank_node_ids = rank_node_ids
        return rank_node_ids

    def _clear_load_sample_slots(self) -> None:
        self._local_load_collection_mask.zero_()
        self._physical_load_sample_slots.fill_(-1)
        self._num_recorded_load_steps = 0
        self._load_stats_window_start_index = 0
        self._load_stats_window_write_index = 0

    def reset_load_sampling_window(self) -> None:
        """Reset host sampling metadata after recovery clears the device window."""
        if hasattr(self, "_local_load_collection_mask"):
            self._clear_load_sample_slots()
        self._last_included_load_steps = None
        self._has_fresh_recorded_load = False
        self._is_load_sampling_step = False
        self._should_collect_local_load = False

    def _discard_samples_from_old_mapping(self) -> None:
        mapping_changed = any(
            state._load_mapping_generation != state._observed_load_mapping_generation
            for state in self.model_states.values()
        )
        if not mapping_changed:
            return
        self._clear_load_sample_slots()
        for state in self.model_states.values():
            state._observed_load_mapping_generation = state._load_mapping_generation

    def _ordered_load_step_indices(self) -> torch.Tensor:
        indices = torch.arange(self.expert_load_window_size, dtype=torch.long)
        return (indices + self._load_stats_window_start_index) % self.expert_load_window_size

    @staticmethod
    def _map_physical_stats_to_logical(
        model_state: Any,
        physical_stats: PreparedLoadStats,
        *,
        physical_to_logical_map: torch.Tensor | None = None,
        local_slot_start: int = 0,
        local_slot_count: int | None = None,
    ) -> PreparedLoadStats:
        values = physical_stats.values
        num_logical_experts = model_state.model.num_logical_experts
        p2l = model_state.physical_to_logical_map if physical_to_logical_map is None else physical_to_logical_map
        if local_slot_count is not None:
            p2l = p2l[:, local_slot_start : local_slot_start + local_slot_count]
        invalid_expert = torch.full_like(p2l, num_logical_experts)
        logical_indices = torch.where(
            p2l >= 0,
            p2l,
            invalid_expert,
        ).to(device=values.device, dtype=torch.long)
        logical_values = values.new_zeros((*values.shape[:-1], num_logical_experts + 1))
        if values.ndim > logical_indices.ndim:
            logical_indices = logical_indices.unsqueeze(0).expand(values.shape[0], -1, -1)
        logical_values.scatter_add_(
            -1,
            logical_indices,
            values,
        )
        return PreparedLoadStats(logical_values[..., :-1], physical_stats.sample_counts)

    def step(
        self,
        is_dummy: bool = False,
        is_profile: bool = False,
        log_stats: bool = False,
    ) -> None:
        """Advance the custom time axis alongside the upstream load window."""
        self.raise_if_close_failed()
        if self._hixl_session is not None:
            _raise_if_async_worker_stopped(self)
        is_sampling = getattr(self, "_is_load_sampling_step", False) and not is_profile
        should_collect = getattr(self, "_should_collect_local_load", False)
        allgather_record = getattr(self, "allgather_record_tensor", None)
        if is_sampling and allgather_record is not None:
            if is_dummy or getattr(self, "_uses_phase_filter", False):
                # A source-idle owner can still execute remote tokens. The
                # device decision also preserves phase filtering under replay.
                gathered = int(allgather_record.item())
                if gathered >= 0:
                    should_collect = gathered != 0
                    if should_collect:
                        is_dummy = False
            if not is_dummy and should_collect:
                self._has_fresh_recorded_load = True
        elif is_dummy and allgather_record is None and self._should_record_value:
            # Operator-counted paths (MC2, FusedMC2 and All2All) have no
            # gathered decision, and a dummy forward never passes through the
            # controller, so ``should_collect`` holds the cleared value here.
            # An idle DP rank still dispatches the tokens the other ranks
            # sent, and its experts execute them: the execute_dummy_batch
            # forward keeps the record gate alive, so the counts sit in
            # ``expert_load_pass`` while the host mirror holds the very gate
            # they were recorded under. Passing the dummy step upstream would
            # zero the pass and drop that load; keep it and mark the slot
            # complete instead. The fresh-load flag stays off, so a group
            # where no rank executed real tokens never rearranges on this
            # data.
            is_dummy = False
            is_sampling = True
            should_collect = True
        is_sampling = is_sampling and not is_dummy
        self._is_load_sampling_step = False
        self._should_collect_local_load = False
        if self._tracks_load_sample_axis:
            self._discard_samples_from_old_mapping()
            if not is_profile:
                index = self._load_stats_window_write_index
                has_sample = is_sampling and should_collect
                self._local_load_collection_mask[index] = has_sample
                self._physical_load_sample_slots[index] = self.expert_load_window_step if has_sample else -1
                if self._num_recorded_load_steps < self.expert_load_window_size:
                    self._num_recorded_load_steps += 1
                else:
                    self._load_stats_window_start_index = (
                        self._load_stats_window_start_index + 1
                    ) % self.expert_load_window_size
                self._load_stats_window_write_index = (index + 1) % self.expert_load_window_size
        super().step(
            is_dummy=is_dummy,
            is_profile=is_profile,
            log_stats=log_stats,
        )

    def _sync_load_pass(self, *args: Any, **kwargs: Any) -> list[torch.Tensor]:
        """Observability hook point; upstream owns the behaviour.

        Upstream ``EplbState.step`` calls this only on balancedness logging
        steps and uses the returned, already reduced load pass. The metric
        provider can only hook ``vllm_ascend`` symbols, so this pass-through
        override exists solely to expose that call point to it.
        """
        widths = {ms.expert_load_pass.shape[1] for ms in self.model_states.values()}
        if len(widths) > 1:
            return [self._allreduce_list([ms.expert_load_pass.clone()])[0] for ms in self.model_states.values()]
        return super()._sync_load_pass(*args, **kwargs)

    def _resolve_included_load_steps(self) -> torch.Tensor | None:
        if not hasattr(self, "_local_load_collection_mask"):
            return None
        self._discard_samples_from_old_mapping()
        if self._num_recorded_load_steps == 0:
            return torch.empty(0, dtype=torch.long)
        group = get_eplb_group()
        step_indices = self._ordered_load_step_indices()
        rank_counts = self._local_load_collection_mask[step_indices].clone()
        cpu_group = getattr(group, "cpu_group", None)
        if cpu_group is not None:
            all_reduce(rank_counts, group=cpu_group)
        else:
            dev_counts = rank_counts.to(self.device)
            all_reduce(dev_counts, group=group.device_group)
            with gpu_sync_allowed():
                rank_counts = dev_counts.cpu()
        return step_indices[rank_counts > 0]

    def _resolve_fresh_and_included_load_steps(self, *, check_fresh: bool) -> tuple[bool, torch.Tensor | None]:
        """Coalesce freshness gating and step-mask reduction into one collective."""
        if not hasattr(self, "_local_load_collection_mask"):
            has_fresh = self._has_global_fresh_recorded_load() if check_fresh else True
            return has_fresh, None
        self._discard_samples_from_old_mapping()
        step_indices = self._ordered_load_step_indices()
        payload = torch.zeros(1 + self.expert_load_window_size, dtype=torch.int32, device="cpu")
        payload[0] = int(getattr(self, "_has_fresh_recorded_load", True)) if check_fresh else 1
        if self._num_recorded_load_steps > 0:
            payload[1:] = self._local_load_collection_mask[step_indices]

        group = get_eplb_group()
        cpu_group = getattr(group, "cpu_group", None)
        if cpu_group is not None:
            cpu_info = _get_group_rank_and_size(cpu_group)
            if cpu_info is None or cpu_info[1] > 1:
                all_reduce(payload, group=cpu_group)
        else:
            dev_info = _get_group_rank_and_size(getattr(group, "device_group", None))
            if dev_info is None or dev_info[1] > 1:
                dev_payload = payload.to(self.device)
                all_reduce(dev_payload, group=group.device_group)
                with gpu_sync_allowed():
                    payload = dev_payload.cpu()

        has_fresh = bool(payload[0].item())
        return has_fresh, step_indices[payload[1:] > 0]

    def _reduce_local_load_stats(
        self,
        local_stats: dict[str, PreparedLoadStats],
        group: Any,
        *,
        allow_owner_shard: bool,
        generations: dict[str, int] | None = None,
    ) -> tuple[dict[str, PreparedLoadStats | OwnedLayerLoadStats], bool]:
        """Reduce per-rank prepared load stats via ReduceScatter or 1D AllReduce."""
        if not local_stats:
            return {}, False
        device_group = getattr(group, "device_group", None)
        dev_info = _get_group_rank_and_size(device_group)
        if dev_info is not None and dev_info[1] <= 1:
            return dict(local_stats), False

        enable_elastic_ep = getattr(getattr(self, "parallel_config", None), "enable_elastic_ep", False)
        can_reduce_scatter = allow_owner_shard and not enable_elastic_ep and dev_info is not None and dev_info[1] > 1
        cpu_info = _get_group_rank_and_size(getattr(group, "cpu_group", None))
        if can_reduce_scatter and cpu_info is not None and cpu_info != dev_info:
            can_reduce_scatter = False

        items = list(local_stats.items())
        first_values = items[0][1].values
        if can_reduce_scatter:
            if not all(
                stats.values.ndim == 3
                and stats.values.dtype == first_values.dtype
                and stats.values.device == first_values.device
                for _, stats in items
            ):
                can_reduce_scatter = False

        if can_reduce_scatter and dev_info is not None:
            ep_rank, ep_size = dev_info
            layout: list[tuple[str, PreparedLoadStats, int, int, int, int, int]] = []
            chunk_elems = 0
            total_raw = 0
            for model_key, stats in items:
                bins, num_layers, num_experts = stats.values.shape
                layers_per_rank = (num_layers + ep_size - 1) // ep_size
                model_elems = layers_per_rank * bins * num_experts
                layout.append((model_key, stats, bins, num_layers, num_experts, layers_per_rank, model_elems))
                chunk_elems += model_elems
                total_raw += bins * num_layers * num_experts

            aligned_chunk = ((chunk_elems + 7) // 8) * 8
            if total_raw > 0 and ep_size * aligned_chunk >= 2 * total_raw:
                aligned_chunk = chunk_elems
            if total_raw > 0 and ep_size * aligned_chunk < 2 * total_raw:
                send_buf = first_values.new_zeros((ep_size, aligned_chunk))
                recv_buf = first_values.new_empty((aligned_chunk,))
                offset = 0
                for _, stats, bins, num_layers, num_experts, layers_per_rank, model_elems in layout:
                    if model_elems == 0:
                        continue
                    dst = send_buf[:, offset : offset + model_elems].view(ep_size, layers_per_rank, bins, num_experts)
                    layer_first = stats.values.permute(1, 0, 2)
                    full_rounds, rem = divmod(num_layers, ep_size)
                    if full_rounds > 0:
                        packed = (
                            layer_first[: full_rounds * ep_size]
                            .reshape(full_rounds, ep_size, bins, num_experts)
                            .permute(1, 0, 2, 3)
                        )
                        dst[:, :full_rounds].copy_(packed)
                    if rem > 0:
                        dst[:rem, full_rounds].copy_(layer_first[full_rounds * ep_size :])
                    offset += model_elems

                reduce_scatter_tensor(recv_buf, send_buf.reshape(-1), op=ReduceOp.SUM, group=device_group)

                reduced_owned: dict[str, PreparedLoadStats | OwnedLayerLoadStats] = {}
                offset = 0
                for model_key, stats, bins, num_layers, num_experts, layers_per_rank, model_elems in layout:
                    owned_indices: np.ndarray = np.arange(ep_rank, num_layers, ep_size, dtype=np.int64)
                    owned_count = int(owned_indices.size)
                    if owned_count == 0:
                        owned_values = first_values.new_empty((bins, 0, num_experts))
                    else:
                        owned_values = (
                            recv_buf[offset : offset + model_elems]
                            .view(layers_per_rank, bins, num_experts)[:owned_count]
                            .permute(1, 0, 2)
                            .contiguous()
                        )
                    generation = None if generations is None else generations.get(model_key)
                    reduced_owned[model_key] = OwnedLayerLoadStats(
                        values=owned_values,
                        layer_indices=owned_indices,
                        num_layers=num_layers,
                        sample_counts=stats.sample_counts,
                        generation=generation,
                    )
                    offset += model_elems
                return reduced_owned, True

        flat_1d = [stats.values.reshape(-1) for _, stats in items]
        elem_counts = [values.numel() for values in flat_1d]
        reduced = flat_1d[0].clone().contiguous() if len(flat_1d) == 1 else torch.cat(flat_1d)
        all_reduce(reduced, group=device_group)
        split_values = (reduced,) if len(elem_counts) == 1 else reduced.split(elem_counts)
        return (
            {
                model_key: PreparedLoadStats(
                    split_values[index].reshape(stats.values.shape),
                    stats.sample_counts,
                )
                for index, (model_key, stats) in enumerate(items)
            },
            False,
        )

    def _gather_local_physical_samples(
        self,
        model_state: Any,
        included_steps: torch.Tensor,
        *,
        slot_start: int,
        slot_count: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        window = model_state.expert_load_window
        window_view = window[:, :, slot_start : slot_start + slot_count]
        physical_slots = self._physical_load_sample_slots[included_steps]
        local_mask = physical_slots >= 0
        non_blocking = window.device.type != "cpu"
        target_shape = (included_steps.numel(), window.shape[1], slot_count)
        if out is None:
            physical_samples = window.new_empty(target_shape)
        else:
            physical_samples = out
        if bool(local_mask.all()):
            device_slots = physical_slots.to(window.device, non_blocking=non_blocking)
            torch.index_select(window_view, 0, device_slots, out=physical_samples)
            return physical_samples
        physical_samples.zero_()
        if local_mask.any():
            device_mask = local_mask.to(physical_samples.device, non_blocking=non_blocking)
            device_slots = physical_slots[local_mask].to(physical_samples.device, non_blocking=non_blocking)
            physical_samples[device_mask] = window_view.index_select(0, device_slots)
        return physical_samples

    def _collect_global_load_stats_for_steps(
        self,
        included_steps: torch.Tensor,
    ) -> dict[str, PreparedLoadStats]:
        prepare_load_stats = getattr(self.policy, "prepare_local_load_stats", None)
        if prepare_load_stats is None:
            raise TypeError("The selected EPLB policy does not prepare load statistics")
        group = get_eplb_group()

        local_stats: dict[str, PreparedLoadStats] = {}
        for model_key, model_state in self.model_states.items():
            window = model_state.expert_load_window
            slot_start, slot_count, is_local_slice = _resolve_local_expert_slice(model_state, window.shape[-1])
            physical_samples = self._gather_local_physical_samples(
                model_state,
                included_steps,
                slot_start=slot_start,
                slot_count=slot_count,
            )
            physical_stats = prepare_load_stats(physical_samples)
            local_stats[model_key] = self._map_physical_stats_to_logical(
                model_state,
                physical_stats,
                local_slot_start=slot_start,
                local_slot_count=slot_count if is_local_slice else None,
            )

        reduced, _ = self._reduce_local_load_stats(local_stats, group, allow_owner_shard=False)
        return {model_key: PreparedLoadStats(stats.values, stats.sample_counts) for model_key, stats in reduced.items()}

    def collect_global_load_stats(
        self,
    ) -> dict[str, PreparedLoadStats] | None:
        """Prepare and reduce policy statistics on a shared time axis."""
        if getattr(self.policy, "prepare_local_load_stats", None) is None:
            raise TypeError("The selected EPLB policy does not prepare load statistics")
        self._last_included_load_steps = None
        included_steps = self._resolve_included_load_steps()
        if included_steps is None or included_steps.numel() == 0:
            return None
        self._last_included_load_steps = included_steps
        return self._collect_global_load_stats_for_steps(included_steps)

    def _get_snapshot_lock(self) -> threading.RLock:
        lock = getattr(self, "_snapshot_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._snapshot_lock = lock
        return lock

    def _acquire_snapshot_lease(self) -> tuple[_SnapshotBufferLease, Any]:
        with self._get_snapshot_lock():
            active = getattr(self, "_active_snapshot_lease", None)
            if active is not None and active.capture_fence_failed:
                raise RuntimeError("EPLB snapshot writes could not be fenced; device recovery is required")
            reusable = getattr(self, "_reusable_snapshot_lease", None)
            if reusable is not None and reusable.released.is_set():
                ack_event = reusable.ack_event
                reusable.ack_event = None
                reusable.released.clear()
                self._reusable_snapshot_lease = None
                self._active_snapshot_lease = reusable
                return reusable, ack_event
            lease = _SnapshotBufferLease(
                sample_buffers={},
                p2l_buffers={},
                released=threading.Event(),
            )
            self._active_snapshot_lease = lease
            return lease, None

    def _release_snapshot_lease(self, lease: _SnapshotBufferLease | None, *, ack_event: Any = None) -> None:
        with self._get_snapshot_lock():
            if lease is None:
                return
            if ack_event is not None:
                lease.ack_event = ack_event
            lease.released.set()
            if getattr(self, "_active_snapshot_lease", None) is lease:
                self._active_snapshot_lease = None
                self._reusable_snapshot_lease = lease

    def _pop_pending_async_load_snapshot(self) -> _AsyncStatsSnapshot | None:
        with self._get_snapshot_lock():
            snapshot = getattr(self, "_pending_async_stats_snapshot", None)
            self._pending_async_stats_snapshot = None
            return snapshot

    def _check_snapshot_validity(
        self,
        snapshot: _AsyncStatsSnapshot,
    ) -> bool:
        valid_local = not getattr(self, "_suspended", False) and self.async_cycle_is_current(snapshot.ft_reset_epoch)
        if valid_local:
            for model_key, ms_snap in snapshot.model_snapshots.items():
                model_state = self.model_states.get(model_key)
                if (
                    model_state is None
                    or not getattr(model_state, "rebalanced", False)
                    or int(getattr(model_state, "_load_mapping_generation", 0)) != ms_snap.generation
                ):
                    return False
        return valid_local

    def _capture_async_load_snapshot(
        self,
        included_steps: torch.Tensor,
        *,
        allow_owner_shard: bool,
    ) -> _AsyncStatsSnapshot:
        """Freeze a read-only device snapshot of local samples and P2L maps."""
        num_steps = int(included_steps.numel())
        lease, ack_event = self._acquire_snapshot_lease()
        capture_device: torch.device | None = None
        capture_stream: torch.Stream | None = None
        try:
            if not self.model_states:
                return _AsyncStatsSnapshot(
                    model_snapshots={},
                    included_step_count=num_steps,
                    num_gpus=1,
                    num_nodes=1,
                    ft_reset_epoch=int(getattr(self, "ft_reset_epoch", 0)),
                    use_owner_shard=False,
                    lease=lease,
                    ready_event=None,
                )

            first_model_state = next(iter(self.model_states.values()))
            capture_device = first_model_state.expert_load_window.device
            if ack_event is not None:
                _wait_device_event_on_current_stream(ack_event, capture_device)
            if capture_device.type != "cpu":
                capture_stream = torch.accelerator.current_stream()

            model_snapshots: dict[str, _ModelLoadSnapshot] = {}
            max_steps = int(getattr(self, "expert_load_window_size", num_steps))
            buffer_steps = max(max_steps, num_steps)
            prepare_load_stats = getattr(getattr(self, "policy", None), "prepare_local_load_stats", None)
            max_bins = getattr(getattr(getattr(self, "policy", None), "config", None), "load_window_bins", None)
            for model_key, model_state in self.model_states.items():
                window = model_state.expert_load_window
                slot_start, slot_count, is_local_slice = _resolve_local_expert_slice(model_state, window.shape[-1])
                num_layers = int(window.shape[1])

                if callable(prepare_load_stats):
                    physical_samples = self._gather_local_physical_samples(
                        model_state,
                        included_steps,
                        slot_start=slot_start,
                        slot_count=slot_count,
                    )
                    physical_stats = prepare_load_stats(physical_samples)
                    binned_values = physical_stats.values
                    num_bins = int(binned_values.shape[0])
                    buffer_bins = (
                        max(num_bins, int(max_bins)) if isinstance(max_bins, int) and max_bins > 0 else num_bins
                    )
                    snap_buf = lease.sample_buffers.get(model_key)
                    required_tail = tuple(binned_values.shape[1:])
                    if (
                        snap_buf is None
                        or snap_buf.is_inference()
                        or snap_buf.shape[0] < num_bins
                        or tuple(snap_buf.shape[1:]) != required_tail
                        or snap_buf.dtype != binned_values.dtype
                        or snap_buf.device != binned_values.device
                    ):
                        with torch.inference_mode(False):
                            snap_buf = torch.empty(
                                (buffer_bins, *required_tail),
                                dtype=binned_values.dtype,
                                device=binned_values.device,
                            )
                        lease.sample_buffers[model_key] = snap_buf
                    sample_dst = snap_buf[:num_bins]
                    sample_dst.copy_(binned_values, non_blocking=binned_values.device.type != "cpu")
                    sample_counts = physical_stats.sample_counts
                    is_binned = True
                else:
                    snap_buf = lease.sample_buffers.get(model_key)
                    required_tail = (num_layers, slot_count)
                    if (
                        snap_buf is None
                        or snap_buf.is_inference()
                        or snap_buf.shape[0] < num_steps
                        or snap_buf.shape[1:] != required_tail
                        or snap_buf.dtype != window.dtype
                        or snap_buf.device != window.device
                    ):
                        with torch.inference_mode(False):
                            snap_buf = torch.empty(
                                (buffer_steps, num_layers, slot_count),
                                dtype=window.dtype,
                                device=window.device,
                            )
                        lease.sample_buffers[model_key] = snap_buf
                    sample_dst = snap_buf[:num_steps]
                    self._gather_local_physical_samples(
                        model_state,
                        included_steps,
                        slot_start=slot_start,
                        slot_count=slot_count,
                        out=sample_dst,
                    )
                    sample_counts = None
                    is_binned = False

                p2l_src = model_state.physical_to_logical_map
                p2l_buf = lease.p2l_buffers.get(model_key)
                if (
                    p2l_buf is None
                    or p2l_buf.is_inference()
                    or p2l_buf.shape != p2l_src.shape
                    or p2l_buf.dtype != p2l_src.dtype
                    or p2l_buf.device != p2l_src.device
                ):
                    with torch.inference_mode(False):
                        p2l_buf = torch.empty(
                            p2l_src.shape,
                            dtype=p2l_src.dtype,
                            device=p2l_src.device,
                        )
                    lease.p2l_buffers[model_key] = p2l_buf
                p2l_buf.copy_(p2l_src, non_blocking=p2l_src.device.type != "cpu")

                model = model_state.model
                model_snapshots[model_key] = _ModelLoadSnapshot(
                    samples=sample_dst,
                    physical_to_logical_map=p2l_buf,
                    local_slot_start=slot_start,
                    local_slot_count=slot_count,
                    generation=int(getattr(model_state, "_load_mapping_generation", 0)),
                    num_layers=num_layers,
                    num_logical_experts=int(model.num_logical_experts),
                    num_physical_experts=int(model.num_physical_experts),
                    num_expert_groups=int(model.num_expert_groups),
                    is_local_slice=is_local_slice,
                    sample_counts=sample_counts,
                    is_binned=is_binned,
                )

            dev_info = _get_group_rank_and_size(getattr(get_eplb_group(), "device_group", None))
            num_gpus = 1 if dev_info is None else dev_info[1]
            num_nodes = len(np.unique(self.get_rank_node_ids()))
            enable_elastic_ep = getattr(getattr(self, "parallel_config", None), "enable_elastic_ep", False)
            supports_owned = bool(getattr(self.policy, "supports_owned_layer_load_stats", False))
            use_owner_shard = allow_owner_shard and num_gpus > 1 and not enable_elastic_ep and supports_owned
            ready_event = _record_device_event(capture_stream, capture_device)
            return _AsyncStatsSnapshot(
                model_snapshots=model_snapshots,
                included_step_count=num_steps,
                num_gpus=num_gpus,
                num_nodes=num_nodes,
                ft_reset_epoch=int(getattr(self, "ft_reset_epoch", 0)),
                use_owner_shard=use_owner_shard,
                lease=lease,
                ready_event=ready_event,
            )
        except Exception:
            if capture_stream is not None and capture_device is not None:
                try:
                    ack_event = _record_device_event(capture_stream, capture_device)
                except Exception:
                    # Keep the buffers alive until recovery quiesces the device.
                    with self._get_snapshot_lock():
                        lease.capture_fence_failed = True
                    logger.exception("Could not fence failed EPLB snapshot writes")
            if not lease.capture_fence_failed:
                self._release_snapshot_lease(lease, ack_event=ack_event)
            raise

    def publish_async_load_snapshot(self, snapshot: _AsyncStatsSnapshot) -> None:
        """Publish one frozen load snapshot to the async worker."""
        if snapshot.model_snapshots.keys() != self.model_states.keys():
            raise ValueError("Load snapshot must contain exactly one entry per EPLB model")
        with self._get_snapshot_lock():
            if getattr(self, "_ft_recovering", False):
                self._release_snapshot_lease(snapshot.lease)
                return
            if snapshot.groups is None:
                coordinator = _get_eplb_group_safe()
                if coordinator is not None:
                    snapshot.groups = _EplbProcessGroups.capture(coordinator)
            superseded = getattr(self, "_pending_async_stats_snapshot", None)
            if superseded is not None and superseded is not snapshot:
                self._release_snapshot_lease(getattr(superseded, "lease", None))
            self._pending_async_stats_snapshot = snapshot
            for model_state in self.model_states.values():
                model_state.rebalanced = True
            recorded = getattr(self.rearrange_event, "_recorded", None)
            if not (isinstance(recorded, threading.Event) and recorded.is_set()):
                self.rearrange_event.record()

    def _check_global_snapshot_consensus(
        self,
        snapshot: _AsyncStatsSnapshot,
        groups: _EplbProcessGroups,
        *,
        local_ok: bool | None = None,
    ) -> bool:
        if groups.was_replaced():
            return False
        with self._get_snapshot_lock():
            valid_local = self._check_snapshot_validity(snapshot)
            if local_ok is not None:
                valid_local = local_ok and valid_local
        cpu_group = groups.cpu_group
        cpu_info = _get_group_rank_and_size(cpu_group)
        if cpu_info is not None and cpu_info[1] > 1:
            flag = torch.tensor([int(valid_local)], dtype=torch.int32, device="cpu")
            all_reduce(flag, group=cpu_group)
            return int(flag.item()) == cpu_info[1]
        return valid_local

    def _reduce_snapshot_on_cpu(
        self,
        snapshot: _AsyncStatsSnapshot,
        cpu_physical_by_model: dict[str, tuple[PreparedLoadStats, torch.Tensor]],
        groups: _EplbProcessGroups,
    ) -> dict[str, PreparedLoadStats | OwnedLayerLoadStats]:
        """Exchange and reduce snapshot load stats entirely on CPU over Gloo."""
        if not snapshot.model_snapshots:
            return {}

        cpu_group = groups.cpu_group
        cpu_info = _get_group_rank_and_size(cpu_group)
        dev_info = _get_group_rank_and_size(groups.device_group)

        if (cpu_info is not None and cpu_info[1] <= 1) or (
            cpu_group is None and (dev_info is None or dev_info[1] <= 1)
        ):
            return {
                model_key: self._map_physical_stats_to_logical(
                    self.model_states[model_key],
                    cpu_physical_by_model[model_key][0],
                    physical_to_logical_map=cpu_physical_by_model[model_key][1],
                    local_slot_start=ms_snap.local_slot_start,
                    local_slot_count=ms_snap.local_slot_count if ms_snap.is_local_slice else None,
                )
                for model_key, ms_snap in snapshot.model_snapshots.items()
            }

        if cpu_group is None:
            raise RuntimeError("CPU EPLB process group is required for multi-rank background snapshot reduction")

        local_can_owner_shard_p2p = (
            snapshot.use_owner_shard
            and cpu_info is not None
            and cpu_info[1] > 1
            and (dev_info is None or cpu_info == dev_info)
            and all(
                ms_snap.is_local_slice
                and cpu_physical_by_model[model_key][0].values.ndim == 3
                and ms_snap.local_slot_count > 0
                and ms_snap.num_physical_experts == cpu_info[1] * ms_snap.local_slot_count
                and ms_snap.local_slot_start == cpu_info[0] * ms_snap.local_slot_count
                and cpu_physical_by_model[model_key][0].values.shape[-1] == ms_snap.local_slot_count
                for model_key, ms_snap in snapshot.model_snapshots.items()
            )
        )

        can_owner_shard_p2p = False
        if cpu_info is not None and cpu_info[1] > 1:
            p2p_flag = torch.tensor([int(local_can_owner_shard_p2p)], dtype=torch.int32, device="cpu")
            all_reduce(p2p_flag, group=cpu_group)
            can_owner_shard_p2p = int(p2p_flag.item()) == cpu_info[1]

        if can_owner_shard_p2p and cpu_info is not None:
            ep_rank, ep_size = cpu_info
            works: list[Any] = []
            send_keepalive: list[torch.Tensor] = []
            per_model_exchange: list[
                tuple[str, _ModelLoadSnapshot, PreparedLoadStats, torch.Tensor, np.ndarray, list[torch.Tensor]]
            ] = []
            for model_idx, (model_key, ms_snap) in enumerate(snapshot.model_snapshots.items()):
                phys_stats, cpu_p2l = cpu_physical_by_model[model_key]
                phys_values = phys_stats.values
                bins, num_layers, slot_count = phys_values.shape
                owned_indices = np.arange(ep_rank, num_layers, ep_size, dtype=np.int64)
                owned_count = int(owned_indices.size)
                recv_shards = [
                    torch.empty((bins, owned_count, slot_count), dtype=phys_values.dtype, device="cpu")
                    for _ in range(ep_size)
                ]
                for peer in range(ep_size):
                    peer_count = len(range(peer, num_layers, ep_size))
                    if peer == ep_rank:
                        if owned_count > 0:
                            recv_shards[ep_rank].copy_(phys_values[:, ep_rank::ep_size, :])
                        continue
                    if peer_count > 0 and bins > 0 and slot_count > 0:
                        send_shard = phys_values[:, peer::ep_size, :].contiguous()
                        send_keepalive.append(send_shard)
                        work = isend(send_shard, group=cpu_group, tag=model_idx, group_dst=peer)
                        if work is not None:
                            works.append(work)
                    if owned_count > 0 and bins > 0 and slot_count > 0:
                        work = irecv(recv_shards[peer], group=cpu_group, tag=model_idx, group_src=peer)
                        if work is not None:
                            works.append(work)
                per_model_exchange.append((model_key, ms_snap, phys_stats, cpu_p2l, owned_indices, recv_shards))

            for work in works:
                work.wait()

            reduced_owned: dict[str, PreparedLoadStats | OwnedLayerLoadStats] = {}
            for model_key, ms_snap, phys_stats, cpu_p2l, owned_indices, recv_shards in per_model_exchange:
                model_state = self.model_states[model_key]
                bins = int(phys_stats.values.shape[0])
                owned_count = int(owned_indices.size)
                if owned_count == 0:
                    owned_values = torch.empty(
                        (bins, 0, ms_snap.num_logical_experts),
                        dtype=phys_stats.values.dtype,
                        device="cpu",
                    )
                else:
                    full_phys = torch.cat(recv_shards, dim=-1)
                    owned_p2l = cpu_p2l[owned_indices]
                    mapped = self._map_physical_stats_to_logical(
                        model_state,
                        PreparedLoadStats(full_phys, phys_stats.sample_counts),
                        physical_to_logical_map=owned_p2l,
                    )
                    owned_values = mapped.values
                reduced_owned[model_key] = OwnedLayerLoadStats(
                    values=owned_values,
                    layer_indices=owned_indices,
                    num_layers=ms_snap.num_layers,
                    sample_counts=phys_stats.sample_counts,
                    generation=ms_snap.generation,
                )
            return reduced_owned

        local_logical: dict[str, PreparedLoadStats] = {}
        for model_key, ms_snap in snapshot.model_snapshots.items():
            model_state = self.model_states[model_key]
            phys_stats, cpu_p2l = cpu_physical_by_model[model_key]
            local_logical[model_key] = self._map_physical_stats_to_logical(
                model_state,
                phys_stats,
                physical_to_logical_map=cpu_p2l,
                local_slot_start=ms_snap.local_slot_start,
                local_slot_count=ms_snap.local_slot_count if ms_snap.is_local_slice else None,
            )

        items = list(local_logical.items())
        first_values = items[0][1].values
        if all(stats.values.dtype == first_values.dtype for _, stats in items):
            flat_1d = [stats.values.reshape(-1) for _, stats in items]
            elem_counts = [values.numel() for values in flat_1d]
            reduced_1d = flat_1d[0].clone().contiguous() if len(flat_1d) == 1 else torch.cat(flat_1d)
            all_reduce(reduced_1d, group=cpu_group)
            split_values = (reduced_1d,) if len(elem_counts) == 1 else reduced_1d.split(elem_counts)
            reduced_logical = {
                model_key: PreparedLoadStats(
                    split_values[index].reshape(stats.values.shape),
                    stats.sample_counts,
                )
                for index, (model_key, stats) in enumerate(items)
            }
        else:
            reduced_logical = {}
            for model_key, stats in items:
                buf = stats.values.clone().contiguous()
                all_reduce(buf, group=cpu_group)
                reduced_logical[model_key] = PreparedLoadStats(buf, stats.sample_counts)

        if snapshot.use_owner_shard and cpu_info is not None and (dev_info is None or cpu_info == dev_info):
            ep_rank, ep_size = cpu_info
            sharded: dict[str, PreparedLoadStats | OwnedLayerLoadStats] = {}
            for model_key, stats in reduced_logical.items():
                ms_snap = snapshot.model_snapshots[model_key]
                owned_indices = np.arange(ep_rank, ms_snap.num_layers, ep_size, dtype=np.int64)
                if owned_indices.size == 0:
                    owned_values = stats.values.new_empty((stats.values.shape[0], 0, stats.values.shape[2]))
                else:
                    owned_values = stats.values[:, ep_rank::ep_size, :].contiguous()
                sharded[model_key] = OwnedLayerLoadStats(
                    values=owned_values,
                    layer_indices=owned_indices,
                    num_layers=ms_snap.num_layers,
                    sample_counts=stats.sample_counts,
                    generation=ms_snap.generation,
                )
            return sharded

        return {model_key: stats for model_key, stats in reduced_logical.items()}

    def prepare_async_load_snapshot(
        self,
        snapshot: _AsyncStatsSnapshot,
        *,
        stream: Any,
        eplb_group_coord: Any,
    ) -> dict[str, tuple[PreparedLoadStats | OwnedLayerLoadStats, torch.Tensor]] | None:
        """Copy frozen device slices to CPU and reduce over Gloo with zero NPU collectives."""
        prepare_load_stats = getattr(self.policy, "prepare_local_load_stats", None)
        if prepare_load_stats is None:
            raise TypeError("The selected EPLB policy does not prepare load statistics")

        first_device = (
            next(iter(snapshot.model_snapshots.values())).samples.device
            if snapshot.model_snapshots
            else torch.device("cpu")
        )
        if snapshot.ready_event is not None and stream is not None and first_device.type != "cpu":
            stream.wait_event(snapshot.ready_event)

        groups = snapshot.groups or _EplbProcessGroups.capture(eplb_group_coord)
        if not self._check_global_snapshot_consensus(snapshot, groups):
            self.acknowledge_async_load_snapshot(stream, first_device, snapshot=snapshot)
            return None

        stream_ctx = stream if stream is not None else nullcontext()
        cpu_raw: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        needs_device_sync = False
        try:
            with stream_ctx:
                for model_key, ms_snap in snapshot.model_snapshots.items():
                    model_state = self.model_states[model_key]
                    cpu_samples, samples_non_cpu = _copy_snapshot_tensor_to_cpu(
                        model_state,
                        "_pinned_snapshot_samples_buffer",
                        ms_snap.samples,
                    )
                    cpu_p2l, p2l_non_cpu = _copy_snapshot_tensor_to_cpu(
                        model_state,
                        "_pinned_snapshot_p2l_buffer",
                        ms_snap.physical_to_logical_map,
                    )
                    needs_device_sync = needs_device_sync or samples_non_cpu or p2l_non_cpu
                    cpu_raw[model_key] = (cpu_samples, cpu_p2l)

                if needs_device_sync:
                    done_event = torch.Event()
                    done_event.record(stream)
                    with gpu_sync_allowed():
                        done_event.synchronize()

            cpu_physical_by_model: dict[str, tuple[PreparedLoadStats, torch.Tensor]] = {}
            for model_key, ms_snap in snapshot.model_snapshots.items():
                cpu_samples, cpu_p2l = cpu_raw[model_key]
                phys_stats = (
                    PreparedLoadStats(cpu_samples, ms_snap.sample_counts)
                    if ms_snap.is_binned
                    else prepare_load_stats(cpu_samples)
                )
                cpu_physical_by_model[model_key] = (phys_stats, cpu_p2l)

            reduced = self._reduce_snapshot_on_cpu(snapshot, cpu_physical_by_model, groups)
        except Exception:
            self.acknowledge_async_load_snapshot(stream, first_device, snapshot=snapshot)
            raise

        prepared_by_model: dict[str, tuple[PreparedLoadStats | OwnedLayerLoadStats, torch.Tensor]] = {}
        with self._get_snapshot_lock():
            wrote_back = self._check_snapshot_validity(snapshot)
            if wrote_back:
                for model_key, ms_snap in snapshot.model_snapshots.items():
                    model_state = self.model_states[model_key]
                    load_stats = reduced[model_key]
                    model_state._policy_load_stats = load_stats
                    model_state._policy_load_generation = ms_snap.generation
                    model_state.eplb_stats = _eplb_state.EplbStats(
                        global_expert_load_window=load_stats.values,
                        num_replicas=ms_snap.num_physical_experts,
                        num_groups=ms_snap.num_expert_groups,
                        num_nodes=snapshot.num_nodes,
                        num_gpus=snapshot.num_gpus,
                    )
                    prepared_by_model[model_key] = (load_stats, cpu_raw[model_key][1])

        if not self._check_global_snapshot_consensus(snapshot, groups, local_ok=wrote_back):
            self.acknowledge_async_load_snapshot(stream, first_device, snapshot=snapshot)
            return None
        return prepared_by_model

    def acknowledge_async_load_snapshot(
        self,
        stream: Any,
        device: torch.device,
        *,
        snapshot: _AsyncStatsSnapshot,
    ) -> None:
        """Mark the frozen snapshot buffers safe for foreground reuse."""
        self._release_snapshot_lease(snapshot.lease, ack_event=_record_device_event(stream, device))

    def publish_async_load_stats(
        self, global_load_stats: Mapping[str, PreparedLoadStats | OwnedLayerLoadStats]
    ) -> None:
        """Publish one complete statistics snapshot to the async worker."""
        if global_load_stats.keys() != self.model_states.keys():
            raise ValueError("Load statistics must contain exactly one entry per EPLB model")
        num_gpus = get_eplb_group().device_group.size()
        num_nodes = len(np.unique(self.get_rank_node_ids()))
        for model_key, model_state in self.model_states.items():
            load_stats = global_load_stats[model_key]
            model_state._policy_load_stats = load_stats
            model_state._policy_load_generation = getattr(model_state, "_load_mapping_generation", 0)
            model = model_state.model
            model_state.eplb_stats = _eplb_state.EplbStats(
                global_expert_load_window=load_stats.values,
                num_replicas=model.num_physical_experts,
                num_groups=model.num_expert_groups,
                num_nodes=num_nodes,
                num_gpus=num_gpus,
            )
        for model_state in self.model_states.values():
            model_state.rebalanced = True
        self.rearrange_event.record()

    def _has_global_fresh_recorded_load(self) -> bool:
        """Synchronize whether any EP rank recorded load since rearranging."""
        ep_group = get_ep_group()
        cpu_group = getattr(ep_group, "cpu_group", None)
        if cpu_group is not None:
            if cpu_group.size() <= 1:
                return self._has_fresh_recorded_load
            flag = torch.tensor(
                (self._has_fresh_recorded_load,),
                dtype=torch.int32,
                device="cpu",
            )
            all_reduce(flag, group=cpu_group)
            return bool(flag.item())

        device_group = ep_group.device_group
        if device_group.size() <= 1:
            return self._has_fresh_recorded_load
        flag = torch.tensor(
            (self._has_fresh_recorded_load,),
            dtype=torch.int32,
            device=self.device,
        )
        all_reduce(flag, group=device_group)
        return bool(flag.item())

    def rearrange(
        self,
        is_profile: bool = False,
        rank_mapping: dict[int, int] | None = None,
    ) -> torch.Tensor | None:
        if self._suspended or getattr(self, "static_mode", False):
            return None
        use_custom_async_stats = (
            self.is_async and not is_profile and rank_mapping is None and self.uses_custom_load_stats
        )
        should_gate = (
            hasattr(self, "_has_fresh_recorded_load")
            and not is_profile
            and rank_mapping is None
            and not self.parallel_config.enable_elastic_ep
        )
        if use_custom_async_stats:
            self._last_included_load_steps = None
            has_fresh, included_steps = self._resolve_fresh_and_included_load_steps(check_fresh=should_gate)
            if should_gate and not has_fresh:
                return None
            if included_steps is None:
                global_load_stats = self.collect_global_load_stats()
                if global_load_stats is not None:
                    if getattr(self, "_exporter", None) is not None:
                        self._maybe_evaluate_and_export_placement(included_steps=self._last_included_load_steps)
                    self.publish_async_load_stats(global_load_stats)
            elif included_steps.numel() > 0:
                self._last_included_load_steps = included_steps
                if getattr(self, "_exporter", None) is not None:
                    self._maybe_evaluate_and_export_placement(included_steps=included_steps)
                if not getattr(self.parallel_config, "enable_elastic_ep", False):
                    snapshot = self._capture_async_load_snapshot(included_steps, allow_owner_shard=True)
                    self.publish_async_load_snapshot(snapshot)
                else:
                    global_load_stats = self._collect_global_load_stats_for_steps(included_steps)
                    self.publish_async_load_stats(global_load_stats)
            result = None
        else:
            if should_gate and not self._has_global_fresh_recorded_load():
                return None
            if getattr(self, "_exporter", None) is not None and not is_profile and rank_mapping is None:
                self._maybe_evaluate_and_export_placement(included_steps=self._resolve_included_load_steps())
            result = super().rearrange(
                is_profile=is_profile,
                rank_mapping=rank_mapping,
            )
        if not is_profile and not self.is_async:
            for model_state in self.model_states.values():
                refresh_model_routing_tables(model_state)
        if not is_profile:
            self._has_fresh_recorded_load = False
        return result

    def drain_async(self) -> None:
        """Acknowledge changed-layer and no-op results through one lifecycle."""
        if not self.is_async:
            return
        deadline = time.monotonic() + _EPLB_CLOSE_TIMEOUT_SECONDS
        for model_state in self.model_states.values():
            work = getattr(model_state, "_eplb_ready_work", None)
            if work is not None:
                work.wait(timeout=timedelta(seconds=_EPLB_CLOSE_TIMEOUT_SECONDS))
                del model_state._eplb_ready_work
                del model_state._eplb_ready_flag
            while model_state.rebalanced:
                _raise_if_async_worker_stopped(self)
                if time.monotonic() >= deadline:
                    raise TimeoutError("EPLB migration could not be drained; worker must terminate")
                result = model_state.pending_result
                if result is not None:
                    if getattr(
                        result,
                        "is_last_result",
                        result.layer_idx == model_state.model.num_moe_layers - 1,
                    ):
                        model_state.rebalanced = False
                    model_state.pending_result = None
                    result.consumed_event.record()
                else:
                    time.sleep(0.001)

    def _all_ranks_result_ready(self, model_state: Any) -> bool:
        """Pipeline readiness reduction behind one foreground iteration."""
        self.raise_if_close_failed()
        _raise_if_async_worker_stopped(self)
        model_state._eplb_migration_span_steps = getattr(model_state, "_eplb_migration_span_steps", 0) + 1
        group = get_ep_group().cpu_group
        if group.size() <= 1:
            ready = model_state.pending_result is not None
        else:
            ready = self._poll_pipelined_readiness(model_state, group)
        if not ready:
            model_state._eplb_migration_deferred_steps = getattr(model_state, "_eplb_migration_deferred_steps", 0) + 1
        return ready

    @staticmethod
    def _poll_pipelined_readiness(model_state: Any, group: Any) -> bool:
        previous_work = getattr(model_state, "_eplb_ready_work", None)
        if previous_work is not None:
            wait_started_at = time.perf_counter()
            previous_work.wait()
            ready = int(model_state._eplb_ready_flag.item()) == group.size()
            model_state._eplb_foreground_wait_ms = (
                getattr(model_state, "_eplb_foreground_wait_ms", 0.0) + (time.perf_counter() - wait_started_at) * 1000
            )
            del model_state._eplb_ready_work
            del model_state._eplb_ready_flag
            if ready:
                return True

        flag = torch.tensor(
            (int(model_state.pending_result is not None),),
            dtype=torch.int32,
            device="cpu",
        )
        work = torch.distributed.all_reduce(flag, group=group, async_op=True)
        model_state._eplb_ready_flag = flag
        model_state._eplb_ready_work = work
        return False

    def update_mapping(self, model_config, expanded_physical_to_logical: torch.Tensor) -> None:
        super().update_mapping(model_config, expanded_physical_to_logical)
        # Verified main updates a live state during elastic EP. Refresh the
        # Ascend replica table in place so captured graphs use the new mapping.
        key = hash_config_cached(model_config)
        refresh_model_routing_tables(self.model_states[key])

    @classmethod
    def from_mapping(
        cls,
        model,
        model_config,
        device: torch.device,
        parallel_config,
        expanded_physical_to_logical: torch.Tensor,
        num_valid_physical_experts: int | None = None,
        policy: AbstractEplbPolicy | None = None,
    ) -> "AscendEplbState":
        from_mapping_kwargs: dict[str, Any] = {
            "model": model,
            "model_config": model_config,
            "device": device,
            "parallel_config": parallel_config,
            "expanded_physical_to_logical": expanded_physical_to_logical,
        }
        if _upstream_from_mapping_accepts_valid_expert_count():
            if num_valid_physical_experts is None:
                raise TypeError("num_valid_physical_experts is required by the selected vLLM release mapping contract")
            from_mapping_kwargs["num_valid_physical_experts"] = num_valid_physical_experts
        with _configured_upstream_policy(parallel_config.eplb_config.policy, policy):
            state = super().from_mapping(**from_mapping_kwargs)
        state._configured_policy = policy
        if policy is not None:
            state.policy = policy
        if state.uses_custom_load_stats:
            for model_state in state.model_states.values():
                state._initialize_load_stats_state(model_state)
        for model_state in state.model_states.values():
            refresh_model_routing_tables(model_state)
            # Elastic EP builds the state here instead of through add_model, so
            # seed the placement snapshot on the same terms.
            model_state._allgather_physical_map = model_state.physical_to_logical_map.clone()
        return state
