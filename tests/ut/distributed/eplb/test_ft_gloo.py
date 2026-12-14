# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Exercise EPLB retry with real CPU process groups."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from vllm.distributed.eplb.eplb_state import EplbStats
from vllm.v1.worker.sentinel import gpu_worker_sentinel

from vllm_ascend.ascend_config import StairConfig
from vllm_ascend.distributed.eplb import eplb_state
from vllm_ascend.distributed.eplb.policy import OwnedLayerLoadStats, PreparedLoadStats, stair
from vllm_ascend.patch.platform import patch_eplb
from vllm_ascend.worker.sentinel import npu_worker_sentinel

pytestmark = pytest.mark.skipif(
    sys.platform not in ("linux", "darwin") or not dist.is_gloo_available(),
    reason="requires Gloo and fork to inherit the CPU test dependency mocks",
)

_WORLD_SIZE = 2
_GROUP_TIMEOUT = timedelta(seconds=10)


def _publish_during_recovery(rank, init_method):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=_WORLD_SIZE, timeout=_GROUP_TIMEOUT)
    try:
        cpu_group = dist.new_group(backend="gloo", timeout=timedelta(milliseconds=500))
        if rank == 0:
            state = eplb_state.AscendEplbState.__new__(eplb_state.AscendEplbState)
            state.ft_reset_epoch = 0
            state.model_states = {"model": SimpleNamespace(rebalanced=False)}
            state.rearrange_event = SimpleNamespace(_recorded=Event(), record=Mock())
            state.get_rank_node_ids = lambda: np.zeros(_WORLD_SIZE, dtype=np.int64)
            stats = PreparedLoadStats(torch.ones((1, 1, 2), dtype=torch.int32), np.array([1]))
            coordinator = SimpleNamespace(device_group=dist.group.WORLD, cpu_group=cpu_group)
            state.begin_async_ft_recovery()
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(eplb_state, "get_eplb_group", lambda: coordinator)
                state.publish_async_load_stats({"model": stats})
            assert not state.model_states["model"].rebalanced
            state.rearrange_event.record.assert_not_called()
        # Rank 1 deliberately never enters the EPLB CPU group vote.
        dist.all_reduce(torch.ones(1, dtype=torch.int32))
    finally:
        dist.destroy_process_group()


def test_eplb_publication_skips_gloo_vote_during_ft(tmp_path):
    mp.start_processes(
        _publish_during_recovery, args=((tmp_path / "publish").as_uri(),), nprocs=_WORLD_SIZE, start_method="fork"
    )


def _discard_stale_owner_stats(rank, init_method):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=_WORLD_SIZE, timeout=_GROUP_TIMEOUT)
    try:
        group = dist.group.WORLD
        coordinator = SimpleNamespace(cpu_group=group, device_group=group)
        state = eplb_state.AscendEplbState.__new__(eplb_state.AscendEplbState)
        state._async_cycle_lock = Lock()
        state.ft_reset_epoch = 0
        state.policy = stair.StairEplbPolicy(StairConfig())
        state.rearrange_event = Mock()
        state.get_rank_node_ids = lambda: np.zeros(_WORLD_SIZE, dtype=np.int64)
        model = SimpleNamespace(
            model=SimpleNamespace(num_physical_experts=2, num_expert_groups=1),
            physical_to_logical_map=torch.tensor([[0, 1], [0, 1]]),
            communicator=SimpleNamespace(set_stream=Mock()),
            _load_mapping_generation=2,
        )
        state.model_states = {"model": model}
        cycle = eplb_state._AsyncEplbCycle(eplb_state._EplbProcessGroups.capture(coordinator), 0)
        generations = iter((1 if rank == 0 else 2, 2))

        def wait_for_cycle(stream):
            generation = next(generations, None)
            if generation is None:
                return None
            stats = OwnedLayerLoadStats(torch.ones((1, 1, 2)), np.array([rank]), 2, np.array([1]), generation)
            state.publish_async_load_stats({"model": stats})
            return cycle

        planned = []
        acknowledged = []

        def plan(model_state, _state, mapping, _stream):
            planned.append(model_state._policy_load_stats.generation)
            return mapping.clone()

        def consume(_state, event, _epoch, _stream):
            assert model.pending_result.layer_idx is None
            patch_eplb._move_changed_layer_to_workspace(model, ep_rank=rank)
            acknowledged.append(event)
            return True

        state.wait_for_rearrangement = wait_for_cycle
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(eplb_state, "get_eplb_group", lambda: coordinator)
            patch.setattr(patch_eplb, "PIN_MEMORY", False)
            patch.setattr(patch_eplb._async_worker, "run_rebalance_experts", plan)
            patch.setattr(patch_eplb._async_worker, "CpuGpuEvent", Mock(side_effect=Mock))
            patch.setattr(patch_eplb, "_wait_for_layer_consumption", consume)
            patch_eplb._async_worker.transfer_run_periodically(state, None, False)

        assert planned == [2], f"rank {rank} planned generations {planned}"
        assert len(acknowledged) == 2
        for event in acknowledged:
            event.record.assert_called_once()
        assert model.pending_result is None and not model.rebalanced
    finally:
        dist.destroy_process_group()


def test_stale_owner_stats_are_acknowledged_on_all_ranks(tmp_path):
    mp.start_processes(
        _discard_stale_owner_stats, args=((tmp_path / "stale-stats").as_uri(),), nprocs=_WORLD_SIZE, start_method="fork"
    )


def _retry_with_missing_vote(rank, init_method, blocked_phase, timeout_before_notification):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=_WORLD_SIZE, timeout=_GROUP_TIMEOUT)
    try:
        old_group = dist.new_group(backend="gloo", timeout=_GROUP_TIMEOUT)
        coordinator = SimpleNamespace(
            device_group=dist.group.WORLD, cpu_group=old_group, rank_in_group=rank, world_size=_WORLD_SIZE
        )
        ep = SimpleNamespace(
            cpu_group=dist.new_group(backend="gloo", timeout=_GROUP_TIMEOUT), rank_in_group=rank, world_size=_WORLD_SIZE
        )
        store = dist.distributed_c10d._get_default_store()
        state = eplb_state.AscendEplbState.__new__(eplb_state.AscendEplbState)
        state.is_async = True
        state.ft_reset_epoch = 0
        state._stop_async = Event()
        state._async_cycle_lock = Lock()
        state._ft_recovering = False
        state._hixl_session = SimpleNamespace(_error=None, _usable=True)
        state._close_error = None
        state.rearrange_event = SimpleNamespace(_recorded=Event())
        state.policy = None
        state.parallel_config = SimpleNamespace(
            enable_fault_tolerance=True,
            fault_tolerance_config=SimpleNamespace(engine_recovery_timeout_sec=2),
            cpu_distributed_timeout=_GROUP_TIMEOUT,
        )
        model = SimpleNamespace(
            rebalanced=True,
            pending_result=None,
            physical_to_logical_map=torch.tensor([[0, 1]]),
            logical_to_physical_map=torch.empty((1, 2, 1), dtype=torch.int32),
            communicator=SimpleNamespace(_cpu_group=old_group, set_stream=Mock()),
        )
        state.model_states = {"model": model}
        cycle = eplb_state._AsyncEplbCycle(eplb_state._EplbProcessGroups.capture(coordinator), 0)
        state.wait_for_rearrangement = Mock(side_effect=[cycle, None])
        sentinel = object.__new__(npu_worker_sentinel.WorkerSentinel)
        sentinel.worker = SimpleNamespace(
            rank=rank,
            parallel_config=state.parallel_config,
            model_runner=SimpleNamespace(eplb_state=state),
            vllm_config=object(),
        )
        sentinel._requires_restart = False
        sentinel.reset_device = Mock()
        sentinel._agree_retry_and_release_transfers = Mock(return_value=(False, ([], []), False))
        sentinel._restore_after_retry = Mock()
        request = SimpleNamespace(request_id="test_retry", instruction="retry")
        sentinel.worker_faulted = True
        original_all_reduce = dist.all_reduce
        vote_submitted = Event()
        local_planner_blocked = blocked_phase == "local-planner"
        real_popen = subprocess.Popen
        receive_response = stair.receive_planner_response
        stalled_processes = []

        def start_stalled_process(_command, **kwargs):
            process = real_popen([sys.executable, "-c", "import signal; signal.pause()"], **kwargs)
            stalled_processes.append(process)
            return process

        def signal_response_wait(connection):
            vote_submitted.set()
            return receive_response(connection)

        if local_planner_blocked:
            state.policy = stair.StairEplbPolicy(StairConfig())
            state.get_rank_node_ids = lambda: np.zeros(_WORLD_SIZE, dtype=np.int64)
            model._last_committed_mean_ratios = np.array([np.nan])
            model._policy_load_stats = PreparedLoadStats(torch.ones((1, 1, 2)), np.array([1]))
            model.eplb_stats = EplbStats(model._policy_load_stats.values, 2, 1, 1, _WORLD_SIZE)

        def signal_vote(tensor, *, group):
            assert group is old_group
            work = original_all_reduce(tensor, group=group, async_op=True)
            vote_submitted.set()
            work.wait()

        def plan(model_state, eplb, mapping, stream):
            if blocked_phase == "planning":
                dist.all_reduce(torch.ones(1, dtype=torch.int32), group=old_group)
            if blocked_phase == "migration-vote":
                return mapping.flip(-1)
            return mapping.clone()

        def rebuild_groups(self, request):
            if rank == 0:
                store.set("retry", "rebuild")
            self._reinit_eplb_groups(store, "test_retry")
            state.ft_reset_epoch += 1

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(eplb_state, "get_eplb_group", lambda: coordinator)
            patch.setattr(gpu_worker_sentinel, "get_eplb_group", lambda: coordinator)
            patch.setattr(gpu_worker_sentinel, "get_ep_group", lambda: ep)
            patch.setattr(gpu_worker_sentinel, "get_pp_group", lambda: SimpleNamespace(rank_in_group=0))
            patch.setattr(gpu_worker_sentinel, "get_ip", lambda: "127.0.0.1")
            patch.setattr(npu_worker_sentinel, "use_cann_megamoe", lambda _: False)
            patch.setattr(npu_worker_sentinel.GPUWorkerSentinel, "retry", rebuild_groups)
            patch.setattr(patch_eplb, "PIN_MEMORY", False)
            if local_planner_blocked:
                patch.setattr(stair, "get_eplb_group", lambda: coordinator)
                patch.setattr(stair, "receive_planner_response", signal_response_wait)
                patch.setattr(stair.subprocess, "Popen", start_stalled_process)
            else:
                patch.setattr(patch_eplb._async_worker, "run_rebalance_experts", plan)
            if rank == 0 or local_planner_blocked:
                with pytest.MonkeyPatch.context() as vote_patch, ThreadPoolExecutor() as pool:
                    if not local_planner_blocked:
                        vote_patch.setattr(dist, "all_reduce", signal_vote)
                    worker = pool.submit(patch_eplb._async_worker.transfer_run_periodically, state, None, False)
                    try:
                        if rank == 0:
                            assert vote_submitted.wait(timeout=5)
                        elif store.get("retry") == b"failed":
                            worker.result(timeout=4)
                            return
                        if timeout_before_notification:
                            worker.result(timeout=2)
                            with pytest.raises(RuntimeError, match="EPLB background operation failed"):
                                state.step()
                        sentinel.retry(request)
                        worker.result(timeout=2)
                    except Exception:
                        if rank == 0:
                            store.set("retry", "failed")
                        raise
                    finally:
                        if stalled_processes:
                            stalled_processes[0].kill()
            else:
                if store.get("retry") == b"failed":
                    # Release rank 0 on the unfixed code so its original failure is reported.
                    original_all_reduce(torch.zeros(1, dtype=torch.int32), group=old_group)
                    return
                sentinel.retry(request)

        assert not sentinel.worker_faulted and not state._ft_recovering and state._async_ft_error is None
        assert state._hixl_session._usable and state._hixl_session._error is None
        assert coordinator.cpu_group is not old_group
        assert model.communicator._cpu_group is coordinator.cpu_group
        result = torch.tensor([rank + 1], dtype=torch.int32)
        dist.all_reduce(result, group=coordinator.cpu_group)
        assert result.item() == 3
        if local_planner_blocked and rank == 0:
            assert stalled_processes[0].poll() is not None
            assert state.policy._planner_process is None
            try:
                placement = np.array([[[0], [1]]])
                plan = state.policy._plan_in_subprocess(
                    np.ones((1, 1, 2)), placement, np.array([np.nan]), np.array([0, 0]), state.policy.config
                )
                np.testing.assert_array_equal(plan.rank_expert_ids, placement)
            finally:
                state.policy._stop_planner_process()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("blocked_phase", "timeout_before_notification"),
    [("noop", False), ("planning", False), ("migration-vote", False), ("noop", True), ("local-planner", False)],
)
def test_eplb_retry_rebuilds_gloo_group_with_missing_vote(
    tmp_path, monkeypatch, blocked_phase, timeout_before_notification
):
    if blocked_phase == "local-planner":
        # The exec'd CPU planner does not inherit conftest's in-process NPU mock.
        (tmp_path / "torch_npu.py").touch()
        monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    mp.start_processes(
        _retry_with_missing_vote,
        args=((tmp_path / "retry").as_uri(), blocked_phase, timeout_before_notification),
        nprocs=_WORLD_SIZE,
        start_method="fork",
    )
