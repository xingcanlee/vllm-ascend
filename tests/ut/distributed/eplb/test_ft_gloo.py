# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Exercise EPLB retry with real CPU process groups."""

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
from vllm.v1.worker.sentinel import gpu_worker_sentinel

from vllm_ascend.distributed.eplb import eplb_state
from vllm_ascend.distributed.eplb.policy import PreparedLoadStats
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
            parallel_config=state.parallel_config, model_runner=SimpleNamespace(eplb_state=state), vllm_config=object()
        )
        sentinel.reset_device = state.begin_async_ft_recovery
        sentinel.worker_faulted = True
        original_all_reduce = dist.all_reduce
        vote_submitted = Event()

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
            patch.setattr(patch_eplb._async_worker, "run_rebalance_experts", plan)
            if rank == 0:
                with pytest.MonkeyPatch.context() as vote_patch, ThreadPoolExecutor() as pool:
                    vote_patch.setattr(dist, "all_reduce", signal_vote)
                    worker = pool.submit(patch_eplb._async_worker.transfer_run_periodically, state, None, False)
                    assert vote_submitted.wait(timeout=5)
                    try:
                        if timeout_before_notification:
                            worker.result(timeout=2)
                            with pytest.raises(RuntimeError, match="EPLB background operation failed"):
                                state.step()
                        sentinel.retry(object())
                        worker.result(timeout=2)
                    except Exception:
                        store.set("retry", "failed")
                        raise
            else:
                if store.get("retry") == b"failed":
                    # Release rank 0 on the unfixed code so its original failure is reported.
                    original_all_reduce(torch.zeros(1, dtype=torch.int32), group=old_group)
                    return
                sentinel.retry(object())

        assert not sentinel.worker_faulted and not state._ft_recovering and state._async_ft_error is None
        assert state._hixl_session._usable and state._hixl_session._error is None
        assert coordinator.cpu_group is not old_group
        assert model.communicator._cpu_group is coordinator.cpu_group
        result = torch.tensor([rank + 1], dtype=torch.int32)
        dist.all_reduce(result, group=coordinator.cpu_group)
        assert result.item() == 3
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("blocked_phase", "timeout_before_notification"),
    [("noop", False), ("planning", False), ("migration-vote", False), ("noop", True)],
)
def test_eplb_retry_rebuilds_gloo_group_with_missing_vote(tmp_path, blocked_phase, timeout_before_notification):
    mp.start_processes(
        _retry_with_missing_vote,
        args=((tmp_path / "retry").as_uri(), blocked_phase, timeout_before_notification),
        nprocs=_WORLD_SIZE,
        start_method="fork",
    )
