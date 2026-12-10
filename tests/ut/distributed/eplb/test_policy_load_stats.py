# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.distributed.eplb import eplb_state as upstream_eplb_state

from vllm_ascend.distributed.eplb import eplb_state as state_module
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState, AscendEplbState
from vllm_ascend.distributed.eplb.policy import OwnedLayerLoadStats, PreparedLoadStats


def _custom_policy():
    return SimpleNamespace(prepare_local_load_stats=lambda samples: PreparedLoadStats(samples))


def _model_state(**kwargs):
    defaults = dict(
        _load_mapping_generation=0,
        _observed_load_mapping_generation=0,
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def test_step_keeps_skipped_samples_on_shared_time_axis(monkeypatch):
    upstream_step = MagicMock()
    monkeypatch.setattr(upstream_eplb_state.EplbState, "step", upstream_step)
    state = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = None
    state._close_error = None
    state.policy = _custom_policy()
    state.model_states = {"model": _model_state()}
    state.expert_load_window_size = 2
    state.expert_load_window_step = 0
    state._local_load_collection_mask = torch.zeros(2, dtype=torch.int32)
    state._physical_load_sample_slots = torch.full((2,), -1)
    state._num_recorded_load_steps = 0
    state._load_stats_window_start_index = 0
    state._load_stats_window_write_index = 0
    state._is_load_sampling_step = True
    state._should_collect_local_load = False

    state.step()
    state.expert_load_window_step = 1
    state._is_load_sampling_step = True
    state._should_collect_local_load = True
    state.step()

    torch.testing.assert_close(
        state._local_load_collection_mask,
        torch.tensor([0, 1], dtype=torch.int32),
    )
    torch.testing.assert_close(state._physical_load_sample_slots, torch.tensor([-1, 1]))
    assert state._num_recorded_load_steps == 2
    assert upstream_step.call_count == 2


@pytest.mark.parametrize(
    "is_dummy,source_eligible,gathered,expected",
    [
        (True, False, 1, True),
        (False, False, 1, True),
        (False, True, 0, False),
        (True, False, 0, False),
    ],
)
def test_allgather_step_uses_remote_eligibility_for_owner_load(
    monkeypatch, is_dummy, source_eligible, gathered, expected
):
    upstream_step = MagicMock()
    monkeypatch.setattr(upstream_eplb_state.EplbState, "step", upstream_step)
    state = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = None
    state._close_error = None
    state.policy = None
    state._is_load_sampling_step = True
    state._should_collect_local_load = source_eligible
    state._uses_phase_filter = True
    state.allgather_record_tensor = torch.tensor(gathered)
    state._has_fresh_recorded_load = False
    state.step(is_dummy=is_dummy)
    assert state._has_fresh_recorded_load == expected
    assert upstream_step.call_args.kwargs["is_dummy"] == (is_dummy and not expected)


def test_a5_default_policy_marks_freshness_only_on_actual_step(monkeypatch):
    monkeypatch.setattr(upstream_eplb_state.EplbState, "step", MagicMock())
    state = AscendEplbState.__new__(AscendEplbState)
    state._hixl_session = None
    state._close_error = None
    state.policy = None
    state._is_load_sampling_step = True
    state._should_collect_local_load = True
    state.allgather_record_tensor = torch.tensor(1)
    state._has_fresh_recorded_load = False
    state.step(is_profile=True)
    assert not state._has_fresh_recorded_load
    state._is_load_sampling_step = True
    state.step()
    # step consumes the forward flags: a new forward must publish eligibility.
    assert not state._has_fresh_recorded_load
    state._is_load_sampling_step = True
    state._should_collect_local_load = True
    state.step()
    assert state._has_fresh_recorded_load


def test_mapping_change_discards_old_samples():
    state = AscendEplbState.__new__(AscendEplbState)
    model_state = _model_state(
        _load_mapping_generation=2,
        _observed_load_mapping_generation=1,
    )
    state.model_states = {"model": model_state}
    state._local_load_collection_mask = torch.ones(3, dtype=torch.int32)
    state._physical_load_sample_slots = torch.arange(3)
    state._num_recorded_load_steps = 3
    state._load_stats_window_start_index = 1
    state._load_stats_window_write_index = 2

    state._discard_samples_from_old_mapping()

    assert not state._local_load_collection_mask.any()
    assert bool((state._physical_load_sample_slots == -1).all())
    assert state._num_recorded_load_steps == 0
    assert model_state._observed_load_mapping_generation == 2


def test_initialize_load_stats_adds_empty_commit_anchors():
    state = AscendEplbState.__new__(AscendEplbState)
    state.expert_load_window_size = 3
    model_state = _model_state(model=SimpleNamespace(num_moe_layers=2))

    state._initialize_load_stats_state(model_state)

    np.testing.assert_array_equal(
        np.isnan(model_state._last_committed_mean_ratios),
        [True, True],
    )


def test_collect_global_load_stats_maps_physical_to_logical(monkeypatch):
    cpu_group = object()
    device_group = object()
    monkeypatch.setattr(
        state_module,
        "get_eplb_group",
        lambda: SimpleNamespace(cpu_group=cpu_group, device_group=device_group),
    )
    all_reduce = MagicMock()
    monkeypatch.setattr(state_module, "all_reduce", all_reduce)
    model_state = _model_state(
        model=SimpleNamespace(num_logical_experts=2),
        physical_to_logical_map=torch.tensor([[1, 0, 1]]),
        expert_load_window=torch.tensor([[[2, 3, 5]], [[7, 11, 13]], [[17, 19, 23]]]),
    )
    state = AscendEplbState.__new__(AscendEplbState)
    state.policy = _custom_policy()
    state.model_states = {"model": model_state}
    state.expert_load_window_size = 3
    state._local_load_collection_mask = torch.tensor([1, 0, 1])
    state._physical_load_sample_slots = torch.tensor([0, -1, 2])
    state._num_recorded_load_steps = 3
    state._load_stats_window_start_index = 0

    result = state.collect_global_load_stats()

    assert result is not None
    torch.testing.assert_close(
        result["model"].values,
        torch.tensor([[[3, 7]], [[19, 40]]]),
    )
    assert [call.kwargs["group"] for call in all_reduce.call_args_list] == [
        cpu_group,
        device_group,
    ]


def test_maps_aggregated_physical_stats_to_logical():
    model_state = _model_state(
        model=SimpleNamespace(num_logical_experts=2),
        physical_to_logical_map=torch.tensor([[1, 0, 1]]),
    )

    result = AscendEplbState._map_physical_stats_to_logical(
        model_state,
        PreparedLoadStats(torch.tensor([[2, 3, 5]])),
    )

    torch.testing.assert_close(result.values, torch.tensor([[3, 7]]))


def test_collect_global_load_stats_skips_empty_window(monkeypatch):
    state = AscendEplbState.__new__(AscendEplbState)
    state.policy = _custom_policy()
    state.model_states = {"model": _model_state()}
    state._num_recorded_load_steps = 0
    state._discard_samples_from_old_mapping = MagicMock()
    get_group = MagicMock()
    monkeypatch.setattr(state_module, "get_eplb_group", get_group)

    assert state.collect_global_load_stats() is None
    get_group.assert_not_called()


def test_publish_async_load_stats_is_atomic(monkeypatch):
    device_group = MagicMock()
    device_group.size.return_value = 4
    monkeypatch.setattr(
        state_module,
        "get_eplb_group",
        lambda: SimpleNamespace(device_group=device_group),
    )
    model_state = _model_state(
        model=SimpleNamespace(
            num_physical_experts=8,
            num_expert_groups=1,
        ),
        rebalanced=False,
    )
    state = AscendEplbState.__new__(AscendEplbState)
    state.model_states = {"model": model_state}
    state.get_rank_node_ids = MagicMock(return_value=np.array([0, 0, 1, 1]))
    state.rearrange_event = MagicMock()
    stats = PreparedLoadStats(torch.ones(2, 1, 3), np.array([2, 1]))

    state.publish_async_load_stats({"model": stats})

    assert model_state._policy_load_stats is stats
    assert model_state.eplb_stats.num_nodes == 2
    assert model_state.eplb_stats.num_gpus == 4
    assert model_state.rebalanced
    state.get_rank_node_ids.assert_called_once_with()
    state.rearrange_event.record.assert_called_once_with()


def test_rank_node_ids_are_discovered_once(monkeypatch):
    cpu_group = MagicMock()
    cpu_group.size.return_value = 5
    monkeypatch.setattr(
        state_module,
        "get_eplb_group",
        lambda: SimpleNamespace(cpu_group=cpu_group),
    )
    same_node = MagicMock(
        side_effect=(
            [True, False, True, False, False],
            [False, True, False, True, False],
            [False, False, False, False, True],
        )
    )
    monkeypatch.setattr(state_module, "in_the_same_node_as", same_node)
    state = AscendEplbState.__new__(AscendEplbState)

    first = state.get_rank_node_ids()
    second = state.get_rank_node_ids()

    np.testing.assert_array_equal(first, [0, 1, 0, 1, 2])
    np.testing.assert_array_equal(second, first)
    assert [call.args for call in same_node.call_args_list] == [
        (cpu_group, 0),
        (cpu_group, 1),
        (cpu_group, 4),
    ]


def test_coalesced_freshness_and_included_steps_single_allreduce(monkeypatch):
    cpu_group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    monkeypatch.setattr(
        state_module,
        "get_eplb_group",
        lambda: SimpleNamespace(cpu_group=cpu_group, device_group=MagicMock()),
    )
    calls = []

    def fake_all_reduce(tensor, *, group):
        calls.append((tensor.clone(), group))
        # Ordered indices are [1, 2, 0]; local mask has step 1 active at payload[1].
        # Simulate another rank having fresh load and step 2 active at payload[2].
        tensor[0] += 1
        tensor[2] += 1

    monkeypatch.setattr(state_module, "all_reduce", fake_all_reduce)
    state = AscendEplbState.__new__(AscendEplbState)
    state.model_states = {"model": _model_state()}
    state.expert_load_window_size = 3
    state._local_load_collection_mask = torch.tensor([0, 1, 0], dtype=torch.int32)
    state._num_recorded_load_steps = 3
    state._load_stats_window_start_index = 1
    state._has_fresh_recorded_load = False

    has_fresh, included = state._resolve_fresh_and_included_load_steps(check_fresh=True)

    assert len(calls) == 1
    assert calls[0][1] is cpu_group
    assert has_fresh is True
    torch.testing.assert_close(included, torch.tensor([1, 2]))


def test_local_slice_mapping_matches_full_width_and_falls_back_for_non_ascend_layers():
    layer = SimpleNamespace(eplb_state=AscendEplbLayerState())
    layer.eplb_state.local_expert_start = 2
    layer.eplb_state.local_expert_count = 2
    full_window = torch.tensor(
        [
            [[0, 0, 5, 7]],
            [[0, 0, 11, 13]],
        ],
        dtype=torch.int32,
    )
    p2l = torch.tensor([[0, 1, 1, 0]], dtype=torch.int32)
    model_state = _model_state(
        model=SimpleNamespace(num_logical_experts=2, moe_layers=[layer]),
        physical_to_logical_map=p2l,
        expert_load_window=full_window,
    )

    slot_start, slot_count, is_local = state_module._resolve_local_expert_slice(model_state, 4)
    assert (slot_start, slot_count, is_local) == (2, 2, True)

    sliced = AscendEplbState._map_physical_stats_to_logical(
        model_state,
        PreparedLoadStats(full_window[:, :, slot_start : slot_start + slot_count], np.array([1, 1])),
        local_slot_start=slot_start,
        local_slot_count=slot_count,
    )
    full = AscendEplbState._map_physical_stats_to_logical(
        model_state,
        PreparedLoadStats(full_window, np.array([1, 1])),
    )
    torch.testing.assert_close(sliced.values, full.values)

    non_ascend = _model_state(
        model=SimpleNamespace(num_logical_experts=2, moe_layers=[SimpleNamespace(eplb_state=None)])
    )
    assert state_module._resolve_local_expert_slice(non_ascend, 4) == (0, 4, False)


def test_reduce_local_load_stats_reduce_scatter_multi_model_and_padding(monkeypatch):
    # Two ranks, heterogeneous models: target has L=3, E=2; draft has L=1, E=4.
    rank_inputs = {
        0: {
            "target": PreparedLoadStats(torch.arange(1, 13, dtype=torch.int32).reshape(2, 3, 2), np.array([1, 2])),
            "draft": PreparedLoadStats(torch.arange(1, 9, dtype=torch.int32).reshape(2, 1, 4), np.array([1, 2])),
        },
        1: {
            "target": PreparedLoadStats(torch.arange(101, 113, dtype=torch.int32).reshape(2, 3, 2), np.array([1, 2])),
            "draft": PreparedLoadStats(torch.arange(201, 209, dtype=torch.int32).reshape(2, 1, 4), np.array([1, 2])),
        },
    }
    captured_sends = {}
    outputs = {}
    for rank in (0, 1):
        group = SimpleNamespace(
            device_group=SimpleNamespace(rank=lambda r=rank: r, size=lambda: 2),
            cpu_group=SimpleNamespace(rank=lambda r=rank: r, size=lambda: 2),
        )

        def fake_rs(recv_buf, send_flat, *, op, group, r=rank):
            assert op is state_module.ReduceOp.SUM
            captured_sends[r] = send_flat.clone()
            # Defer actual sum until both ranks exist if needed; here construct peer deterministically.
            peer = 1 - r
            state_peer = AscendEplbState.__new__(AscendEplbState)
            state_peer.parallel_config = SimpleNamespace(enable_elastic_ep=False)
            # Reconstruct exact peer send tensor by running pack on peer inputs once.
            peer_send = captured_sends.get(peer)
            if peer_send is None:
                # Compute summed tensor directly from known test inputs via helper call.
                other_sends = []
                for rr in (0, 1):
                    # Pack manually using same padding (L_pad=2*2*2=8, draft=1*2*4=8 => total=16).
                    t_vals = rank_inputs[rr]["target"].values.permute(1, 0, 2)
                    d_vals = rank_inputs[rr]["draft"].values.permute(1, 0, 2)
                    sb = torch.zeros((2, 16), dtype=torch.int32)
                    sb[0, :4] = t_vals[0].reshape(-1)
                    sb[0, 4:8] = t_vals[2].reshape(-1)
                    sb[1, :4] = t_vals[1].reshape(-1)
                    sb[0, 8:16] = d_vals[0].reshape(-1)
                    other_sends.append(sb)
                summed = other_sends[0] + other_sends[1]
            else:
                summed = (send_flat + peer_send).view(2, -1)
            recv_buf.copy_(summed[r])

        monkeypatch.setattr(state_module, "reduce_scatter_tensor", fake_rs)
        state = AscendEplbState.__new__(AscendEplbState)
        state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
        reduced, used_rs = state._reduce_local_load_stats(
            rank_inputs[rank],
            group,
            allow_owner_shard=True,
            generations={"target": 3, "draft": 4},
        )
        assert used_rs is True
        outputs[rank] = reduced

    full_target = rank_inputs[0]["target"].values + rank_inputs[1]["target"].values
    full_draft = rank_inputs[0]["draft"].values + rank_inputs[1]["draft"].values

    assert isinstance(outputs[0]["target"], OwnedLayerLoadStats)
    assert isinstance(outputs[1]["target"], OwnedLayerLoadStats)
    np.testing.assert_array_equal(outputs[0]["target"].layer_indices, [0, 2])
    np.testing.assert_array_equal(outputs[1]["target"].layer_indices, [1])
    torch.testing.assert_close(outputs[0]["target"].values, full_target[:, [0, 2], :])
    torch.testing.assert_close(outputs[1]["target"].values, full_target[:, [1], :])
    assert outputs[0]["target"].generation == 3

    # Draft has L=1, EP=2: rank 0 owns layer 0, rank 1 owns 0 layers.
    np.testing.assert_array_equal(outputs[0]["draft"].layer_indices, [0])
    np.testing.assert_array_equal(outputs[1]["draft"].layer_indices, [])
    torch.testing.assert_close(outputs[0]["draft"].values, full_draft)
    assert outputs[1]["draft"].values.shape == (2, 0, 4)


def test_reduce_local_load_stats_uses_unaligned_chunk_when_alignment_exceeds_budget(monkeypatch):
    # L=3, EP=2, B=1, E=2 -> total_raw=6, chunk_elems=4 (8 < 12), aligned_8=8 (16 >= 12).
    group = SimpleNamespace(
        device_group=SimpleNamespace(rank=lambda: 1, size=lambda: 2),
        cpu_group=SimpleNamespace(rank=lambda: 1, size=lambda: 2),
    )
    local = PreparedLoadStats(torch.tensor([[[1, 2], [3, 4], [5, 6]]], dtype=torch.int32), np.array([1]))

    def fake_rs(recv_buf, send_flat, *, op, group):
        assert recv_buf.numel() == 4
        summed = send_flat.view(2, 4) * 3
        recv_buf.copy_(summed[1])

    monkeypatch.setattr(state_module, "reduce_scatter_tensor", fake_rs)
    state = AscendEplbState.__new__(AscendEplbState)
    state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
    reduced, used_rs = state._reduce_local_load_stats({"model": local}, group, allow_owner_shard=True)
    assert used_rs is True
    assert isinstance(reduced["model"], OwnedLayerLoadStats)
    np.testing.assert_array_equal(reduced["model"].layer_indices, [1])
    torch.testing.assert_close(reduced["model"].values, torch.tensor([[[9, 12]]], dtype=torch.int32))


def test_reduce_local_load_stats_falls_back_on_high_padding_or_elastic_ep(monkeypatch):
    monkeypatch.setattr(
        state_module,
        "reduce_scatter_tensor",
        lambda *_args, **_kwargs: pytest.fail("reduce_scatter_tensor must not run on fallback"),
    )
    all_reduce = MagicMock()
    monkeypatch.setattr(state_module, "all_reduce", all_reduce)
    group = SimpleNamespace(
        device_group=SimpleNamespace(rank=lambda: 0, size=lambda: 16),
        cpu_group=SimpleNamespace(rank=lambda: 0, size=lambda: 16),
    )
    state = AscendEplbState.__new__(AscendEplbState)
    state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
    # Single-layer model at EP=16 has 16x padding expansion (>= 2x), so fallback to 1D AllReduce.
    stats = {"model": PreparedLoadStats(torch.ones((2, 1, 4), dtype=torch.int32), np.array([1, 1]))}
    reduced, used_rs = state._reduce_local_load_stats(stats, group, allow_owner_shard=True)
    assert used_rs is False
    assert isinstance(reduced["model"], PreparedLoadStats)
    all_reduce.assert_called_once()

    all_reduce.reset_mock()
    state.parallel_config.enable_elastic_ep = True
    stats_big = {"model": PreparedLoadStats(torch.ones((2, 32, 4), dtype=torch.int32), np.array([1, 1]))}
    reduced_elastic, used_rs_elastic = state._reduce_local_load_stats(stats_big, group, allow_owner_shard=True)
    assert used_rs_elastic is False
    assert isinstance(reduced_elastic["model"], PreparedLoadStats)
    all_reduce.assert_called_once()


def test_async_snapshot_rearrange_freezes_buffers_and_background_reduces(monkeypatch):
    group = SimpleNamespace(
        device_group=SimpleNamespace(rank=lambda: 1, size=lambda: 2),
        cpu_group=SimpleNamespace(rank=lambda: 1, size=lambda: 2),
    )
    monkeypatch.setattr(state_module, "get_eplb_group", lambda: group)

    cpu_calls = []

    def fake_all_reduce(tensor, *, group):
        cpu_calls.append(tensor.clone())
        # Keep local flags unchanged; for validity check return global size=2.
        if tensor.numel() == 1:
            tensor.fill_(2)

    p2p_calls = []

    def fake_isend(tensor, *, group, tag=0, group_dst):
        p2p_calls.append(("isend", group, tag, group_dst, tensor.clone()))
        return SimpleNamespace(wait=lambda: None)

    def fake_irecv(tensor, *, group, tag=0, group_src):
        p2p_calls.append(("irecv", group, tag, group_src))
        assert group is group_coord.cpu_group
        assert group_src == 0
        # Rank 0 sends its local physical slots [0, 1] for layer 1.
        return SimpleNamespace(
            wait=lambda: tensor.copy_(torch.tensor([[[5, 3]], [[23, 19]]], dtype=torch.int32)),
        )

    group_coord = group
    monkeypatch.setattr(state_module, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(state_module, "isend", fake_isend)
    monkeypatch.setattr(state_module, "irecv", fake_irecv)
    monkeypatch.setattr(
        state_module,
        "reduce_scatter_tensor",
        lambda *_args, **_kwargs: pytest.fail("background snapshot must not call HCCL reduce_scatter_tensor"),
    )

    layers = []
    for _ in range(3):
        layer = SimpleNamespace(eplb_state=AscendEplbLayerState())
        layer.eplb_state.local_expert_start = 2
        layer.eplb_state.local_expert_count = 2
        layers.append(layer)

    window = torch.tensor(
        [
            [[0, 0, 3, 5], [0, 0, 7, 11], [0, 0, 13, 17]],
            [[0, 0, 19, 23], [0, 0, 29, 31], [0, 0, 37, 41]],
        ],
        dtype=torch.int32,
    )
    p2l = torch.tensor([[0, 1, 1, 0], [1, 0, 0, 1], [0, 1, 0, 1]], dtype=torch.int32)
    model_state = _model_state(
        model=SimpleNamespace(
            moe_layers=layers,
            num_logical_experts=2,
            num_physical_experts=4,
            num_expert_groups=1,
        ),
        physical_to_logical_map=p2l.clone(),
        expert_load_window=window,
        rebalanced=False,
    )
    state = AscendEplbState.__new__(AscendEplbState)
    state._suspended = False
    state.static_mode = False
    state.is_async = True
    state.device = torch.device("cpu")
    state._stop_async = state_module.threading.Event()
    state.ft_reset_epoch = 0
    state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
    state.policy = SimpleNamespace(
        supports_owned_layer_load_stats=True,
        prepare_local_load_stats=lambda samples: PreparedLoadStats(samples, np.ones(samples.shape[0], dtype=np.int64)),
    )
    state.model_states = {"model": model_state}
    state.expert_load_window_size = 2
    state._local_load_collection_mask = torch.tensor([1, 1], dtype=torch.int32)
    state._physical_load_sample_slots = torch.tensor([0, 1], dtype=torch.long)
    state._num_recorded_load_steps = 2
    state._load_stats_window_start_index = 0
    state._has_fresh_recorded_load = True
    state._pending_async_stats_snapshot = None
    state.get_rank_node_ids = lambda: np.array([0, 0])
    state.rearrange_event = MagicMock()

    state.rearrange()

    # Foreground did only 1 Gloo collective, binned local slices, and deferred P2P reduction to background.
    assert len(cpu_calls) == 1
    assert len(p2p_calls) == 0
    assert model_state.rebalanced is True
    assert state._has_fresh_recorded_load is False
    snapshot = state._pending_async_stats_snapshot
    assert snapshot is not None
    assert snapshot.model_snapshots["model"].is_binned is True
    assert snapshot.model_snapshots["model"].samples.shape == (2, 3, 2)

    # Foreground mutates window and mapping before background worker runs.
    window.zero_()
    model_state.physical_to_logical_map.zero_()
    state._pending_async_stats_snapshot = None

    prepared = state.prepare_async_load_snapshot(snapshot, stream=None, eplb_group_coord=group)
    assert prepared is not None
    assert len(p2p_calls) == 2
    assert p2p_calls[0][0] == "isend" and p2p_calls[0][3] == 0
    assert p2p_calls[1][0] == "irecv" and p2p_calls[1][3] == 0
    owned_stats, snap_p2l = prepared["model"]
    assert isinstance(owned_stats, OwnedLayerLoadStats)
    assert owned_stats.values.is_cpu
    assert snap_p2l.is_cpu
    np.testing.assert_array_equal(owned_stats.layer_indices, [1])
    # Layer 1 p2l=[1, 0, 0, 1]: rank 0 slots [5, 3] + rank 1 slots [7, 11] -> logical [10, 16]; step 1 -> [48, 54].
    torch.testing.assert_close(owned_stats.values, torch.tensor([[[10, 16]], [[48, 54]]], dtype=torch.int32))
    torch.testing.assert_close(snap_p2l, p2l)


def test_prepare_async_load_snapshot_aborts_collectively_on_generation_mismatch(monkeypatch):
    group = SimpleNamespace(
        device_group=SimpleNamespace(rank=lambda: 0, size=lambda: 2),
        cpu_group=SimpleNamespace(rank=lambda: 0, size=lambda: 2),
    )

    def remote_mismatch_all_reduce(flag, *, group):
        # Local rank valid (1), remote rank expired (0) -> sum is 1 != 2.
        assert flag.item() == 1

    monkeypatch.setattr(state_module, "all_reduce", remote_mismatch_all_reduce)
    monkeypatch.setattr(
        state_module,
        "reduce_scatter_tensor",
        lambda *_args, **_kwargs: pytest.fail("expired snapshot must not enter reduce_scatter_tensor"),
    )
    monkeypatch.setattr(
        state_module,
        "isend",
        lambda *_args, **_kwargs: pytest.fail("expired snapshot must not enter isend"),
    )
    monkeypatch.setattr(
        state_module,
        "irecv",
        lambda *_args, **_kwargs: pytest.fail("expired snapshot must not enter irecv"),
    )

    model_state = _model_state(rebalanced=True, _load_mapping_generation=1)
    state = AscendEplbState.__new__(AscendEplbState)
    state._suspended = False
    state._stop_async = state_module.threading.Event()
    state.ft_reset_epoch = 0
    state.model_states = {"model": model_state}
    state.policy = SimpleNamespace(
        prepare_local_load_stats=MagicMock(side_effect=AssertionError("expired snapshot must not bin"))
    )
    snapshot = state_module._AsyncStatsSnapshot(
        model_snapshots={
            "model": state_module._ModelLoadSnapshot(
                samples=torch.ones((1, 2, 2), dtype=torch.int32),
                physical_to_logical_map=torch.zeros((2, 4), dtype=torch.int32),
                local_slot_start=0,
                local_slot_count=2,
                generation=1,
                num_layers=2,
                num_logical_experts=2,
                num_physical_experts=4,
                num_expert_groups=1,
                is_local_slice=True,
            )
        },
        included_step_count=1,
        num_gpus=2,
        num_nodes=1,
        ft_reset_epoch=0,
        use_owner_shard=True,
    )

    assert state.prepare_async_load_snapshot(snapshot, stream=None, eplb_group_coord=group) is None


def test_coalesced_steps_does_not_diverge_when_one_rank_has_empty_local_window(monkeypatch):
    group = SimpleNamespace(
        device_group=SimpleNamespace(rank=lambda: 0, size=lambda: 2),
        cpu_group=SimpleNamespace(rank=lambda: 0, size=lambda: 2),
    )
    monkeypatch.setattr(state_module, "get_eplb_group", lambda: group)

    rank0_state = AscendEplbState.__new__(AscendEplbState)
    rank0_state.expert_load_window_size = 2
    rank0_state._local_load_collection_mask = torch.zeros(2, dtype=torch.int32)
    rank0_state._physical_load_sample_slots = torch.full((2,), -1, dtype=torch.long)
    rank0_state._num_recorded_load_steps = 0
    rank0_state._load_stats_window_start_index = 0
    rank0_state._has_fresh_recorded_load = False
    rank0_state.model_states = {}

    rank1_state = AscendEplbState.__new__(AscendEplbState)
    rank1_state.expert_load_window_size = 2
    rank1_state._local_load_collection_mask = torch.tensor([1, 0], dtype=torch.int32)
    rank1_state._physical_load_sample_slots = torch.tensor([0, -1], dtype=torch.long)
    rank1_state._num_recorded_load_steps = 1
    rank1_state._load_stats_window_start_index = 0
    rank1_state._has_fresh_recorded_load = True
    rank1_state.model_states = {}

    reduced_payload = torch.tensor([1, 1, 0], dtype=torch.int32)
    monkeypatch.setattr(
        state_module,
        "all_reduce",
        lambda tensor, *, group: tensor.copy_(reduced_payload),
    )

    fresh0, steps0 = rank0_state._resolve_fresh_and_included_load_steps(check_fresh=True)
    fresh1, steps1 = rank1_state._resolve_fresh_and_included_load_steps(check_fresh=True)

    assert fresh0 is True and fresh1 is True
    torch.testing.assert_close(steps0, torch.tensor([0], dtype=torch.long))
    torch.testing.assert_close(steps1, torch.tensor([0], dtype=torch.long))


def test_ft_reset_prevents_stale_writeback_and_snapshot_buffer_overwrite(monkeypatch):
    group = SimpleNamespace(
        device_group=SimpleNamespace(rank=lambda: 0, size=lambda: 2),
        cpu_group=SimpleNamespace(rank=lambda: 0, size=lambda: 2),
    )
    monkeypatch.setattr(state_module, "get_eplb_group", lambda: group)
    monkeypatch.setattr(
        state_module,
        "all_reduce",
        lambda tensor, *, group: tensor.mul_(2),
    )

    layers = [SimpleNamespace(eplb_state=AscendEplbLayerState()) for _ in range(2)]
    for layer in layers:
        layer.eplb_state.local_expert_start = 0
        layer.eplb_state.local_expert_count = 2
    window = torch.full((2, 2, 4), 3, dtype=torch.int32)
    p2l = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=torch.int32)
    model_state = _model_state(
        model=SimpleNamespace(
            moe_layers=layers,
            num_logical_experts=2,
            num_physical_experts=4,
            num_expert_groups=1,
        ),
        physical_to_logical_map=p2l.clone(),
        expert_load_window=window,
        rebalanced=False,
        eplb_stats=None,
        _policy_load_stats=None,
        _policy_load_generation=-1,
    )
    state = AscendEplbState.__new__(AscendEplbState)
    state._suspended = False
    state.static_mode = False
    state.is_async = True
    state.device = torch.device("cpu")
    state._stop_async = state_module.threading.Event()
    state.ft_reset_epoch = 0
    state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
    state.policy = SimpleNamespace(
        supports_owned_layer_load_stats=True,
        prepare_local_load_stats=lambda samples: PreparedLoadStats(samples, np.ones(samples.shape[0], dtype=np.int64)),
    )
    state.model_states = {"model": model_state}
    state.expert_load_window_size = 2
    state._local_load_collection_mask = torch.tensor([1, 1], dtype=torch.int32)
    state._physical_load_sample_slots = torch.tensor([0, 1], dtype=torch.long)
    state._num_recorded_load_steps = 2
    state._load_stats_window_start_index = 0
    state._has_fresh_recorded_load = True
    state._pending_async_stats_snapshot = None
    state._snapshot_lock = state_module.threading.RLock()
    state._reusable_snapshot_lease = None
    state._active_snapshot_lease = None
    state.get_rank_node_ids = lambda: np.array([0, 0])
    state.rearrange_event = MagicMock()

    snap_1 = state._capture_async_load_snapshot(torch.tensor([0, 1], dtype=torch.long), allow_owner_shard=True)
    state.publish_async_load_snapshot(snap_1)
    assert state._pop_pending_async_load_snapshot() is snap_1

    captured_snap_2 = []

    def fake_isend(tensor, *, group, tag=0, group_dst):
        return SimpleNamespace(wait=lambda: None)

    def fake_irecv(tensor, *, group, tag=0, group_src):
        def finish():
            tensor.copy_(torch.full_like(tensor, 3))
            if not captured_snap_2:
                # Simulate FT retry + immediate foreground cycle 2 before worker 1 finishes.
                state.ft_reset_epoch += 1
                model_state.rebalanced = False
                window.fill_(9)
                snap_2 = state._capture_async_load_snapshot(
                    torch.tensor([0, 1], dtype=torch.long), allow_owner_shard=True
                )
                state.publish_async_load_snapshot(snap_2)
                captured_snap_2.append(snap_2)

        return SimpleNamespace(wait=finish)

    monkeypatch.setattr(state_module, "isend", fake_isend)
    monkeypatch.setattr(state_module, "irecv", fake_irecv)
    monkeypatch.setattr(
        state_module,
        "reduce_scatter_tensor",
        lambda *_args, **_kwargs: pytest.fail("background snapshot must not call HCCL reduce_scatter_tensor"),
    )

    res_1 = state.prepare_async_load_snapshot(snap_1, stream=None, eplb_group_coord=group)
    assert res_1 is None
    assert model_state._policy_load_stats is None
    assert model_state.eplb_stats is None

    assert len(captured_snap_2) == 1
    snap_2 = captured_snap_2[0]
    assert snap_2.model_snapshots["model"].samples.data_ptr() != snap_1.model_snapshots["model"].samples.data_ptr()
    assert (
        snap_2.model_snapshots["model"].physical_to_logical_map.data_ptr()
        != snap_1.model_snapshots["model"].physical_to_logical_map.data_ptr()
    )
    assert snap_1.model_snapshots["model"].samples.eq(3).all()

    assert state._pop_pending_async_load_snapshot() is snap_2
    res_2 = state.prepare_async_load_snapshot(snap_2, stream=None, eplb_group_coord=group)
    assert res_2 is not None
    state.acknowledge_async_load_snapshot(None, torch.device("cpu"), snapshot=snap_2)
    assert model_state._policy_load_stats is res_2["model"][0]


def test_publish_async_load_snapshot_handles_unconsumed_event_after_ft_reset():
    record_calls = 0
    recorded_flag = state_module.threading.Event()

    def record():
        nonlocal record_calls
        if recorded_flag.is_set():
            raise RuntimeError("CpuGpuEvent.record() called before the previous event was consumed by wait()")
        recorded_flag.set()
        record_calls += 1

    state = AscendEplbState.__new__(AscendEplbState)
    state.model_states = {"model": _model_state(rebalanced=False)}
    state._pending_async_stats_snapshot = None
    state._snapshot_lock = state_module.threading.RLock()
    state._reusable_snapshot_lease = None
    state._active_snapshot_lease = None
    state.rearrange_event = SimpleNamespace(_recorded=recorded_flag, record=record)

    lease_1 = state_module._SnapshotBufferLease({}, {}, state_module.threading.Event())
    lease_2 = state_module._SnapshotBufferLease({}, {}, state_module.threading.Event())
    snap_1 = state_module._AsyncStatsSnapshot(
        model_snapshots={
            "model": state_module._ModelLoadSnapshot(
                samples=torch.ones((1, 1, 1), dtype=torch.int32),
                physical_to_logical_map=torch.zeros((1, 2), dtype=torch.int32),
                local_slot_start=0,
                local_slot_count=1,
                generation=0,
                num_layers=1,
                num_logical_experts=1,
                num_physical_experts=2,
                num_expert_groups=1,
                is_local_slice=True,
            )
        },
        included_step_count=1,
        num_gpus=1,
        num_nodes=1,
        ft_reset_epoch=0,
        use_owner_shard=False,
        lease=lease_1,
    )
    snap_2 = state_module._AsyncStatsSnapshot(
        model_snapshots=snap_1.model_snapshots,
        included_step_count=1,
        num_gpus=1,
        num_nodes=1,
        ft_reset_epoch=1,
        use_owner_shard=False,
        lease=lease_2,
    )

    state.publish_async_load_snapshot(snap_1)
    state.publish_async_load_snapshot(snap_2)

    assert record_calls == 1
    assert lease_1.released.is_set()
    assert state._pop_pending_async_load_snapshot() is snap_2


def test_ft_reset_keeps_snapshot_collectives_off_rebuilt_cpu_group(monkeypatch):
    old_cpu_group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    new_cpu_group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    group = SimpleNamespace(cpu_group=old_cpu_group, device_group=object())
    monkeypatch.setattr(state_module, "get_eplb_group", lambda: group)
    state = AscendEplbState.__new__(AscendEplbState)
    state.ft_reset_epoch = 0
    state.model_states = {"model": _model_state(rebalanced=True, _load_mapping_generation=0)}
    state.policy = SimpleNamespace(prepare_local_load_stats=MagicMock())
    snapshot = state_module._AsyncStatsSnapshot(
        model_snapshots={
            "model": SimpleNamespace(samples=torch.zeros((1, 1, 1)), generation=0),
        },
        included_step_count=1,
        num_gpus=2,
        num_nodes=1,
        ft_reset_epoch=0,
        use_owner_shard=True,
    )
    state.rearrange_event = MagicMock()
    state.publish_async_load_snapshot(snapshot)

    state.ft_reset_epoch += 1
    group.cpu_group = new_cpu_group
    all_reduce = MagicMock()
    monkeypatch.setattr(state_module, "all_reduce", all_reduce)

    assert state.prepare_async_load_snapshot(snapshot, stream=None, eplb_group_coord=group) is None
    all_reduce.assert_not_called()
    state.policy.prepare_local_load_stats.assert_not_called()


def test_capture_async_load_snapshot_reuses_buffers_across_inference_mode(monkeypatch):
    group = SimpleNamespace(
        device_group=SimpleNamespace(rank=lambda: 0, size=lambda: 2),
        cpu_group=SimpleNamespace(rank=lambda: 0, size=lambda: 2),
    )
    monkeypatch.setattr(state_module, "get_eplb_group", lambda: group)

    layers = [SimpleNamespace(eplb_state=AscendEplbLayerState()) for _ in range(2)]
    for layer in layers:
        layer.eplb_state.local_expert_start = 0
        layer.eplb_state.local_expert_count = 2
    window = torch.full((2, 2, 4), 3, dtype=torch.int32)
    p2l = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=torch.int32)
    model_state = _model_state(
        model=SimpleNamespace(
            moe_layers=layers,
            num_logical_experts=2,
            num_physical_experts=4,
            num_expert_groups=1,
        ),
        physical_to_logical_map=p2l.clone(),
        expert_load_window=window,
    )
    state = AscendEplbState.__new__(AscendEplbState)
    state.device = torch.device("cpu")
    state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
    state.policy = SimpleNamespace(supports_owned_layer_load_stats=True)
    state.model_states = {"model": model_state}
    state.expert_load_window_size = 2
    state._physical_load_sample_slots = torch.tensor([0, 1], dtype=torch.long)
    state.ft_reset_epoch = 0
    state._snapshot_lock = state_module.threading.RLock()
    state._reusable_snapshot_lease = None
    state._active_snapshot_lease = None
    state.get_rank_node_ids = lambda: np.array([0, 0])

    steps = torch.tensor([0, 1], dtype=torch.long)
    with torch.inference_mode():
        snap_1 = state._capture_async_load_snapshot(steps, allow_owner_shard=True)
    snap_1_samples = snap_1.model_snapshots["model"].samples
    snap_1_p2l = snap_1.model_snapshots["model"].physical_to_logical_map
    assert not snap_1_samples.is_inference()
    assert not snap_1_p2l.is_inference()
    sample_ptr = snap_1_samples.data_ptr()
    p2l_ptr = snap_1_p2l.data_ptr()
    state.acknowledge_async_load_snapshot(None, torch.device("cpu"), snapshot=snap_1)

    window.fill_(7)
    updated_p2l = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=torch.int32)
    model_state.physical_to_logical_map.copy_(updated_p2l)
    with torch.inference_mode(False):
        snap_2 = state._capture_async_load_snapshot(steps, allow_owner_shard=True)
    snap_2_samples = snap_2.model_snapshots["model"].samples
    snap_2_p2l = snap_2.model_snapshots["model"].physical_to_logical_map
    assert snap_2_samples.data_ptr() == sample_ptr
    assert snap_2_p2l.data_ptr() == p2l_ptr
    assert snap_2_samples.eq(7).all()
    torch.testing.assert_close(snap_2_p2l, updated_p2l)
    state.acknowledge_async_load_snapshot(None, torch.device("cpu"), snapshot=snap_2)

    state._physical_load_sample_slots = torch.tensor([0, -1], dtype=torch.long)
    window[0].fill_(11)
    with torch.inference_mode(False):
        snap_3 = state._capture_async_load_snapshot(steps, allow_owner_shard=True)
    snap_3_samples = snap_3.model_snapshots["model"].samples
    assert snap_3_samples.data_ptr() == sample_ptr
    assert snap_3_samples[0].eq(11).all()
    assert snap_3_samples[1].eq(0).all()


def test_capture_async_load_snapshot_releases_lease_on_error(monkeypatch):
    layers = [SimpleNamespace(eplb_state=AscendEplbLayerState()) for _ in range(1)]
    layers[0].eplb_state.local_expert_start = 0
    layers[0].eplb_state.local_expert_count = 2
    model_state = _model_state(
        model=SimpleNamespace(
            moe_layers=layers,
            num_logical_experts=2,
            num_physical_experts=2,
            num_expert_groups=1,
        ),
        physical_to_logical_map=torch.tensor([[0, 1]], dtype=torch.int32),
        expert_load_window=torch.ones((1, 1, 2), dtype=torch.int32),
    )
    state = AscendEplbState.__new__(AscendEplbState)
    state.model_states = {"model": model_state}
    state.expert_load_window_size = 1
    state._snapshot_lock = state_module.threading.RLock()
    state._reusable_snapshot_lease = None
    state._active_snapshot_lease = None
    monkeypatch.setattr(
        state,
        "_gather_local_physical_samples",
        MagicMock(side_effect=RuntimeError("boom")),
    )

    with pytest.raises(RuntimeError, match="boom"):
        state._capture_async_load_snapshot(torch.tensor([0], dtype=torch.long), allow_owner_shard=False)

    assert state._active_snapshot_lease is None
    assert state._reusable_snapshot_lease is not None
    assert state._reusable_snapshot_lease.released.is_set()


def test_failed_snapshot_wait_preserves_consumer_ack(monkeypatch):
    state = AscendEplbState.__new__(AscendEplbState)
    state.model_states = {"model": _model_state(expert_load_window=torch.empty(0, device="meta"))}
    lease, _ = state._acquire_snapshot_lease()
    consumer_ack = object()
    state._release_snapshot_lease(lease, ack_event=consumer_ack)
    stream = MagicMock()
    stream.wait_event.side_effect = RuntimeError("wait failed")
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: stream)

    with pytest.raises(RuntimeError, match="wait failed"):
        state._capture_async_load_snapshot(torch.tensor([0]), allow_owner_shard=False)

    stream.wait_event.assert_called_once_with(consumer_ack)
    reused, ack_event = state._acquire_snapshot_lease()
    assert reused is lease
    assert ack_event is consumer_ack


@pytest.mark.parametrize("record_fails", [False, True])
def test_failed_snapshot_fences_device_writes_before_reuse(monkeypatch, record_fails):
    model_state = _model_state(
        model=SimpleNamespace(moe_layers=[], num_logical_experts=2, num_physical_experts=2, num_expert_groups=1),
        expert_load_window=torch.empty((1, 1, 2), dtype=torch.int32, device="meta"),
        physical_to_logical_map=torch.empty((1, 2), dtype=torch.int32, device="meta"),
    )
    state = AscendEplbState.__new__(AscendEplbState)
    state.model_states = {"model": model_state}
    state._physical_load_sample_slots = torch.tensor([0])
    lease, _ = state._acquire_snapshot_lease()
    consumer_ack = object()
    state._release_snapshot_lease(lease, ack_event=consumer_ack)
    stream = MagicMock()
    producer_done = MagicMock()
    if record_fails:
        producer_done.record.side_effect = RuntimeError("event record failed")
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: stream)
    monkeypatch.setattr(torch, "Event", lambda: producer_done)
    monkeypatch.setattr(state_module, "get_eplb_group", MagicMock(side_effect=RuntimeError("capture failed")))

    with pytest.raises(RuntimeError, match="capture failed"):
        state._capture_async_load_snapshot(torch.tensor([0]), allow_owner_shard=False)

    stream.wait_event.assert_called_once_with(consumer_ack)
    producer_done.record.assert_called_once_with(stream)
    if record_fails:
        assert state._active_snapshot_lease is lease
        with pytest.raises(RuntimeError, match="snapshot writes"):
            state._acquire_snapshot_lease()
        state._async_cycle_lock = state_module.threading.Lock()
        state.wait_for_async_ft_quiescence(0)
        recovered_lease, _ = state._acquire_snapshot_lease()
        assert recovered_lease is not lease
    else:
        retry_stream = MagicMock()
        retry_stream.wait_event.side_effect = RuntimeError("retry wait failed")
        monkeypatch.setattr(torch.accelerator, "current_stream", lambda: retry_stream)
        with pytest.raises(RuntimeError, match="retry wait failed"):
            state._capture_async_load_snapshot(torch.tensor([0]), allow_owner_shard=False)
        retry_stream.wait_event.assert_called_once_with(producer_done)
        reused, ack_event = state._acquire_snapshot_lease()
        assert reused is lease
        assert ack_event is producer_done


def test_capture_async_load_snapshot_binned_reuses_buffers_across_inference_mode(monkeypatch):
    group = SimpleNamespace(
        device_group=SimpleNamespace(rank=lambda: 0, size=lambda: 2),
        cpu_group=SimpleNamespace(rank=lambda: 0, size=lambda: 2),
    )
    monkeypatch.setattr(state_module, "get_eplb_group", lambda: group)

    layers = [SimpleNamespace(eplb_state=AscendEplbLayerState()) for _ in range(2)]
    for layer in layers:
        layer.eplb_state.local_expert_start = 0
        layer.eplb_state.local_expert_count = 2
    window = torch.full((4, 2, 4), 3, dtype=torch.int32)
    p2l = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=torch.int32)
    model_state = _model_state(
        model=SimpleNamespace(
            moe_layers=layers,
            num_logical_experts=2,
            num_physical_experts=4,
            num_expert_groups=1,
        ),
        physical_to_logical_map=p2l.clone(),
        expert_load_window=window,
    )
    state = AscendEplbState.__new__(AscendEplbState)
    state.device = torch.device("cpu")
    state.parallel_config = SimpleNamespace(enable_elastic_ep=False)
    state.policy = SimpleNamespace(
        supports_owned_layer_load_stats=True,
        config=SimpleNamespace(load_window_bins=2),
        prepare_local_load_stats=lambda samples: PreparedLoadStats(
            samples.reshape(2, 2, *samples.shape[1:]).sum(dim=1, dtype=samples.dtype),
            np.array([2, 2], dtype=np.int64),
        ),
    )
    state.model_states = {"model": model_state}
    state.expert_load_window_size = 4
    state._physical_load_sample_slots = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    state.ft_reset_epoch = 0
    state._snapshot_lock = state_module.threading.RLock()
    state._reusable_snapshot_lease = None
    state._active_snapshot_lease = None
    state.get_rank_node_ids = lambda: np.array([0, 0])

    steps = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    with torch.inference_mode():
        snap_1 = state._capture_async_load_snapshot(steps, allow_owner_shard=True)
    snap_1_samples = snap_1.model_snapshots["model"].samples
    snap_1_p2l = snap_1.model_snapshots["model"].physical_to_logical_map
    assert snap_1.model_snapshots["model"].is_binned is True
    assert not snap_1_samples.is_inference()
    assert not snap_1_p2l.is_inference()
    assert snap_1_samples.eq(6).all()
    sample_ptr = snap_1_samples.data_ptr()
    p2l_ptr = snap_1_p2l.data_ptr()
    state.acknowledge_async_load_snapshot(None, torch.device("cpu"), snapshot=snap_1)

    window.fill_(5)
    with torch.inference_mode(False):
        snap_2 = state._capture_async_load_snapshot(steps, allow_owner_shard=True)
    assert snap_2.model_snapshots["model"].samples.data_ptr() == sample_ptr
    assert snap_2.model_snapshots["model"].physical_to_logical_map.data_ptr() == p2l_ptr
    assert snap_2.model_snapshots["model"].samples.eq(10).all()


def test_reduce_snapshot_on_cpu_p2p_multi_rank_and_fewer_layers_than_ranks(monkeypatch):
    monkeypatch.setattr(
        state_module,
        "reduce_scatter_tensor",
        lambda *_args, **_kwargs: pytest.fail("CPU Gloo reduction must not call reduce_scatter_tensor"),
    )

    world_size = 4
    bins = 2
    slot_count = 3
    num_phys = world_size * slot_count
    models_cfg = {
        "target": (5, 4, torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]] * 5, dtype=torch.int32)),
        "draft": (2, 4, torch.tensor([[3, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0]] * 2, dtype=torch.int32)),
    }

    rng = torch.Generator().manual_seed(42)
    full_phys_by_model = {
        key: torch.randint(0, 20, (bins, num_layers, num_phys), generator=rng, dtype=torch.int32)
        for key, (num_layers, _, _) in models_cfg.items()
    }
    sample_counts = np.array([3, 5], dtype=np.int64)

    states = []
    snapshots = []
    cpu_inputs = []
    groups_list = []

    for rank in range(world_size):
        cpu_group = SimpleNamespace(rank=lambda r=rank: r, size=lambda: world_size)
        groups = state_module._EplbProcessGroups(cpu_group=cpu_group, device_group=cpu_group)
        groups_list.append(groups)

        state = AscendEplbState.__new__(AscendEplbState)
        state.model_states = {}
        model_snapshots = {}
        rank_cpu_inputs = {}
        for key, (num_layers, num_logical, p2l) in models_cfg.items():
            state.model_states[key] = _model_state(
                model=SimpleNamespace(
                    num_logical_experts=num_logical,
                    num_physical_experts=num_phys,
                    num_expert_groups=1,
                )
            )
            local_slice = full_phys_by_model[key][:, :, rank * slot_count : (rank + 1) * slot_count].clone()
            model_snapshots[key] = state_module._ModelLoadSnapshot(
                samples=local_slice,
                physical_to_logical_map=p2l.clone(),
                local_slot_start=rank * slot_count,
                local_slot_count=slot_count,
                generation=7,
                num_layers=num_layers,
                num_logical_experts=num_logical,
                num_physical_experts=num_phys,
                num_expert_groups=1,
                is_local_slice=True,
                sample_counts=sample_counts,
                is_binned=True,
            )
            rank_cpu_inputs[key] = (PreparedLoadStats(local_slice, sample_counts), p2l.clone())
        states.append(state)
        snapshots.append(
            state_module._AsyncStatsSnapshot(
                model_snapshots=model_snapshots,
                included_step_count=8,
                num_gpus=world_size,
                num_nodes=1,
                ft_reset_epoch=0,
                use_owner_shard=True,
                groups=groups,
            )
        )
        cpu_inputs.append(rank_cpu_inputs)

    p2p_mailboxes: dict[tuple[int, int, int], torch.Tensor] = {}
    mailbox_cond = state_module.threading.Condition()
    all_reduce_lock = state_module.threading.Lock()
    all_reduce_barrier = state_module.threading.Barrier(world_size)
    all_reduce_bufs: list[torch.Tensor] = []
    thread_results: dict[int, dict[str, PreparedLoadStats | OwnedLayerLoadStats]] = {}
    thread_errors: list[BaseException] = []

    def synchronized_all_reduce(tensor, *, group):
        with all_reduce_lock:
            all_reduce_bufs.append(tensor)
        all_reduce_barrier.wait(timeout=5)
        total = sum(buf.clone() for buf in all_reduce_bufs)
        all_reduce_barrier.wait(timeout=5)
        tensor.copy_(total)
        all_reduce_barrier.wait(timeout=5)
        if group.rank() == 0:
            with all_reduce_lock:
                all_reduce_bufs.clear()
        all_reduce_barrier.wait(timeout=5)

    def fake_isend(tensor, *, group, tag=0, group_dst):
        src = group.rank()
        assert group_dst != src
        with mailbox_cond:
            p2p_mailboxes[(src, group_dst, tag)] = tensor.clone()
            mailbox_cond.notify_all()
        return SimpleNamespace(wait=lambda: None)

    def fake_irecv(tensor, *, group, tag=0, group_src):
        dst = group.rank()
        assert group_src != dst

        def finish():
            with mailbox_cond:
                while (group_src, dst, tag) not in p2p_mailboxes:
                    if not mailbox_cond.wait(timeout=5):
                        raise TimeoutError(f"Missing P2P message {(group_src, dst, tag)}")
                tensor.copy_(p2p_mailboxes.pop((group_src, dst, tag)))

        return SimpleNamespace(wait=finish)

    monkeypatch.setattr(state_module, "all_reduce", synchronized_all_reduce)
    monkeypatch.setattr(state_module, "isend", fake_isend)
    monkeypatch.setattr(state_module, "irecv", fake_irecv)

    def run_rank(r: int) -> None:
        try:
            thread_results[r] = states[r]._reduce_snapshot_on_cpu(snapshots[r], cpu_inputs[r], groups_list[r])
        except BaseException as exc:  # pragma: no cover - surfaced below
            thread_errors.append(exc)

    threads = [state_module.threading.Thread(target=run_rank, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert not thread_errors
    assert not p2p_mailboxes

    for key, (num_layers, _num_logical, p2l) in models_cfg.items():
        expected_full = AscendEplbState._map_physical_stats_to_logical(
            states[0].model_states[key],
            PreparedLoadStats(full_phys_by_model[key], sample_counts),
            physical_to_logical_map=p2l,
        ).values
        for rank in range(world_size):
            owned = thread_results[rank][key]
            assert isinstance(owned, OwnedLayerLoadStats)
            assert owned.values.is_cpu
            expected_indices = np.arange(rank, num_layers, world_size, dtype=np.int64)
            np.testing.assert_array_equal(owned.layer_indices, expected_indices)
            torch.testing.assert_close(owned.values, expected_full[:, expected_indices, :])
            assert owned.generation == 7


def test_reduce_snapshot_on_cpu_falls_back_to_cpu_all_reduce_for_non_local_slice(monkeypatch):
    group = SimpleNamespace(
        device_group=SimpleNamespace(rank=lambda: 1, size=lambda: 2),
        cpu_group=SimpleNamespace(rank=lambda: 1, size=lambda: 2),
    )
    groups = state_module._EplbProcessGroups.capture(group)
    monkeypatch.setattr(
        state_module,
        "reduce_scatter_tensor",
        lambda *_args, **_kwargs: pytest.fail("fallback must not call reduce_scatter_tensor"),
    )
    monkeypatch.setattr(
        state_module,
        "isend",
        lambda *_args, **_kwargs: pytest.fail("non-local slice must fall back to CPU all_reduce"),
    )
    monkeypatch.setattr(
        state_module,
        "irecv",
        lambda *_args, **_kwargs: pytest.fail("non-local slice must fall back to CPU all_reduce"),
    )
    all_reduce_calls = []

    def fake_all_reduce(tensor, *, group):
        assert tensor.is_cpu
        all_reduce_calls.append(tensor.clone())
        tensor.mul_(2)

    monkeypatch.setattr(state_module, "all_reduce", fake_all_reduce)

    state = AscendEplbState.__new__(AscendEplbState)
    state.model_states = {
        "model": _model_state(
            model=SimpleNamespace(num_logical_experts=2, num_physical_experts=2, num_expert_groups=1),
        )
    }
    p2l = torch.tensor([[0, 1], [1, 0], [0, 1]], dtype=torch.int32)
    phys = torch.tensor([[[1, 2], [3, 4], [5, 6]]], dtype=torch.int32)
    sample_counts = np.array([1], dtype=np.int64)
    snapshot = state_module._AsyncStatsSnapshot(
        model_snapshots={
            "model": state_module._ModelLoadSnapshot(
                samples=phys,
                physical_to_logical_map=p2l,
                local_slot_start=0,
                local_slot_count=2,
                generation=3,
                num_layers=3,
                num_logical_experts=2,
                num_physical_experts=2,
                num_expert_groups=1,
                is_local_slice=False,
                sample_counts=sample_counts,
                is_binned=True,
            )
        },
        included_step_count=1,
        num_gpus=2,
        num_nodes=1,
        ft_reset_epoch=0,
        use_owner_shard=True,
        groups=groups,
    )

    reduced = state._reduce_snapshot_on_cpu(snapshot, {"model": (PreparedLoadStats(phys, sample_counts), p2l)}, groups)

    assert len(all_reduce_calls) == 2
    assert int(all_reduce_calls[0].item()) == 0
    owned = reduced["model"]
    assert isinstance(owned, OwnedLayerLoadStats)
    assert owned.values.is_cpu
    np.testing.assert_array_equal(owned.layer_indices, [1])
    # Layer 1 has p2l [1, 0] and phys [3, 4] -> local logical [4, 3] -> x2 = [8, 6].
    torch.testing.assert_close(owned.values, torch.tensor([[[8, 6]]], dtype=torch.int32))


def test_reduce_snapshot_on_cpu_divergent_slice_consensus_falls_back_to_all_reduce(monkeypatch):
    monkeypatch.setattr(
        state_module,
        "reduce_scatter_tensor",
        lambda *_args, **_kwargs: pytest.fail("fallback must not call reduce_scatter_tensor"),
    )
    monkeypatch.setattr(
        state_module,
        "isend",
        lambda *_args, **_kwargs: pytest.fail("divergent slice eligibility must fall back to CPU all_reduce"),
    )
    monkeypatch.setattr(
        state_module,
        "irecv",
        lambda *_args, **_kwargs: pytest.fail("divergent slice eligibility must fall back to CPU all_reduce"),
    )

    world_size = 4
    bins = 2
    num_layers = 5
    num_logical = 4
    slot_count = 3
    num_phys = world_size * slot_count
    p2l = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]] * num_layers, dtype=torch.int32)
    rng = torch.Generator().manual_seed(99)
    full_phys = torch.randint(0, 20, (bins, num_layers, num_phys), generator=rng, dtype=torch.int32)
    sample_counts = np.array([2, 3], dtype=np.int64)

    states = []
    snapshots = []
    cpu_inputs = []
    groups_list = []

    for rank in range(world_size):
        cpu_group = SimpleNamespace(rank=lambda r=rank: r, size=lambda: world_size)
        groups = state_module._EplbProcessGroups(cpu_group=cpu_group, device_group=cpu_group)
        groups_list.append(groups)
        state = AscendEplbState.__new__(AscendEplbState)
        state.model_states = {
            "model": _model_state(
                model=SimpleNamespace(
                    num_logical_experts=num_logical,
                    num_physical_experts=num_phys,
                    num_expert_groups=1,
                )
            )
        }
        if rank == 0:
            # Rank 0 fell back to full-width snapshot while ranks 1..3 hold local slices.
            rank_phys = torch.zeros_like(full_phys)
            rank_phys[:, :, :slot_count] = full_phys[:, :, :slot_count]
            snap_entry = state_module._ModelLoadSnapshot(
                samples=rank_phys,
                physical_to_logical_map=p2l.clone(),
                local_slot_start=0,
                local_slot_count=num_phys,
                generation=1,
                num_layers=num_layers,
                num_logical_experts=num_logical,
                num_physical_experts=num_phys,
                num_expert_groups=1,
                is_local_slice=False,
                sample_counts=sample_counts,
                is_binned=True,
            )
        else:
            rank_phys = full_phys[:, :, rank * slot_count : (rank + 1) * slot_count].clone()
            snap_entry = state_module._ModelLoadSnapshot(
                samples=rank_phys,
                physical_to_logical_map=p2l.clone(),
                local_slot_start=rank * slot_count,
                local_slot_count=slot_count,
                generation=1,
                num_layers=num_layers,
                num_logical_experts=num_logical,
                num_physical_experts=num_phys,
                num_expert_groups=1,
                is_local_slice=True,
                sample_counts=sample_counts,
                is_binned=True,
            )
        states.append(state)
        snapshots.append(
            state_module._AsyncStatsSnapshot(
                model_snapshots={"model": snap_entry},
                included_step_count=5,
                num_gpus=world_size,
                num_nodes=1,
                ft_reset_epoch=0,
                use_owner_shard=True,
                groups=groups,
            )
        )
        cpu_inputs.append({"model": (PreparedLoadStats(rank_phys, sample_counts), p2l.clone())})

    all_reduce_lock = state_module.threading.Lock()
    all_reduce_barrier = state_module.threading.Barrier(world_size)
    all_reduce_bufs: list[torch.Tensor] = []
    thread_results: dict[int, dict[str, PreparedLoadStats | OwnedLayerLoadStats]] = {}
    thread_errors: list[BaseException] = []

    def synchronized_all_reduce(tensor, *, group):
        with all_reduce_lock:
            all_reduce_bufs.append(tensor)
        all_reduce_barrier.wait(timeout=5)
        total = sum(buf.clone() for buf in all_reduce_bufs)
        all_reduce_barrier.wait(timeout=5)
        tensor.copy_(total)
        all_reduce_barrier.wait(timeout=5)
        if group.rank() == 0:
            with all_reduce_lock:
                all_reduce_bufs.clear()
        all_reduce_barrier.wait(timeout=5)

    monkeypatch.setattr(state_module, "all_reduce", synchronized_all_reduce)

    def run_rank(r: int) -> None:
        try:
            thread_results[r] = states[r]._reduce_snapshot_on_cpu(snapshots[r], cpu_inputs[r], groups_list[r])
        except BaseException as exc:  # pragma: no cover - surfaced below
            thread_errors.append(exc)

    threads = [state_module.threading.Thread(target=run_rank, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert not thread_errors

    expected_full = AscendEplbState._map_physical_stats_to_logical(
        states[0].model_states["model"],
        PreparedLoadStats(full_phys, sample_counts),
        physical_to_logical_map=p2l,
    ).values
    for rank in range(world_size):
        owned = thread_results[rank]["model"]
        assert isinstance(owned, OwnedLayerLoadStats)
        expected_indices = np.arange(rank, num_layers, world_size, dtype=np.int64)
        np.testing.assert_array_equal(owned.layer_indices, expected_indices)
        torch.testing.assert_close(owned.values, expected_full[:, expected_indices, :])
