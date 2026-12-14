# SPDX-License-Identifier: MIT
"""A DSpark ragged verify on FULL graphs: the rows decodes are recorded over
(`decode_row_tiers`), the recording a step replays (`ragged_graph_rows`),
what such a step costs (`capacity_step_ms`), and which backends may take it."""

import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_ops.attentions.token_layout.decode import capture_query_lengths
from atom.spec_decode.dspark_scheduler import (
    capacity_step_ms,
    decode_row_tiers,
    full_length_dominates,
    ragged_graph_rows,
    tier_query_bound,
)


@pytest.fixture(scope="module", autouse=True)
def kernel_imports():
    with atom_without_aiter():
        yield


FULL_Q = 8
BUCKETS = list(range(1, FULL_Q + 1))


def _tiers(bs, buckets=BUCKETS, step=0):
    return decode_row_tiers(bs, buckets, FULL_Q, step)


# ----------------------------------------------------------------------------
# the rows decodes are recorded over
# ----------------------------------------------------------------------------


def test_the_rows_are_each_query_length_s():
    assert _tiers(4) == [4 * q for q in BUCKETS]
    assert _tiers(4, [1, 4, 8]) == [4, 16, 32]


def test_a_finer_step_adds_rows_under_the_full_length_s():
    tiers = _tiers(64, step=16)
    assert tiers == sorted({64 * q for q in BUCKETS} | set(range(80, 512, 16)))
    assert tiers[0] == 64 and tiers[-1] == 64 * FULL_Q
    # Only where the step is finer than the requests.
    assert _tiers(16, step=16) == _tiers(16)
    assert _tiers(8, step=32) == _tiers(8)


@pytest.mark.parametrize("bs, rows", [(4, 4), (4, 13), (4, 32), (64, 80), (3, 10)])
def test_a_capture_lays_its_rows_out_evenly(bs, rows):
    lengths = capture_query_lengths(bs, rows)
    assert lengths.sum() == rows and len(lengths) == bs
    assert lengths.max() - lengths.min() <= 1
    assert lengths.max() <= tier_query_bound(rows, bs, FULL_Q)
    assert (np.diff(lengths) <= 0).all()


def test_a_multiple_of_the_requests_is_the_uniform_decode():
    assert capture_query_lengths(4, 12).tolist() == [3, 3, 3, 3]


def test_fewer_rows_than_requests_lay_out_nothing():
    with pytest.raises(ValueError):
        capture_query_lengths(4, 3)


def test_only_the_single_token_rows_bound_a_request_at_one():
    assert tier_query_bound(4, 4, FULL_Q) == 1
    assert tier_query_bound(5, 4, FULL_Q) == FULL_Q
    assert tier_query_bound(32, 4, FULL_Q) == FULL_Q


# ----------------------------------------------------------------------------
# the recording a step replays
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lengths, running_bs, tiers, expected",
    [
        # One request past the others: the rows hold it, not a request bound.
        ([1, 8], 2, _tiers(2), 10),
        ([8, 8, 8, 1], 4, _tiers(4), 28),
        # Padding requests count as rows.
        ([3, 3, 3], 4, _tiers(4), 12),
        ([1, 1, 1], 4, _tiers(4), 4),
        # Every request one token: the single-token recordings.
        ([1, 1, 1, 1], 4, _tiers(4), 4),
        # Any longer request keeps the step off them.
        ([2, 1, 1, 1], 4, _tiers(4), 8),
        ([2, 1], 2, _tiers(2, [1, 4, 8]), 8),
        # Finer rows take a step past a query length's.
        ([8, 8, 8] + [1] * 61, 64, _tiers(64), 128),
        ([8, 8, 8] + [1] * 61, 64, _tiers(64, step=16), 96),
        # Only the full length holds it: rectangular.
        ([8, 8], 2, _tiers(2), None),
        ([8] * 4 + [1], 8, _tiers(8), 40),
        ([2, 1], 2, _tiers(2, [8]), None),
    ],
)
def test_the_rows_hold_the_step(lengths, running_bs, tiers, expected):
    rows = ragged_graph_rows(np.array(lengths), running_bs, tiers, FULL_Q)
    assert rows == expected
    if rows is not None:
        assert rows in tiers and rows >= sum(lengths) and rows >= running_bs


# ----------------------------------------------------------------------------
# what a step costs
# ----------------------------------------------------------------------------


def _graph_ms(sizes=(1, 2, 4), step=0):
    return {
        (s, rows): 10.0 * s + rows / s for s in sizes for rows in _tiers(s, step=step)
    }


def test_a_step_costs_the_recording_that_holds_it():
    graph = _graph_ms()
    ms = capacity_step_ms(graph, [1, 2, 4], FULL_Q, max_num_seqs=4)
    assert ms.shape == (5, 4 * FULL_Q + 1)
    # Three requests run on the four-request recordings.
    assert ms[3, 3] == graph[(4, 4)]
    assert ms[3, 4] == graph[(4, 8)]  # one request of two tokens: past 4 rows
    assert ms[3, 9] == graph[(4, 12)]
    assert ms[3, 23] == graph[(4, 24)]
    # Every request whole: rectangular, padded to the four requests.
    assert ms[3, 24] == graph[(4, 32)]
    assert ms[4, 32] == graph[(4, 32)]
    # No request forwards nothing; no step has no request.
    assert ms[3, 0] == ms[3, 3]
    assert (ms[0] == ms[1]).all()


def test_the_rest_of_a_step_is_added_and_untimed_rows_take_the_next():
    graph = _graph_ms()
    del graph[(4, 12)]
    ms = capacity_step_ms(
        graph, [1, 2, 4], FULL_Q, max_num_seqs=4, base_ms={1: 1, 2: 2, 4: 4}
    )
    assert ms[3, 9] == 4 + graph[(4, 16)]
    assert ms[1, 5] == 1 + graph[(1, 5)]


def test_a_size_without_its_full_length_is_refused():
    graph = _graph_ms()
    del graph[(4, 4 * FULL_Q)]
    with pytest.raises(ValueError):
        capacity_step_ms(graph, [1, 2, 4], FULL_Q, max_num_seqs=4)


def test_finer_rows_price_a_step_at_its_own():
    graph = _graph_ms(sizes=(1, 2, 4, 8), step=3)
    ms = capacity_step_ms(graph, [1, 2, 4, 8], FULL_Q, max_num_seqs=8)
    assert ms[8, 12] == graph[(8, 14)]
    assert ms[8, 16] == graph[(8, 16)]


def test_a_faster_full_length_caps_every_shorter_step():
    # The full length runs a path of its own (Mono), under the shorter rows.
    graph = _graph_ms()
    graph[(4, 32)] = 44.0
    base = {1: 1, 2: 2, 4: 4}
    ms = capacity_step_ms(graph, [1, 2, 4], FULL_Q, max_num_seqs=4, base_ms=base)
    assert ms[3, 24] == ms[4, 32] == 48.0
    assert ms[3, 17] == 48.0  # 4 + graph[(4, 20)] = 49 runs slower
    assert ms[4, 12] == 4 + graph[(4, 12)] == 47.0
    assert not full_length_dominates(1000.0 / ms[4], 4, FULL_Q)
    # Under every shorter recording: no step of four requests or fewer cuts.
    graph[(4, 32)] = 20.0
    ms = capacity_step_ms(graph, [1, 2, 4], FULL_Q, max_num_seqs=4, base_ms=base)
    for r in (3, 4):
        assert full_length_dominates(1000.0 / ms[r], r, FULL_Q)


def test_the_full_length_dominates_only_where_nothing_is_faster():
    ms = capacity_step_ms(_graph_ms(), [1, 2, 4], FULL_Q, max_num_seqs=4)
    for r in range(1, 5):
        assert not full_length_dominates(1000.0 / ms[r], r, FULL_Q)
    flat = np.full(4 * FULL_Q + 1, 50.0)
    assert full_length_dominates(flat, 4, FULL_Q)


@pytest.mark.parametrize("step", [0, 3])
def test_the_table_agrees_with_the_replay_rule(step):
    rng = np.random.default_rng(3)
    sizes = [1, 2, 4, 8]
    graph = _graph_ms(sizes=sizes, step=step)
    ms = capacity_step_ms(graph, sizes, FULL_Q, max_num_seqs=8)
    for _ in range(500):
        requests = int(rng.integers(1, 9))
        lengths = rng.integers(1, FULL_Q + 1, size=requests)
        size = next(s for s in sizes if s >= requests)
        rows = ragged_graph_rows(lengths, size, _tiers(size, step=step), FULL_Q)
        if rows is None or (lengths == FULL_Q).all():
            rows = size * FULL_Q  # rectangular
        assert ms[requests, int(lengths.sum())] == graph[(size, rows)]


# ----------------------------------------------------------------------------
# the runner
# ----------------------------------------------------------------------------


def _runner(
    *,
    capacity=True,
    tr_hybrid=False,
    capture_sizes=(1, 2, 4, 8),
    dp=1,
    tbo_decode=False,
    row_step=0,
    boundary=False,
    previous=(3, 4, 5),
    previous_prefills=0,
):
    from atom.model_engine.model_runner import ModelRunner

    runner = SimpleNamespace(
        config=SimpleNamespace(
            enable_mixed_prefill_decode=False,
            enable_tbo_decode=tbo_decode,
            parallel_config=SimpleNamespace(data_parallel_size=dp),
            dspark=SimpleNamespace(
                ragged=True,
                ragged_graph_sizes="1,2,3,4,5,6,7,8",
                ragged_row_step=row_step,
                ragged_boundary=boundary,
            ),
        ),
        tokenID_processor=SimpleNamespace(
            prev_batch=SimpleNamespace(
                req_ids=list(previous),
                total_seqs_num_prefill=previous_prefills,
                is_dummy_run=False,
            )
        ),
        drafter=SimpleNamespace(uses_confidence_schedule=True),
        enforce_eager=False,
        _tr_hybrid_active=lambda: tr_hybrid,
        attn_metadata_builder=SimpleNamespace(decode_rows_by_capacity=lambda: capacity),
        capture_sizes=sorted(capture_sizes),
        capture_sizes_np=np.asarray(sorted(capture_sizes), dtype=np.int32),
        dspark_decode_rows=None,
    )
    for name in (
        "_dspark_apply_ragged",
        "_dspark_carried",
        "_dspark_full_is_cheaper",
        "_ragged_rows_by_capacity",
        "_dspark_capture_q_buckets",
        "_decode_graph_rows",
        "_decode_graph_buckets",
    ):
        setattr(runner, name, types.MethodType(getattr(ModelRunner, name), runner))
    runner.decode_graph_rows = {
        bs: runner._decode_graph_rows(bs, FULL_Q) for bs in runner.capture_sizes
    }
    runner.apply = runner._dspark_apply_ragged
    return runner


def _batch():
    return SimpleNamespace(
        req_ids=[3, 4, 5],
        total_seqs_num=3,
        total_seqs_num_prefill=0,
        is_mixed=False,
        num_scheduled_tokens=np.array([FULL_Q] * 3),
        scheduled_tokens=np.arange(3 * FULL_Q),
        total_tokens_num_decode=3 * FULL_Q,
        total_tokens_num_prefill=0,
        total_tokens_num=3 * FULL_Q,
    )


def test_a_full_graph_step_packs_its_requests_into_the_rows():
    batch = _batch()
    runner = _runner()
    # Lengths 1, 8, 3 on the four-request recordings: 12 tokens, 12 rows,
    # each request bound by the full length.
    assert runner.apply(batch, 3, FULL_Q, {3: 0, 4: 7, 5: 2}) == FULL_Q
    assert runner.dspark_decode_rows == 12
    assert batch.num_scheduled_tokens.tolist() == [1, 8, 3]
    assert batch.scheduled_tokens.tolist() == [0, *range(8, 16), 16, 17, 18]
    assert batch.total_tokens_num == 12


def test_finer_rows_pack_a_step_tighter():
    batch = _batch()
    runner = _runner(row_step=3)
    # Lengths 1, 8, 1: 10 tokens, 10 rows where 3 steps them, else 12.
    assert runner.apply(batch, 3, FULL_Q, {3: 0, 4: 7, 5: 0}) == FULL_Q
    assert runner.dspark_decode_rows == 10
    assert _runner().decode_graph_rows[4] == [4 * q for q in BUCKETS]


def test_a_step_the_table_prices_at_its_full_length_verifies_it_all():
    from atom.spec_decode.dspark_verify import VerifyScheduler

    batch = _batch()
    runner = _runner()
    verify = VerifyScheduler.__new__(VerifyScheduler)
    # Three requests at 12 tokens cost what all 24 do; at 4 tokens, less.
    table = np.full((4, 4 * FULL_Q + 1), 50.0)
    table[3, :5] = 60.0
    verify.sps_table = torch.from_numpy(table)
    runner.drafter.verify_scheduler = verify
    assert runner.apply(batch, 3, FULL_Q, {3: 0, 4: 7, 5: 2}) is None
    assert runner.dspark_decode_rows is None
    assert batch.num_scheduled_tokens.tolist() == [FULL_Q] * 3
    assert runner.apply(batch, 3, FULL_Q, {3: 0, 4: 0, 5: 0}) == 1
    assert runner.dspark_decode_rows == 4


def test_only_single_token_rows_bound_a_request_at_one():
    batch = _batch()
    runner = _runner()
    # Every request one token: the single-token recordings of 4 rows.
    assert runner.apply(batch, 3, FULL_Q, {3: 0, 4: 0, 5: 0}) == 1
    assert runner.dspark_decode_rows == 4


@pytest.mark.parametrize(
    "kwargs",
    [{"capacity": False}, {"dp": 2}, {"tbo_decode": True}],
    ids=["a backend that tiles rows by q", "DP", "TBO decode"],
)
def test_only_an_unsplit_step_on_a_rows_backend_is_packed(kwargs):
    batch = _batch()
    runner = _runner(**kwargs)
    assert runner.apply(batch, 3, FULL_Q, {3: 0, 4: 7, 5: 2}) is None
    assert runner.dspark_decode_rows is None
    assert batch.num_scheduled_tokens.tolist() == [FULL_Q] * 3
    # Its recordings are each query length's.
    assert runner.decode_graph_rows[4] == [4 * q for q in BUCKETS]


def test_a_step_only_the_full_length_holds_stays_rectangular():
    batch = _batch()
    # 8 + 8 + 7 = 23 tokens on the three-request recordings need all 24 rows.
    runner = _runner(capture_sizes=(3,))
    assert runner.apply(batch, 3, FULL_Q, {3: 7, 4: 7, 5: 6}) is None
    assert runner.dspark_decode_rows is None
    assert batch.num_scheduled_tokens.tolist() == [FULL_Q] * 3


def test_a_batch_past_every_recording_stays_rectangular():
    batch = _batch()
    assert (
        _runner(capture_sizes=(1, 2)).apply(batch, 3, FULL_Q, {3: 0, 4: 0, 5: 0})
        is None
    )
    assert batch.num_scheduled_tokens.tolist() == [FULL_Q] * 3


@pytest.mark.parametrize(
    "previous",
    [[3, 9, 4, 5], [5, 4, 3], [3, 4, 5, 6]],
    ids=["one left", "another order", "the last left"],
)
def test_a_step_of_the_previous_decode_s_requests_runs_ragged_where_asked(previous):
    lengths = {3: 0, 4: 7, 5: 2}
    batch = _batch()
    runner = _runner(boundary=True, previous=previous)
    assert runner.apply(batch, 3, FULL_Q, lengths) == FULL_Q
    assert runner.dspark_decode_rows == 12
    assert batch.num_scheduled_tokens.tolist() == [1, 8, 3]
    # Not asked: any other requests, or order, than the previous forward's is
    # a rectangular step.
    batch = _batch()
    runner = _runner(previous=previous)
    assert runner.apply(batch, 3, FULL_Q, lengths) is None
    assert runner.dspark_decode_rows is None
    assert batch.num_scheduled_tokens.tolist() == [FULL_Q] * 3


@pytest.mark.parametrize(
    "previous, prefills",
    [([3, 4], 0), ([], 0), ([9, 3, 4, 5], 1), ([3, 4, 5, 6], 4)],
    ids=[
        "a request joins",
        "nothing ran",
        "a prefill ran too",
        "a prefill-only forward",
    ],
)
def test_a_step_the_previous_decode_did_not_hold_stays_rectangular(previous, prefills):
    batch = _batch()
    runner = _runner(boundary=True, previous=previous, previous_prefills=prefills)
    assert runner.apply(batch, 3, FULL_Q, {3: 0, 4: 7, 5: 2}) is None
    assert runner.dspark_decode_rows is None
    assert batch.num_scheduled_tokens.tolist() == [FULL_Q] * 3


def test_token_graphs_keep_the_per_request_bound():
    batch = _batch()
    runner = _runner(tr_hybrid=True)
    assert runner.apply(batch, 3, FULL_Q, {3: 0, 4: 7, 5: 2}) == 8
    assert runner.dspark_decode_rows is None
    assert batch.num_scheduled_tokens.tolist() == [1, 8, 3]


def test_buckets_go_a_query_length_s_graph_set_at_a_time():
    runner = _runner(capacity=False)
    assert list(runner._decode_graph_buckets()) == [
        (bs, bs * q) for q in BUCKETS for bs in runner.capture_sizes
    ]


def test_finer_rows_follow_every_size_s_earlier_rows():
    runner = _runner(row_step=3)
    buckets = list(runner._decode_graph_buckets())
    assert sorted(buckets) == sorted(
        (bs, rows) for bs, tiers in runner.decode_graph_rows.items() for rows in tiers
    )
    assert len(set(buckets)) == len(buckets)
    # The first pass holds every size's single-token rows.
    assert buckets[: len(runner.capture_sizes)] == [
        (bs, bs) for bs in runner.capture_sizes
    ]


# ----------------------------------------------------------------------------
# which backend may take it
# ----------------------------------------------------------------------------


def _kimi_builder(*, sparse=(True, True), dcp=8, replayssm=True, draft_dense=True):
    from atom.model_ops.attention_mla import MLAAttention

    def impl(layer_num, is_sparse):
        layer = MLAAttention.__new__(MLAAttention)
        layer.layer_num = layer_num
        layer.is_sparse_mla = is_sparse
        return SimpleNamespace(impl=layer)

    target = {f"layer{i}": impl(i, s) for i, s in enumerate(sparse)}
    # A drafter's layers are numbered past the target's and run apart.
    target["draft"] = impl(len(sparse), not draft_dense)
    target["norm"] = SimpleNamespace()
    return SimpleNamespace(
        is_sparse=any(sparse),
        dcp_world_size=dcp,
        replayssm=replayssm,
        model_runner=SimpleNamespace(
            config=SimpleNamespace(
                hf_config=SimpleNamespace(num_hidden_layers=len(sparse)),
                compilation_config=SimpleNamespace(static_forward_context=target),
            )
        ),
    )


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, True),
        ({"dcp": 1}, False),  # the indexer's decode tiles rows at q
        ({"replayssm": False}, False),
        ({"sparse": (True, False)}, False),  # a dense layer's plan is uniform
    ],
)
def test_kimi_takes_rows_by_capacity_only_where_audited(kwargs, expected):
    from atom.model_ops.attentions.kimi_mla_gdn_attn import (
        KimiAiterMLAGDNMetadataBuilder,
    )

    builder = _kimi_builder(**kwargs)
    assert KimiAiterMLAGDNMetadataBuilder.decode_rows_by_capacity(builder) is expected


def test_no_other_backend_does():
    from atom.model_ops.attentions.backends import AttentionMetadataBuilder

    assert AttentionMetadataBuilder.decode_rows_by_capacity(SimpleNamespace()) is False


def test_kimi_s_capture_builder_takes_rows():
    import inspect

    from atom.model_ops.attentions.kimi_mla_gdn_attn import (
        KimiAiterMLAGDNMetadataBuilder,
    )

    params = inspect.signature(
        KimiAiterMLAGDNMetadataBuilder.build_for_cudagraph_capture
    ).parameters
    assert {"rows", "max_q_len"} <= params.keys()


@pytest.mark.parametrize("mono", [False, True])
def test_minimax_keeps_the_whole_verify_uniform_only_where_mono_is_configured(mono):
    """Rows by request for every decode under `decode_rows_by_capacity`,
    except the full verify length's where the model's mono decode is
    configured: that recording runs only whole requests, the layout mono
    reads. The answer follows the recording's key, capture and replay alike."""
    from atom.model_ops.attentions.aiter_attention import (
        AiterAttentionMetadataBuilder,
    )

    lays = AiterAttentionMetadataBuilder._lays_rows_by_request
    builder = SimpleNamespace(
        decode_rows_by_capacity=lambda: True,
        _full_verify_uniform=mono,
        model_runner=SimpleNamespace(forward_vars={"max_qlen": FULL_Q}),
    )
    for requests in (1, 2, 4, 64):
        # The whole verify: every request its full span.
        assert lays(builder, requests, requests * FULL_Q) is (not mono)
        # A request a row (the single-token tier), and everything between.
        assert lays(builder, requests, requests) is True
        assert lays(builder, requests, requests * FULL_Q - 1) is True
    # Not laid out by rows at all without the capacity path.
    off = SimpleNamespace(decode_rows_by_capacity=lambda: False)
    assert lays(off, 2, 2 * FULL_Q) is False and lays(off, 2, 9) is False


def test_minimax_reads_mono_s_verdict_off_the_model_once():
    """At construction, like the dense-metadata reader: a model that says
    nothing lays every decode out by rows."""
    import inspect

    from atom.model_ops.attentions.aiter_attention import (
        AiterAttentionMetadataBuilder,
    )

    init = inspect.getsource(AiterAttentionMetadataBuilder.__init__)
    assert '"mono_decode_configured", False' in init
    assert init.count("self._full_verify_uniform = ") == 1


def test_minimax_s_capture_builder_takes_rows():
    import inspect

    from atom.model_ops.attentions.aiter_attention import (
        AiterAttentionMetadataBuilder,
    )

    params = inspect.signature(
        AiterAttentionMetadataBuilder.build_for_cudagraph_capture
    ).parameters
    assert {"rows", "max_q_len"} <= params.keys()
