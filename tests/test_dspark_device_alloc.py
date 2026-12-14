# SPDX-License-Identifier: MIT
"""DSpark device-side allocation (`atom.spec_decode.dspark_device_alloc`).

The allocation against a sort of every draft, and the device rewrite of a
ragged step against what the host builds for the same step at the allocated
lengths: the real host builders, buffer by buffer.
"""

import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module", autouse=True)
def kernel_imports():
    with atom_without_aiter():
        yield


FULL_Q = 8
WIDTH = FULL_Q - 1
KV_BLOCK = 16
ATTN_BLOCK = 64


def _survival(rng, requests):
    c = rng.uniform(0.05, 0.99, size=(requests, WIDTH))
    return torch.tensor(np.cumprod(c, axis=1), dtype=torch.float32)


def _sorted_allocation(survival, budget):
    requests, width = survival.shape
    values = survival.numpy()
    drafts = sorted(
        (-values[r, k], r, k) for r in range(requests) for k in range(width)
    )
    ell = np.zeros(requests, dtype=np.int64)
    for _, r, _ in drafts[:budget]:
        ell[r] += 1
    return ell


def test_allocation_is_the_top_budget_of_a_sort_of_every_draft():
    from atom.spec_decode.dspark_device_alloc import allocate_top_c

    rng = np.random.default_rng(0)
    for requests in (1, 3, 16):
        survival = _survival(rng, requests)
        for budget in (0, 1, 3 * requests, WIDTH * requests, WIDTH * requests + 5):
            ell = allocate_top_c(survival, budget)
            assert ell.dtype == torch.int32
            assert ell.tolist() == _sorted_allocation(survival, budget).tolist()


def test_allocation_breaks_ties_toward_the_lower_request_then_the_earlier_draft():
    from atom.spec_decode.dspark_device_alloc import allocate_top_c

    survival = torch.tensor([[0.5, 0.5, 0.25], [0.5, 0.5, 0.25]])
    assert allocate_top_c(survival, 3).tolist() == [2, 1]
    assert allocate_top_c(survival, 5).tolist() == [3, 2]


def test_a_survival_rising_along_a_row_is_taken_at_its_running_minimum():
    """A scan's rounding can leave a later draft's survival above an earlier
    one's; taken as is, the later draft -- whose survival reads the earlier
    draft's token -- would decide whether the earlier one is verified."""
    from atom.spec_decode.dspark_device_alloc import allocate_top_c

    survival = torch.tensor([[0.5, 0.6], [0.55, 0.1]])
    assert allocate_top_c(survival, 1).tolist() == [0, 1]
    assert allocate_top_c(survival, 3).tolist() == [2, 1]


def test_whether_a_draft_is_verified_never_depends_on_the_drafts_after_it():
    """What keeps the split lossless under the probability-ratio test: a
    draft's survival reads the tokens before it only, and those after it read
    its own token, so their survival must not decide whether it is verified.
    Equal survival included (a confidence of 1)."""
    from atom.spec_decode.dspark_device_alloc import allocate_top_c

    rng = np.random.default_rng(3)
    for _ in range(500):
        requests = int(rng.integers(1, 6))
        survival = _survival(rng, requests)
        budget = int(rng.integers(0, WIDTH * requests + 1))
        ell = allocate_top_c(survival, budget)
        r, k = int(rng.integers(requests)), int(rng.integers(WIDTH))
        factors = np.where(
            rng.random(WIDTH - k) < 0.3, 1.0, rng.uniform(size=WIDTH - k)
        )
        head = float(survival[r, k - 1]) if k else 1.0
        changed = survival.clone()
        changed[r, k:] = torch.tensor(head * np.cumprod(factors), dtype=torch.float32)
        again = allocate_top_c(changed, budget)
        assert min(int(again[r]), k) == min(int(ell[r]), k)


def _host_spec_indices(lens, cap):
    """`Drafter.prepare_spec_decode_indices` itself, over host stand-ins."""
    from atom.model_engine.model_runner import ModelRunner
    from atom.spec_decode.drafter import Drafter

    runner = SimpleNamespace(
        arange_np=np.arange(cap, dtype=np.int32),
        forward_vars={
            "target_logits_indices": SimpleNamespace(np=np.full(cap, -1, np.int64)),
            "cu_num_draft_tokens": SimpleNamespace(np=np.full(cap, -1, np.int32)),
            "bonus_logits_indices": SimpleNamespace(np=np.full(cap, -1, np.int64)),
        },
    )
    runner._get_cumsum_and_arange = types.MethodType(
        ModelRunner._get_cumsum_and_arange, runner
    )
    group = SimpleNamespace(set_counts=lambda counts: None)
    drafter = SimpleNamespace(mtp_k=WIDTH, runner=runner)
    _, drafted = Drafter.prepare_spec_decode_indices(
        drafter, lens, np.cumsum(lens, dtype=np.int32), group
    )
    var = runner.forward_vars
    bs = len(lens)
    return (
        var["cu_num_draft_tokens"].np[:bs].copy(),
        var["target_logits_indices"].np[:drafted].copy(),
        var["bonus_logits_indices"].np[:bs].copy(),
    )


def _host_step(lens, full_ctx, block_tables, running_bs, rows):
    """What the host stages for a decode step whose requests forward ``lens``
    (`prepare_query_metadata`, `stage_decode`, `prepare_spec_decode_indices`)."""
    from atom.model_ops.attentions.token_layout.batch_ids import (
        build_cu_seqlens,
        build_query_layout,
    )
    from atom.model_ops.attentions.token_layout.decode import (
        decode_positions,
        span_head_context_lens,
    )
    from atom.model_ops.attentions.token_layout.slots import slot_mapping

    bs, total = len(lens), int(lens.sum())
    cu = np.zeros(running_bs + 1, np.int32)
    batch_ids = np.zeros(rows, np.int32)
    build_query_layout(lens, running_bs, rows, cu_seqlens_q=cu, batch_ids=batch_ids)
    ctx = span_head_context_lens(full_ctx, lens, FULL_Q)
    positions = np.zeros(rows, np.int64)
    slots = np.full(rows, -1, np.int64)
    positions[:total] = decode_positions(ctx, lens, cu)
    slots[:total] = slot_mapping(positions[:total], lens, block_tables, KV_BLOCK)
    context_lens = np.zeros(running_bs, np.int32)
    context_lens[:bs] = ctx
    kv_indptr = np.zeros(running_bs + 1, np.int32)
    build_cu_seqlens(-(-ctx // ATTN_BLOCK), running_bs, out=kv_indptr)
    drafted, target, bonus = _host_spec_indices(lens, rows)
    return {
        "cu_seqlens_q": cu,
        "batch_ids": batch_ids,
        "positions": positions,
        "slot_mapping": slots,
        "context_lens": context_lens,
        "kv_indptr": kv_indptr,
        "cu_num_draft_tokens": drafted,
        "target_logits_indices": target,
        "bonus_logits_indices": bonus,
    }


def _full_span(full_ctx, block_tables):
    """The step at ``FULL_Q`` rows a request: the slots the host stages for
    device-side allocation."""
    from atom.model_ops.attentions.token_layout.decode import decode_positions
    from atom.model_ops.attentions.token_layout.slots import slot_mapping

    lens = np.full(len(full_ctx), FULL_Q, np.int32)
    cu = np.r_[np.int32(0), np.cumsum(lens, dtype=np.int32)]
    return slot_mapping(
        decode_positions(full_ctx, lens, cu), lens, block_tables, KV_BLOCK
    )


def _rewrite(step, ell, full_ctx, full_slots, running_bs, rows, budget, device):
    """The device rewrite, over buffers holding the host's ``step``."""
    from atom.spec_decode.dspark_device_alloc import (
        decode_rows,
        query_layout,
        spec_indices,
    )

    buf = {k: torch.from_numpy(v.copy()).to(device) for k, v in step.items()}
    buf["target_logits_indices"] = torch.full(
        (rows,), -7, dtype=torch.int64, device=device
    )
    ell = ell.to(device)
    lens = ell + 1
    query_layout(
        lens,
        running_bs,
        rows,
        cu_seqlens_q=buf["cu_seqlens_q"],
        batch_ids=buf["batch_ids"],
    )
    spec_indices(
        ell,
        buf["cu_seqlens_q"],
        budget,
        cu_num_draft_tokens=buf["cu_num_draft_tokens"],
        target_logits_indices=buf["target_logits_indices"],
        bonus_logits_indices=buf["bonus_logits_indices"],
    )
    decode_rows(
        lens,
        buf["cu_seqlens_q"],
        running_bs,
        rows,
        FULL_Q,
        full_context_lens=torch.from_numpy(full_ctx).to(device),
        full_slots=torch.from_numpy(full_slots).to(device),
        positions=buf["positions"],
        slot_mapping=buf["slot_mapping"],
        context_lens=buf["context_lens"],
        kv_indptr=buf["kv_indptr"],
        indptr_block_size=ATTN_BLOCK,
    )
    buf["target_logits_indices"] = buf["target_logits_indices"][:budget]
    return {k: v.cpu().numpy() for k, v in buf.items()}


def _steps(seed):
    """Ragged steps: their lengths from older drafts, the allocation of the
    same budget by the verified drafts' survival, and the step's buffers."""
    rng = np.random.default_rng(seed)
    for bs, running_bs in ((1, 1), (3, 4), (5, 8), (16, 16)):
        stale = rng.integers(1, FULL_Q + 1, size=bs).astype(np.int32)
        total = int(stale.sum())
        q_cap = next(q for q in range(2, FULL_Q + 1) if running_bs * q >= total)
        rows = running_bs * q_cap
        budget = total - bs
        full_ctx = rng.integers(FULL_Q, 300, size=bs).astype(np.int32)
        blocks = -(-300 // KV_BLOCK)
        block_tables = rng.permutation(running_bs * blocks).astype(np.int32)
        block_tables = np.ascontiguousarray(block_tables.reshape(running_bs, blocks))
        yield SimpleNamespace(
            survival=_survival(rng, bs),
            stale=stale,
            budget=budget,
            running_bs=running_bs,
            rows=rows,
            full_ctx=full_ctx,
            block_tables=block_tables,
        )


def _check_rewrite(device):
    from atom.spec_decode.dspark_device_alloc import allocate_top_c

    moved = 0
    for seed in range(4):
        for s in _steps(seed):
            ell = allocate_top_c(s.survival.to(device), s.budget).cpu()
            fresh = ell.numpy().astype(np.int32) + 1
            assert int(fresh.sum()) == int(s.stale.sum())
            moved += not np.array_equal(fresh, s.stale)
            stale_step = _host_step(
                s.stale, s.full_ctx, s.block_tables, s.running_bs, s.rows
            )
            want = _host_step(fresh, s.full_ctx, s.block_tables, s.running_bs, s.rows)
            got = _rewrite(
                stale_step,
                ell,
                s.full_ctx,
                _full_span(s.full_ctx, s.block_tables),
                s.running_bs,
                s.rows,
                s.budget,
                device,
            )
            for name, value in want.items():
                np.testing.assert_array_equal(got[name], value, err_msg=name)
    assert moved >= 8


def test_rewrite_equals_the_host_build_at_the_allocated_lengths():
    _check_rewrite("cpu")


def test_rewrite_on_the_device_equals_the_host_build_and_never_waits_for_it():
    if not (torch.cuda.is_available() is True):
        pytest.skip("needs a real CUDA/HIP device")
    _check_rewrite("cuda")
    from atom.spec_decode.dspark_device_alloc import (
        allocate_top_c,
        decode_rows,
        query_layout,
        spec_indices,
    )

    bs, running_bs, rows, budget = 5, 8, 24, 14
    dev = "cuda"
    survival = _survival(np.random.default_rng(1), bs).to(dev)
    cu = torch.zeros(running_bs + 1, dtype=torch.int32, device=dev)
    i32 = {"dtype": torch.int32, "device": dev}
    i64 = {"dtype": torch.int64, "device": dev}
    full_ctx = torch.full((bs,), 100, **i32)
    full_slots = torch.arange(bs * FULL_Q, **i64)
    out = {
        "batch_ids": torch.zeros(rows, **i32),
        "cu_num_draft_tokens": torch.zeros(bs, **i32),
        "target_logits_indices": torch.zeros(rows, **i64),
        "bonus_logits_indices": torch.zeros(bs, **i64),
        "positions": torch.zeros(rows, **i64),
        "slot_mapping": torch.zeros(rows, **i64),
        "context_lens": torch.zeros(running_bs, **i32),
        "kv_indptr": torch.zeros(running_bs + 1, **i32),
    }
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        ell = allocate_top_c(survival, budget)
        lens = ell + 1
        query_layout(
            lens, running_bs, rows, cu_seqlens_q=cu, batch_ids=out["batch_ids"]
        )
        spec_indices(
            ell,
            cu,
            budget,
            cu_num_draft_tokens=out["cu_num_draft_tokens"],
            target_logits_indices=out["target_logits_indices"],
            bonus_logits_indices=out["bonus_logits_indices"],
        )
        decode_rows(
            lens,
            cu,
            running_bs,
            rows,
            FULL_Q,
            full_context_lens=full_ctx,
            full_slots=full_slots,
            positions=out["positions"],
            slot_mapping=out["slot_mapping"],
            context_lens=out["context_lens"],
            kv_indptr=out["kv_indptr"],
            indptr_block_size=ATTN_BLOCK,
        )
    finally:
        torch.cuda.set_sync_debug_mode("default")


# ----------------------------------------------------------------------------
# Kimi: an MLA decode under decode context parallelism, a key a page
# ----------------------------------------------------------------------------

KIMI_PAGE = 4
INDEX_TOPK = 64
# What `verify_ctx_lens` takes off `batch.context_lens` (deferred output).
DEFERRED = 2


def _kimi_ring_planner():
    """The released draft's window ring (`dspark_window_ring`), which keeps
    the draft's context KV in the request's state slot, not in a pool."""
    from atom.spec_decode.draft_window import DraftWindow
    from atom.spec_decode.dspark_window_ring import DSparkWindowRing, WindowRingPlanner

    window = DraftWindow(window=16, read_page=4, lookahead=2 * WIDTH, block_size=4)
    return WindowRingPlanner(
        DSparkWindowRing(
            layers=1,
            kv_heads=1,
            head_dim=1,
            draft_window=window,
            kv_dtype=torch.float32,
        )
    )


def _kimi_batch(full_ctx):
    """A decode batch of ``len(full_ctx)`` requests, each in a state slot."""
    bs = len(full_ctx)
    return SimpleNamespace(
        total_seqs_num_decode=bs,
        num_spec_step=WIDTH,
        context_lens=(full_ctx + DEFERRED).tolist(),
        state_rows=list(range(bs)),
        state_slots_committed=list(range(3 * bs, 0, -3)),
    )


def _kimi_builder(width, rank, interleave, forward_vars=None, ring=False):
    """The fields of `KimiAiterMLAGDNMetadataBuilder` its decode staging reads.
    The draft's own pool spans a block id's keys on every rank in an entry;
    with ``ring`` the draft keeps a window ring instead."""
    return SimpleNamespace(
        dcp_world_size=width,
        dcp_rank=rank,
        cp_kv_cache_interleave_size=interleave,
        index_kpool=1,
        index_topk=INDEX_TOPK,
        token_axis_scratch=None,
        ring_planner=_kimi_ring_planner() if ring else None,
        model_runner=SimpleNamespace(
            block_size=KIMI_PAGE,
            draft_kv_builder=(
                SimpleNamespace()
                if ring
                else SimpleNamespace(
                    kv_pool=SimpleNamespace(entry_tokens=KIMI_PAGE * width)
                )
            ),
            tokenID_processor=SimpleNamespace(
                verify_ctx_lens=lambda context_lens: context_lens - DEFERRED
            ),
            forward_vars=forward_vars or {},
        ),
    )


def _host_kimi_step(mla, lens, full_ctx, block_tables, running_bs, rows):
    """What the host stages for a Kimi decode step whose requests forward
    ``lens`` (`AiterMLAMetadataBuilder.stage_decode` under DCP, Kimi's
    `_stage_draft_ctx_slots`), beside the query layout and spec indices."""
    from atom.distributed.dcp_layout import get_dcp_local_seq_lens
    from atom.model_ops.attentions.aiter_mla import AiterMLAMetadataBuilder
    from atom.model_ops.attentions.token_layout.batch_ids import (
        build_cu_seqlens,
        build_query_layout,
    )
    from atom.model_ops.attentions.token_layout.decode import (
        decode_positions,
        span_head_context_lens,
    )
    from atom.model_ops.attentions.token_layout.slots import slot_mapping
    from atom.model_ops.dcp_ops import get_dcp_local_window_lens

    width, rank = mla.dcp_world_size, mla.dcp_rank
    interleave = mla.cp_kv_cache_interleave_size
    bs, total = len(lens), int(lens.sum())
    cu = np.zeros(running_bs + 1, np.int32)
    batch_ids = np.zeros(rows, np.int32)
    build_query_layout(lens, running_bs, rows, cu_seqlens_q=cu, batch_ids=batch_ids)
    ctx = span_head_context_lens(full_ctx, lens, FULL_Q)
    positions = np.zeros(rows, np.int64)
    positions[:total] = decode_positions(ctx, lens, cu)
    slots = np.full(rows, -1, np.int64)
    slots[:total] = [
        AiterMLAMetadataBuilder._dcp_round_robin_slot(mla, block_tables[r], pos)
        for r, pos in zip(np.repeat(np.arange(bs), lens), positions[:total])
    ]
    context_lens = np.zeros(running_bs, np.int32)
    context_lens[:bs] = ctx
    kv_indptr = np.zeros(running_bs + 1, np.int32)
    build_cu_seqlens(
        get_dcp_local_seq_lens(ctx, width, rank, interleave), running_bs, out=kv_indptr
    )
    g_kv_indptr = np.zeros(running_bs + 1, np.int32)
    build_cu_seqlens(ctx, running_bs, out=g_kv_indptr)
    local = np.zeros(rows, np.int32)
    local[:total] = get_dcp_local_window_lens(
        positions[:total], width, rank, interleave
    )
    sparse = np.zeros(rows + 1, np.int32)
    sparse[1 : total + 1] = np.cumsum(
        AiterMLAMetadataBuilder._sparse_selected_counts(mla, positions[:total] + 1)
    )
    sparse[total + 1 :] = sparse[total]
    draft = np.full(rows, -1, np.int64)
    if mla.ring_planner is None:
        entry = mla.model_runner.draft_kv_builder.kv_pool.entry_tokens
        draft[:total] = slot_mapping(positions[:total], lens, block_tables, entry)
    else:
        mla.ring_planner.stage(
            _kimi_batch(full_ctx),
            positions,
            lens,
            draft,
            np.empty(running_bs, np.int32),
            rows,
            running_bs,
        )
    drafted, target, bonus = _host_spec_indices(lens, rows)
    return {
        "cu_seqlens_q": cu,
        "batch_ids": batch_ids,
        "positions": positions,
        "slot_mapping": slots,
        "context_lens": context_lens,
        "kv_indptr": kv_indptr,
        "g_kv_indptr": g_kv_indptr,
        "dcp_local_context_lens": local,
        "sparse_kv_indptr": sparse,
        "draft_ctx_slots": draft,
        "cu_num_draft_tokens": drafted,
        "target_logits_indices": target,
        "bonus_logits_indices": bonus,
    }


def _kimi_full_spans(mla, full_ctx, block_tables):
    """`KimiAiterMLAGDNMetadataBuilder._stage_full_spans` itself, into host
    buffers: ``(context_lens, slots, draft_slots, max_seqlen_k, counts)``."""
    from atom.model_ops.attentions.kimi_mla_gdn_attn import (
        KimiAiterMLAGDNMetadataBuilder,
    )

    bs = len(full_ctx)
    var = mla.model_runner.forward_vars
    var.clear()
    var["block_tables"] = SimpleNamespace(np=block_tables)
    var["dspark_full_context_lens"] = SimpleNamespace(np=np.full(bs + 3, -7, np.int32))
    for name in ("dspark_full_slots", "dspark_full_draft_slots"):
        var[name] = SimpleNamespace(np=np.full((bs + 3) * FULL_Q, -7, np.int64))
    counts = {}
    longest = KimiAiterMLAGDNMetadataBuilder._stage_full_spans(
        mla, _kimi_batch(full_ctx), SimpleNamespace(set_counts=counts.update)
    )
    return (
        var["dspark_full_context_lens"].np[:bs].copy(),
        var["dspark_full_slots"].np[: bs * FULL_Q].copy(),
        var["dspark_full_draft_slots"].np[: bs * FULL_Q].copy(),
        longest,
        counts,
    )


def _kimi_rewrite(mla, step, ell, spans, running_bs, rows, budget, device):
    """The device rewrite of a Kimi step, over buffers holding the host's
    ``step``."""
    from atom.spec_decode.dspark_device_alloc import (
        mla_dcp_decode_rows,
        query_layout,
        spec_indices,
    )

    full_ctx, full_slots, full_draft_slots = (
        torch.from_numpy(v).to(device) for v in spans
    )
    buf = {k: torch.from_numpy(v.copy()).to(device) for k, v in step.items()}
    buf["target_logits_indices"] = torch.full(
        (rows,), -7, dtype=torch.int64, device=device
    )
    ell = ell.to(device)
    lens = ell + 1
    query_layout(
        lens,
        running_bs,
        rows,
        cu_seqlens_q=buf["cu_seqlens_q"],
        batch_ids=buf["batch_ids"],
    )
    spec_indices(
        ell,
        buf["cu_seqlens_q"],
        budget,
        cu_num_draft_tokens=buf["cu_num_draft_tokens"],
        target_logits_indices=buf["target_logits_indices"],
        bonus_logits_indices=buf["bonus_logits_indices"],
    )
    mla_dcp_decode_rows(
        lens,
        buf["cu_seqlens_q"],
        running_bs,
        rows,
        FULL_Q,
        full_context_lens=full_ctx,
        full_slots=full_slots,
        positions=buf["positions"],
        slot_mapping=buf["slot_mapping"],
        context_lens=buf["context_lens"],
        kv_indptr=buf["kv_indptr"],
        g_kv_indptr=buf["g_kv_indptr"],
        dcp_local_context_lens=buf["dcp_local_context_lens"],
        sparse_kv_indptr=buf["sparse_kv_indptr"],
        index_topk=INDEX_TOPK,
        full_draft_slots=full_draft_slots,
        draft_ctx_slots=buf["draft_ctx_slots"],
        dcp_size=mla.dcp_world_size,
        dcp_rank=mla.dcp_rank,
        interleave=mla.cp_kv_cache_interleave_size,
    )
    buf["target_logits_indices"] = buf["target_logits_indices"][:budget]
    return {k: v.cpu().numpy() for k, v in buf.items()}


def _check_kimi_rewrite(device, ring=False):
    from atom.spec_decode.dspark_device_alloc import allocate_top_c

    checked = moved = 0
    for width, interleave in ((2, 1), (8, 1), (4, 2)):
        for rank in range(width):
            mla = _kimi_builder(width, rank, interleave, ring=ring)
            for seed in range(3):
                for s in _steps(seed):
                    # Contexts reach past the indexer's top-k, and the table
                    # holds a block for every `KIMI_PAGE * width` keys.
                    full_ctx = s.full_ctx
                    pages = -(-300 // (KIMI_PAGE * width))
                    tables = np.ascontiguousarray(
                        np.random.default_rng(seed)
                        .permutation(s.running_bs * pages)
                        .astype(np.int32)
                        .reshape(s.running_bs, pages)
                    )
                    *spans, longest, counts = _kimi_full_spans(mla, full_ctx, tables)
                    bs = len(full_ctx)
                    np.testing.assert_array_equal(spans[0], full_ctx)
                    assert longest == int(full_ctx.max())
                    assert counts == {
                        "dspark_full_context_lens": bs,
                        "dspark_full_slots": bs * FULL_Q,
                        "dspark_full_draft_slots": bs * FULL_Q,
                    }
                    ell = allocate_top_c(s.survival.to(device), s.budget).cpu()
                    fresh = ell.numpy().astype(np.int32) + 1
                    moved += not np.array_equal(fresh, s.stale)
                    args = (full_ctx, tables, s.running_bs, s.rows)
                    want = _host_kimi_step(mla, fresh, *args)
                    got = _kimi_rewrite(
                        mla,
                        _host_kimi_step(mla, s.stale, *args),
                        ell,
                        spans,
                        s.running_bs,
                        s.rows,
                        s.budget,
                        device,
                    )
                    for name, value in want.items():
                        np.testing.assert_array_equal(
                            got[name], value, err_msg=f"{name} rank {rank}/{width}"
                        )
                    checked += 1
    assert moved >= checked // 3, (moved, checked)


@pytest.mark.parametrize("ring", [False, True], ids=["draft_pool", "window_ring"])
def test_kimi_rewrite_equals_the_host_build_on_every_dcp_rank(ring):
    _check_kimi_rewrite("cpu", ring)


@pytest.mark.parametrize("ring", [False, True], ids=["draft_pool", "window_ring"])
def test_kimi_rewrite_on_the_device_equals_the_host_build_on_every_dcp_rank(ring):
    if not (torch.cuda.is_available() is True):
        pytest.skip("needs a real CUDA/HIP device")
    _check_kimi_rewrite("cuda", ring)


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"decode_rows_by_capacity": lambda: False},
        {"block_size": 64},
        {"index_kpool": 4},
        {"_decode_reads_row_ends": lambda: True},
        {"kv_shuffled": True},
        {"spans": False},
        {"use_mrope": True},
    ],
    ids=lambda c: next(iter(c), "audited"),
)
def test_kimi_splits_on_the_device_only_where_audited(change):
    from atom.model_ops.attentions.kimi_mla_gdn_attn import (
        KimiAiterMLAGDNMetadataBuilder,
    )

    fields = {
        "decode_rows_by_capacity": lambda: True,
        "block_size": 1,
        "index_kpool": 1,
        "_decode_reads_row_ends": lambda: False,
        "kv_shuffled": False,
    }
    fields.update((k, v) for k, v in change.items() if k in fields)
    runner = SimpleNamespace(
        forward_vars={} if change.get("spans") is False else {"dspark_full_slots": 0},
        use_mrope=change.get("use_mrope", False),
    )
    builder = SimpleNamespace(model_runner=runner, **fields)
    assert KimiAiterMLAGDNMetadataBuilder.supports_device_alloc(builder) is (not change)


def _runner(survival):
    from atom.model_engine.model_runner import ModelRunner

    scheduler = SimpleNamespace(
        survival=lambda rows: survival if rows == survival.shape[0] else None,
        survival_req_ids=list(range(10, 10 + survival.shape[0])),
    )
    runner = SimpleNamespace(drafter=SimpleNamespace(verify_scheduler=scheduler))
    runner.device_step = types.MethodType(ModelRunner._dspark_device_step, runner)
    runner.shape = types.MethodType(ModelRunner._shape_dspark_device_step, runner)
    return runner


def _batch(**fields):
    base = {
        "total_seqs_num_prefill": 0,
        "any_logprobs": False,
        "structured_requests": {},
        "is_dummy_run": False,
    }
    return SimpleNamespace(**{**base, **fields})


def test_a_step_is_split_on_the_device_only_where_no_host_reader_needs_its_lengths():
    survival = torch.rand(3, WIDTH)
    runner = _runner(survival)
    new_len = np.array([3, 1, 8], dtype=np.int32)

    step = runner.device_step(_batch(), 3, new_len, FULL_Q)
    assert (step.budget, step.full_q, step.lens) == (9, FULL_Q, None)
    assert step.survival is survival
    for batch in (
        _batch(any_logprobs=True),
        _batch(structured_requests={0: object()}),
        _batch(total_seqs_num_prefill=1),
        _batch(is_dummy_run=True),
    ):
        assert runner.device_step(batch, 3, new_len, FULL_Q) is None
    # A draft over other requests than the step's.
    assert runner.device_step(_batch(), 2, new_len[:2], FULL_Q) is None
    # Nothing to split: a request a row, the layout of a step without drafts.
    assert runner.device_step(_batch(), 3, np.ones(3, np.int32), FULL_Q) is None


def test_a_carried_step_is_split_by_its_rows_of_the_previous_decode_s_survival():
    """A step whose requests the previous decode held among others, or in
    another order: the survival kept is a row a request of that decode, and
    the layout takes the step's rows of it by where each request ran there."""
    from atom.model_engine.model_runner import ModelRunner
    from atom.spec_decode.dspark_device_alloc import allocate_top_c

    torch.manual_seed(5)
    survival = torch.rand(5, WIDTH).cumprod(1)
    runner = _runner(survival)
    new_len = np.array([3, 1, 8], dtype=np.int32)
    drafted = [10, 11, 12, 13, 14]
    step = runner.device_step(_batch(), 3, new_len, FULL_Q, drafted=drafted)
    assert step.carried and step.survival is survival and step.budget == 9
    # The survival kept is of a draft over other requests than that decode's.
    for other in ([10, 11, 12, 13], [10, 11, 12, 13, 15]):
        assert runner.device_step(_batch(), 3, new_len, FULL_Q, drafted=other) is None
    # A step of the previous forward's requests reads the survival as it is.
    assert not _runner(survival[:3]).device_step(_batch(), 3, new_len, FULL_Q).carried

    rows = 16
    for src in ([4, 0, 2], [0, 1, 2]):
        carried = src != [0, 1, 2]
        kept = survival if carried else survival[:3]
        runner = _runner(kept)
        step = runner.device_step(
            _batch(), 3, new_len, FULL_Q, drafted=drafted if carried else None
        )
        assert step.carried is carried
        step.running_bs, step.rows = 4, rows
        runner.dspark_device_step = step
        runner.forward_vars = {
            name: SimpleNamespace(gpu=torch.zeros(size, dtype=dtype))
            for name, size, dtype in (
                ("cu_seqlens_q", 5, torch.int32),
                ("batch_id_per_q_token", rows, torch.int32),
                ("cu_num_draft_tokens", 4, torch.int32),
                ("target_logits_indices", rows, torch.int64),
                ("bonus_logits_indices", 4, torch.int64),
            )
        }
        ModelRunner.dspark_device_layout(runner, torch.tensor(src, dtype=torch.int32))
        expected = allocate_top_c(survival[src], 9) + 1
        assert step.lens.tolist() == expected.tolist()
        assert int(step.lens.sum()) == 9 + 3
        cu = runner.forward_vars["cu_seqlens_q"].gpu
        assert cu[:4].tolist() == [0, *expected.cumsum(0).tolist()]


@pytest.mark.parametrize(
    "lossless, refused",
    [
        (None, False),
        (SimpleNamespace(block_verify=False), False),
        (SimpleNamespace(block_verify=True), True),
    ],
    ids=["exact_match", "token_rule", "block_rule"],
)
def test_device_alloc_runs_under_the_token_rule_but_not_the_block_rule(
    monkeypatch, lossless, refused
):
    from atom.model_engine import model_runner

    monkeypatch.setattr(model_runner, "get_pcp_world_size", lambda: 1)
    runner = SimpleNamespace(
        config=SimpleNamespace(
            dspark=SimpleNamespace(device_alloc=True),
            parallel_config=SimpleNamespace(data_parallel_size=1),
            enable_tbo=False,
            enable_tbo_decode=False,
        ),
        attn_metadata_builder=SimpleNamespace(supports_device_alloc=lambda: True),
        enforce_eager=False,
        _tr_hybrid_active=lambda: False,
        drafter=SimpleNamespace(lossless=lossless),
    )
    check = types.MethodType(
        model_runner.ModelRunner._check_dspark_device_alloc, runner
    )
    if refused:
        with pytest.raises(ValueError, match="block verification"):
            check()
    else:
        check()


def test_a_device_split_step_is_dropped_where_its_mode_cuts_it_apart():
    from atom.spec_decode.dspark_device_alloc import DeviceAllocStep

    runner = _runner(torch.rand(3, WIDTH))
    decode = {
        "is_prefill": False,
        "ubatch_slices": None,
        "decode_ubatch_slices": None,
        "running_bs": 4,
        "running_tokens": 24,
    }
    halves = ("first", "second")
    for mode, indices, kept in (
        (decode, (None, 9), True),
        (
            {**decode, "ubatch_slices": halves, "decode_ubatch_slices": halves},
            (None, 9),
            False,
        ),
        ({**decode, "is_prefill": True}, (None, 9), False),
        (decode, None, False),
    ):
        runner.dspark_device_step = DeviceAllocStep(
            budget=9, survival=torch.rand(3, WIDTH), full_q=FULL_Q
        )
        runner.shape(SimpleNamespace(**mode), indices)
        step = runner.dspark_device_step
        assert (step is not None) is kept
        if kept:
            assert (step.running_bs, step.rows) == (4, 24)


def test_step_log_writes_device_split_lengths_in_forward_order(tmp_path):
    if not (torch.cuda.is_available() is True):
        pytest.skip("needs a real CUDA/HIP device")
    import json

    from atom.spec_decode.dspark_step_log import StepLog

    path = tmp_path / "steps.jsonl"
    log = StepLog(str(path))
    common = {
        "verified": True,
        "deferred": True,
        "prefill": (0, 0),
        "req_ids": ["a", "b"],
        "verdict_req_ids": [],
        "bonus": None,
        "rejected": None,
    }
    log.forward = 1
    log.forward_record(
        lens=torch.tensor([6, 2], dtype=torch.int32, device="cuda"),
        host_lens=np.array([4, 4]),
        **common,
    )
    log.forward = 2
    log.forward_record(lens=np.array([4, 3]), host_lens=np.array([4, 3]), **common)
    log.close()
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [
        (line["forward"], line["lens"], line.get("host_lens")) for line in lines
    ] == [(1, [6, 2], [4, 4]), (2, [4, 3], None)]
    assert lines[0]["device_alloc"] and "device_alloc" not in lines[1]
