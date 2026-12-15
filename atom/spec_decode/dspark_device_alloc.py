# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DSpark device-side allocation of a ragged verify step.

The host sizes a ragged step from verify lengths computed two drafts back
(`dspark_verify._ELL_GENERATION`): it cannot read the lengths of the draft the
step verifies without waiting for the GPU. Device-side allocation keeps that
step exactly as the host built it -- its requests, its rows, its graph, and the
total number of drafts it verifies, ``budget`` -- and only moves the drafts
between its requests: the step verifies the ``budget`` drafts of highest
survival among the drafts it holds, by those drafts' own confidences. A
request's drafts are admitted in order, so each verifies a prefix.

Lossless under exact-match verification, where any verify length is. Under the
probability-ratio test too: whether a request's k-th draft is verified depends
on its earlier drafts (its survival does) and on other requests' drafts, never
on the k-th itself, and the budget comes from older drafts.

Everything here is device work on buffers the host has already published, with
no read back: the rewritten buffers are the ones the host would have built for
the same lengths. The helpers take the step's buffers as views and write them
in place.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class DeviceAllocStep:
    """A ragged step the device splits: the drafts it verifies in all
    (``budget``), the survival they are split by, and the step's shape, set
    once the step's mode is (`ModelRunner._dspark_device_step`). ``lens`` is
    each request's query length once the device has split the drafts.
    ``carried``: the survival is a row a request of the decode that proposed
    the drafts, which held this step's requests among others or in another
    order (`ModelRunner._dspark_carried`); the layout takes this step's rows
    of it."""

    budget: int
    survival: torch.Tensor
    full_q: int
    running_bs: int = 0
    rows: int = 0
    lens: torch.Tensor | None = None
    carried: bool = False


def allocate_top_c(survival: torch.Tensor, budget: int) -> torch.Tensor:
    """Each request's verified drafts: its share of the step's ``budget`` drafts
    of highest ``survival`` ([requests, draft width]), taken non-increasing
    along a row -- a scan's rounding may not leave it so. Ties go to the lower
    request, then the earlier draft, so the share is always a prefix, and no
    draft's admission reads a later draft of its request. int32 [requests]."""
    requests, width = survival.shape
    survival = torch.cummin(survival, dim=1).values
    order = torch.sort(survival.reshape(-1), descending=True, stable=True).indices
    admitted = (torch.arange(requests * width, device=survival.device) < budget).to(
        torch.int32
    )
    ell = torch.zeros(requests, dtype=torch.int32, device=survival.device)
    return ell.scatter_add_(0, torch.div(order, width, rounding_mode="floor"), admitted)


def _row_requests(cu: torch.Tensor, scheduled_bs: int, rows: int) -> torch.Tensor:
    """The request each of ``rows`` rows belongs to under ``cu``; ``scheduled_bs``
    for the rows past the scheduled ones."""
    t = torch.arange(rows, device=cu.device, dtype=cu.dtype)
    return torch.searchsorted(cu[1 : scheduled_bs + 1], t, right=True)


def query_layout(
    lens: torch.Tensor,
    running_bs: int,
    rows: int,
    *,
    cu_seqlens_q: torch.Tensor,
    batch_ids: torch.Tensor | None,
) -> None:
    """`build_query_layout` on the device: ``cu_seqlens_q`` out to
    ``running_bs + 1`` (zero-long requests past the scheduled ones) and
    ``batch_ids`` out to ``rows`` (-1 past the scheduled tokens)."""
    scheduled_bs = lens.numel()
    cu = torch.zeros(running_bs + 1, dtype=cu_seqlens_q.dtype, device=lens.device)
    cu[1 : scheduled_bs + 1] = torch.cumsum(lens, 0, dtype=cu.dtype)
    cu[scheduled_bs + 1 :] = cu[scheduled_bs]
    cu_seqlens_q[: running_bs + 1].copy_(cu)
    if batch_ids is not None:
        req = _row_requests(cu, scheduled_bs, rows)
        batch_ids[:rows].copy_(torch.where(req < scheduled_bs, req, -1))


def spec_indices(
    ell: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    budget: int,
    *,
    cu_num_draft_tokens: torch.Tensor,
    target_logits_indices: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
) -> None:
    """`DrafterBase.prepare_spec_decode_indices` on the device, for a pure
    decode whose ``ell`` drafts per request sum to ``budget``."""
    scheduled_bs = ell.numel()
    cu = cu_seqlens_q[: scheduled_bs + 1].to(torch.int64)
    drafted = torch.cumsum(ell, 0, dtype=torch.int32)
    cu_num_draft_tokens[:scheduled_bs].copy_(drafted)
    bonus_logits_indices[:scheduled_bs].copy_(cu[1:] - 1)
    slot = torch.arange(budget, device=ell.device, dtype=torch.int32)
    req = torch.searchsorted(drafted, slot, right=True)
    within = slot - (drafted[req] - ell[req])
    target_logits_indices[:budget].copy_(cu[req] + within)


def decode_rows(
    lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    running_bs: int,
    rows: int,
    full_q: int,
    *,
    full_context_lens: torch.Tensor,
    full_slots: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    context_lens: torch.Tensor,
    kv_indptr: torch.Tensor | None,
    indptr_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A decode builder's per-row and per-request buffers for query ``lens``
    laid out at ``cu_seqlens_q``, from the same step built at ``full_q`` rows a
    request: ``full_context_lens`` (each request's context with its whole span)
    and ``full_slots`` (its ``full_q`` rows' KV slots, request-major).

    A request forwards the head of its span: row ``j`` sits at position
    ``full_context_lens - full_q + j`` and the context ends after its last row
    (`span_head_context_lens`). Rows past the scheduled tokens get position 0
    and no slot (`_pad_tokens`); requests past the scheduled ones keep context
    0. ``kv_indptr`` counts the contexts' blocks of ``indptr_block_size``
    cumulatively. Returns which rows are scheduled ones and each row's index in
    the full spans."""
    scheduled_bs = lens.numel()
    live, req, within, src = _span_rows(cu_seqlens_q, scheduled_bs, rows, full_q)
    start = full_context_lens[:scheduled_bs].to(torch.int64) - full_q
    positions[:rows].copy_(torch.where(live, start[req] + within, 0))
    slot_mapping[:rows].copy_(torch.where(live, full_slots[src], -1))
    ctx = full_context_lens[:scheduled_bs] - (full_q - lens)
    context_lens[:scheduled_bs].copy_(ctx)
    if kv_indptr is not None:
        blocks = torch.div(
            ctx + indptr_block_size - 1, indptr_block_size, rounding_mode="floor"
        )
        _indptr(kv_indptr, blocks, running_bs)
    return live, src


def mla_dcp_decode_rows(
    lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    running_bs: int,
    rows: int,
    full_q: int,
    *,
    full_context_lens: torch.Tensor,
    full_slots: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    context_lens: torch.Tensor,
    kv_indptr: torch.Tensor,
    g_kv_indptr: torch.Tensor,
    dcp_local_context_lens: torch.Tensor | None,
    sparse_kv_indptr: torch.Tensor | None,
    index_topk: int,
    full_draft_slots: torch.Tensor | None,
    draft_ctx_slots: torch.Tensor | None,
    dcp_size: int,
    dcp_rank: int,
    interleave: int,
) -> None:
    """`decode_rows` for an MLA decode under decode context parallelism, a key
    a page (`AiterMLAMetadataBuilder.stage_decode`): ``full_slots`` are this
    rank's, -1 where another rank owns the token. ``kv_indptr`` counts this
    rank's share of each context, ``g_kv_indptr`` the whole contexts. For each
    scheduled row (nothing past them) ``dcp_local_context_lens`` is this rank's
    share of the row's causal window and ``sparse_kv_indptr`` counts the keys
    a token-granular indexer selects for it, at most ``index_topk``.
    ``draft_ctx_slots`` is a draft's own slot of each row, gathered from
    ``full_draft_slots`` as the target's are."""
    live, src = decode_rows(
        lens,
        cu_seqlens_q,
        running_bs,
        rows,
        full_q,
        full_context_lens=full_context_lens,
        full_slots=full_slots,
        positions=positions,
        slot_mapping=slot_mapping,
        context_lens=context_lens,
        kv_indptr=None,
        indptr_block_size=1,
    )
    scheduled_bs = lens.numel()
    ctx = context_lens[:scheduled_bs].to(torch.int64)
    _indptr(kv_indptr, dcp_local_lens(ctx, dcp_size, dcp_rank, interleave), running_bs)
    _indptr(g_kv_indptr, ctx, running_bs)
    window = positions[:rows].to(torch.int64) + 1
    if dcp_local_context_lens is not None:
        local = dcp_local_lens(window, dcp_size, dcp_rank, interleave)
        dcp_local_context_lens[:rows].copy_(torch.where(live, local, 0))
    if sparse_kv_indptr is not None:
        selected = torch.where(live, window.clamp(max=index_topk), 0)
        sparse_kv_indptr[1 : rows + 1].copy_(torch.cumsum(selected, 0))
    if draft_ctx_slots is not None:
        draft_ctx_slots[:rows].copy_(torch.where(live, full_draft_slots[src], -1))


def dcp_local_lens(
    lens: torch.Tensor, dcp_size: int, dcp_rank: int, interleave: int
) -> torch.Tensor:
    """`get_dcp_local_seq_lens` on the device: how many of each length's first
    keys ``dcp_rank`` stores, ``interleave`` consecutive keys a rank in turn."""
    stride = interleave * dcp_size
    rounds = torch.div(lens, stride, rounding_mode="floor")
    tail = (lens - rounds * stride - dcp_rank * interleave).clamp(0, interleave)
    return rounds * interleave + tail


def _span_rows(cu_seqlens_q: torch.Tensor, scheduled_bs: int, rows: int, full_q: int):
    """Each of ``rows`` rows under ``cu_seqlens_q``: whether it is a scheduled
    one, its request (clamped onto the last), its index in that request's
    span, and that row's index in a request-major ``full_q``-a-request
    layout."""
    cu = cu_seqlens_q[: scheduled_bs + 1].to(torch.int64)
    req = _row_requests(cu, scheduled_bs, rows)
    live = req < scheduled_bs
    req = req.clamp(max=scheduled_bs - 1)
    within = torch.arange(rows, device=cu.device) - cu[req]
    return live, req, within, req * full_q + within.clamp(max=full_q - 1)


def _indptr(out: torch.Tensor, counts: torch.Tensor, running_bs: int) -> None:
    """``out[: running_bs + 1]``: 0, then ``counts`` summed, flat past them."""
    scheduled_bs = counts.numel()
    indptr = torch.zeros(running_bs + 1, dtype=out.dtype, device=counts.device)
    indptr[1 : scheduled_bs + 1] = torch.cumsum(counts, 0, dtype=indptr.dtype)
    indptr[scheduled_bs + 1 :] = indptr[scheduled_bs]
    out[: running_bs + 1].copy_(indptr)
