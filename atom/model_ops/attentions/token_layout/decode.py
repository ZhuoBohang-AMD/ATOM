# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The per-token index arrays a decode step has to derive.

The counterpart of `.prefill`: sequence `i` forwards its last `lengths[i]`
context tokens, `[context_lens[i] - lengths[i], context_lens[i])`, and the flat
axis is those ranges concatenated in sequence order (`cu_seqlens_q`).

The slot each of these positions maps to is `.slots`, shared with `.prefill`:
the gather reads a position and a packed table, and neither cares which side
shaped the axis. What stays with the builders is the one-token step, one
position per row computed inline from the ragged rows, around which the MLA one
wraps a DCP variant.
"""

from __future__ import annotations

import numpy as np


def decode_positions(
    context_lens: np.ndarray,
    lengths: np.ndarray,
    cu_seqlens_q: np.ndarray,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Each token's absolute index in its OWN sequence, for sequences of query
    ``lengths`` laid out at ``cu_seqlens_q``."""
    total = int(cu_seqlens_q[len(lengths)])
    out = np.empty(total, dtype=np.int32) if out is None else out[:total]
    np.add(
        np.arange(total, dtype=np.int32),
        np.repeat(context_lens - lengths - cu_seqlens_q[: len(lengths)], lengths),
        out=out,
    )
    return out


def span_head_context_lens(
    context_lens: np.ndarray, lengths: np.ndarray, full_q: int
) -> np.ndarray:
    """``context_lens`` ending at the last token a decode step forwards.

    The scheduler reserves every decode row a ``full_q``-token draft span and
    counts all of it into ``context_lens``. A DSpark step that verifies fewer
    forwards the span's HEAD (the anchor and the first drafts); the dropped
    tail is re-drafted next step. Ending the context at the reservation instead
    would place every forwarded token ``full_q - length`` past its position."""
    return context_lens - (full_q - np.asarray(lengths, dtype=context_lens.dtype))


def mrope_decode_positions(
    req_ids, context_lens, lengths, deltas: dict, out: np.ndarray
) -> None:
    """Write each decode token's MRoPE position into ``out`` (3 planes, the
    tokens in request order): its `decode_positions` index, moved by its
    request's entry in ``deltas`` -- what an image prompt's positions put past
    its text, or what a decode leg's prefill handed it. A request without one
    is text."""
    lengths = np.asarray(lengths)
    cu_seqlens_q = np.zeros(len(lengths) + 1, dtype=np.int32)
    np.cumsum(lengths, out=cu_seqlens_q[1:])
    positions = decode_positions(np.asarray(context_lens), lengths, cu_seqlens_q)
    if deltas:
        request_deltas = np.fromiter(
            (deltas.get(req_id, 0) for req_id, _ in zip(req_ids, lengths)),
            dtype=np.int64,
            count=len(lengths),
        )
        positions = positions + np.repeat(request_deltas, lengths)
    out[:, : len(positions)] = positions


def capture_query_lengths(running_bs: int, rows: int) -> np.ndarray:
    """The query lengths a decode capture of ``running_bs`` requests over
    ``rows`` rows lays out: as even as they come, the longer first, so a
    multiple of ``running_bs`` lays out the uniform decode. A recording that
    reads its requests' rows off the device (`AttentionMetadataBuilder.
    decode_rows_by_capacity`) holds the same graph for any lengths summing to
    ``rows``."""
    base, longer = divmod(int(rows), int(running_bs))
    if base < 1:
        raise ValueError(f"{rows} rows cannot hold {running_bs} requests")
    lengths = np.full(running_bs, base, dtype=np.int32)
    lengths[:longer] += 1
    return lengths


def query_is_uniform(lengths: np.ndarray, max_seqlen_q: int) -> bool:
    """Whether every scheduled sequence runs ``max_seqlen_q`` query tokens: the
    one shape a decode kernel taking a single query length a sequence reads."""
    return bool((lengths == max_seqlen_q).all())


def ragged_decode_refusal(
    owner: str, lengths: np.ndarray, max_seqlen_q: int
) -> ValueError:
    """The error refusing a decode step whose sequences run different query
    ``lengths`` on ``owner``, a kernel that lays each sequence's queries
    ``max_seqlen_q`` rows apart: run, it would read the wrong rows."""
    return ValueError(
        f"{owner} decodes one query length a sequence; this decode step's are "
        f"{lengths.tolist()} against max_seqlen_q={max_seqlen_q}"
    )
