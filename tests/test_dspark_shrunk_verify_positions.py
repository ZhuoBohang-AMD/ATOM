# SPDX-License-Identifier: MIT
"""A DSpark step that verifies fewer than `num_spec_step + 1` tokens forwards
the HEAD of each request's reserved draft span, so its tokens keep their own
positions.

`resize_decode_tokens` keeps the head (the anchor and the first drafts) and
drops the tail; the scheduler still counted the whole reservation into
`context_lens`. A builder that ends the window at the reservation places every
forwarded token `full_q - length` past its position: its RoPE, its KV slot and
its causal limit all move, and the next step's window starts where the
accepted tokens are not. Token ids equal their index here, so the staged tokens
are their true positions.
"""

from types import MethodType, SimpleNamespace

import numpy as np
import pytest
from aiter_stub import atom_without_aiter

MTP_K = 7
FULL_Q = MTP_K + 1
BLOCK = 4
LENGTH = 162


@pytest.fixture(scope="module", autouse=True)
def load_modules():
    global runner_module, mha_module, mla_module
    with atom_without_aiter() as load:
        runner_module = load("atom.model_engine.model_runner")
        mha_module = load("atom.model_ops.attentions.aiter_attention")
        mla_module = load("atom.model_ops.attentions.aiter_mla")
        yield


from atom.model_engine.scheduler import ScheduledBatch
from atom.model_engine.sequence import SequenceType
from atom.spec_decode.dspark_scheduler import resize_decode_tokens


class Staged(Exception):
    pass


def _decode_batch(seq_factory, num_rejected, is_deferred_out):
    seqs = {}
    for rejected in num_rejected:
        seq = seq_factory(list(range(LENGTH)), block_size=BLOCK)
        seq.type = SequenceType.DECODE
        seq.num_rejected = rejected
        if not is_deferred_out:
            seq.num_placeholder_tokens = FULL_Q
        seqs[seq.id] = seq
    bs = len(seqs)
    return ScheduledBatch(
        seqs,
        [FULL_Q] * bs,
        FULL_Q * bs,
        total_tokens_num_decode=FULL_Q * bs,
        total_seqs_num=bs,
        total_seqs_num_decode=bs,
        num_spec_step=MTP_K,
        is_deferred_out=is_deferred_out,
    )


def _stage(builder_cls, batch, is_deferred_out):
    """Run `builder_cls.stage_decode` up to the positions it publishes."""
    bs = batch.total_seqs_num_decode
    lengths = batch.num_scheduled_tokens[batch.total_seqs_num_prefill :]
    tokens = int(lengths.sum())
    cu = np.zeros(bs + 1, dtype=np.int32)
    np.cumsum(lengths, out=cu[1:])
    blocks = LENGTH // BLOCK + 2
    # Row r's block i is r * 1000 + i: a slot names its row and position.
    table = (np.arange(bs)[:, None] * 1000 + np.arange(blocks)).astype(np.int32)
    variables = {
        "cu_seqlens_q": SimpleNamespace(np=cu),
        "block_tables": SimpleNamespace(np=np.ascontiguousarray(table)),
        "slot_mapping": SimpleNamespace(np=np.full(tokens, -7, dtype=np.int64)),
        "positions": SimpleNamespace(np=np.full(tokens, -7, dtype=np.int64)),
    }
    processor = SimpleNamespace(
        num_rejected=np.asarray(batch.num_rejected),
        is_deferred_out=is_deferred_out,
    )
    processor.verify_ctx_lens = runner_module.tokenIDProcessor.verify_ctx_lens.__get__(
        processor
    )

    def stop(*args):
        raise Staged

    builder = SimpleNamespace(
        model_runner=SimpleNamespace(
            forward_vars=variables,
            tokenID_processor=processor,
            block_size=BLOCK,
        ),
        block_size=BLOCK,
        dcp_world_size=1,
        token_axis_scratch=np.empty(tokens, dtype=np.int64),
        prepare_block_tables=lambda *a: None,
        _check_metadata_writable=lambda *a: None,
        decode_rows_by_capacity=lambda: False,
        _refuse_ragged_on_rectangular_layers=lambda *a: None,
        _pad_tokens=stop,
    )
    builder.decode_spans = MethodType(builder_cls.decode_spans, builder)
    with pytest.raises(Staged):
        builder_cls.stage_decode(
            builder, batch, bs, tokens, int(lengths.max()), group=None
        )
    return variables["positions"].np, variables["slot_mapping"].np, table


def _builders():
    return [
        mha_module.AiterAttentionMetadataBuilder,
        mla_module.AiterMLAMetadataBuilder,
    ]


@pytest.mark.parametrize("is_deferred_out", [True, False])
@pytest.mark.parametrize("q", range(1, FULL_Q + 1))
@pytest.mark.parametrize("which", [0, 1])
def test_bucketed_step_keeps_each_token_at_its_position(
    seq_factory, is_deferred_out, q, which
):
    batch = _decode_batch(seq_factory, [0, 3, MTP_K], is_deferred_out)
    resize_decode_tokens(batch, np.full(3, q, dtype=np.int32))
    positions, _, _ = _stage(_builders()[which], batch, is_deferred_out)
    np.testing.assert_array_equal(positions, batch.scheduled_tokens)


@pytest.mark.parametrize("is_deferred_out", [True, False])
@pytest.mark.parametrize("which", [0, 1])
def test_ragged_step_keeps_each_token_at_its_position(
    seq_factory, is_deferred_out, which
):
    batch = _decode_batch(seq_factory, [2, 0, 5, MTP_K], is_deferred_out)
    resize_decode_tokens(batch, np.array([1, FULL_Q, 3, 6], dtype=np.int32))
    positions, slots, table = _stage(_builders()[which], batch, is_deferred_out)
    np.testing.assert_array_equal(positions, batch.scheduled_tokens)
    rows = np.repeat(np.arange(4), batch.num_scheduled_tokens)
    expected = table[rows, positions // BLOCK].astype(np.int64) * BLOCK + (
        positions % BLOCK
    )
    np.testing.assert_array_equal(slots, expected)
