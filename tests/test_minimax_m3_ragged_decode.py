# SPDX-License-Identifier: MIT
"""MiniMax-M3 sparse decode with its rows laid out by request.

A DSpark verify packed into a FULL graph's ``running_bs * q`` rows gives each
request its own number of query tokens and leaves the rows past the last one to
no request (`AiterAttentionMetadataBuilder.decode_rows_by_capacity`). The index
top-k then runs its ragged form off ``cu_seqlens_q``; what has to hold is that a
request's rows select what they select alone, that the rows past the last
request keep what the builder put there, and that a recording replays a later
step's layout.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton", reason="index_topk defines @triton.jit kernels")

from atom.model_ops.minimax_m3.index_topk import (
    PAGES_PER_SPARSE_BLOCK,
    SPARSE_BLOCK_SIZE,
    minimax_m3_index_topk,
    minimax_m3_index_topk_decode,
)

gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the indexer kernels need a GPU"
)
HEAD_DIM, TOPK, INIT, LOCAL = 128, 16, 0, 1
# The served model's bound: a graph records the scorer at the model length.
MAX_SEQ_LEN = 131072
SENTINEL = 0x5A5A5A5A


def _cache(batch, nblk, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    idx = torch.randn(
        batch * nblk, SPARSE_BLOCK_SIZE, HEAD_DIM, generator=g, device="cuda"
    )
    cache = (idx * 0.3).to(dtype)
    table = (
        torch.randperm(batch * nblk, generator=g, device="cuda").int().view(batch, nblk)
    )
    return cache, table


def _idx_q(rows, heads, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(rows, heads, HEAD_DIM, generator=g, device="cuda") * 0.3
    return q.to(torch.bfloat16)


def _emit_out(rows, heads):
    i32 = {"dtype": torch.int32, "device": "cuda"}
    return (
        torch.full((rows * heads, TOPK * PAGES_PER_SPARSE_BLOCK), SENTINEL, **i32),
        torch.full((rows * heads,), SENTINEL, **i32),
    )


def _ragged(idx_q, cache, table, lens, seq_lens, full_q, emit_out):
    i32 = {"dtype": torch.int32, "device": "cuda"}
    cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], **i32)
    seq = torch.tensor(seq_lens, **i32)
    return minimax_m3_index_topk(
        idx_q, cache, table, cu, seq, seq - (cu[1:] - cu[:-1]), full_q, MAX_SEQ_LEN,
        TOPK, INIT, LOCAL, idx_q.shape[1], HEAD_DIM**-0.5,
        emit_sparse_block_table=True, emit_out=emit_out, decode_rows=True,
    )  # fmt: skip


def _uniform(idx_q, cache, table, seq_lens, q):
    seq = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    return minimax_m3_index_topk_decode(
        idx_q, cache, table, seq, MAX_SEQ_LEN, TOPK, INIT, LOCAL, idx_q.shape[1],
        HEAD_DIM**-0.5, emit_sparse_block_table=True, max_query_len=q,
    )  # fmt: skip


def _same_rows(got, want, heads):
    """Per (token, head) row: the same selected blocks in the same order, the
    same emitted pages and the same context -- decode rows by request run the
    uniform decode's scorer and selector."""
    g_idx, g_bt, g_ctx = got
    w_idx, w_bt, w_ctx = want
    assert torch.equal(g_idx, w_idx)
    assert torch.equal(g_bt, w_bt)
    assert torch.equal(g_ctx, w_ctx)


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("q", [1, 4, 8])
def test_a_uniform_layout_selects_what_the_uniform_decode_selects(dtype, q):
    seq_lens = [131, 2000, 2049, 4500, 17, 3333]
    batch, heads = len(seq_lens), 1
    nblk = -(-max(seq_lens) // SPARSE_BLOCK_SIZE)
    cache, table = _cache(batch, nblk, dtype, seed=q)
    idx_q = _idx_q(batch * q, heads, seed=q + 1)
    emit_out = _emit_out(batch * q, heads)
    got = _ragged(idx_q, cache, table, [q] * batch, seq_lens, 8, emit_out)
    assert got[1] is emit_out[0] and got[2] is emit_out[1]
    _same_rows(got, _uniform(idx_q, cache, table, seq_lens, q), heads)


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize(
    "lens, seq_lens",
    [
        ([3, 1, 8, 0, 0], [2500, 900, 3000, 0, 0]),
        ([3, 0, 8, 1, 0], [2500, 700, 3000, 900, 0]),
    ],
)
def test_each_request_selects_what_it_selects_alone_and_the_tail_is_left(
    dtype, heads, lens, seq_lens
):
    """Five requests in a ``5 * 4``-row recording, 12 rows of requests and 8 of
    none: lengths 3, 1, 8 and two pads, or a request with keys but no rows in
    between. The length-8 request verifies past the graph's q."""
    rows = 20
    batch = len(lens)
    nblk = -(-max(seq_lens) // SPARSE_BLOCK_SIZE)
    cache, table = _cache(batch, nblk, dtype, seed=heads)
    idx_q = _idx_q(rows, heads, seed=7)
    emit_out = _emit_out(rows, heads)
    t_idx, t_bt, t_ctx = _ragged(idx_q, cache, table, lens, seq_lens, 8, emit_out)
    start = 0
    for b, n in enumerate(lens):
        if n == 0:
            continue
        alone = _uniform(
            idx_q[start : start + n].contiguous(),
            cache,
            table[b : b + 1],
            [seq_lens[b]],
            n,
        )
        tok = slice(start * heads, (start + n) * heads)
        _same_rows((t_idx[:, start : start + n], t_bt[tok], t_ctx[tok]), alone, heads)
        start += n
    live = sum(lens) * heads
    assert bool((t_ctx[live:] == SENTINEL).all())
    assert bool((t_bt[live:] == SENTINEL).all())


@gpu
def test_a_recording_replays_a_later_steps_layout():
    """Recorded on a uniform 4 x 4 layout, replayed on 4, 0, 2, 1 with the
    lengths behind them changed: the replay's selection is the eager one."""
    bs, q, heads, full_q = 4, 4, 1, 8
    rows = bs * q
    nblk = -(-5000 // SPARSE_BLOCK_SIZE)
    cache, table = _cache(bs, nblk, torch.float8_e4m3fn, seed=11)
    i32 = {"dtype": torch.int32, "device": "cuda"}
    idx_q = _idx_q(rows, heads, seed=12)
    cu = torch.arange(0, rows + 1, q, **i32)
    seq = torch.tensor([1000, 2000, 3000, 4000], **i32)
    prefix = seq - q
    emit_out = _emit_out(rows, heads)

    def run():
        return minimax_m3_index_topk(
            idx_q, cache, table, cu, seq, prefix, full_q, MAX_SEQ_LEN, TOPK, INIT,
            LOCAL, heads, HEAD_DIM**-0.5, emit_sparse_block_table=True,
            emit_out=emit_out, decode_rows=True,
        )  # fmt: skip

    run()  # compile outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        recorded = run()

    lens = [4, 0, 2, 1]
    cu.copy_(torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], **i32))
    seq.copy_(torch.tensor([4800, 0, 1500, 129], **i32))
    prefix.copy_(seq - (cu[1:] - cu[:-1]))
    idx_q.copy_(_idx_q(rows, heads, seed=13))
    live = sum(lens) * heads
    emit_out[0].fill_(SENTINEL)
    emit_out[1].fill_(SENTINEL)
    graph.replay()
    torch.cuda.synchronize()
    tokens = sum(lens)
    replayed = (
        recorded[0][:, :tokens].clone(),
        recorded[1][:live].clone(),
        recorded[2][:live].clone(),
    )
    eager = run()
    _same_rows(
        replayed, (eager[0][:, :tokens], eager[1][:live], eager[2][:live]), heads
    )
    assert bool((emit_out[1][live:] == SENTINEL).all())


def _builder_stub(heads, max_bs, max_qlen):
    from atom.model_ops.attentions.aiter_attention import (
        AiterAttentionMetadataBuilder,
    )

    i32 = {"dtype": torch.int32, "device": "cuda"}
    stub = SimpleNamespace(
        model_runner=SimpleNamespace(
            forward_vars={
                "max_qlen": max_qlen,
                "sparse_attention_n_valid_column_per_row": torch.full(
                    (heads * max_bs * max_qlen,), SENTINEL, **i32
                ),
            },
            config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    sparse_attention_config={"sparse_topk_blocks": TOPK}
                )
            ),
        ),
        _num_idx_heads=heads,
        max_bs=max_bs,
        device="cuda",
        _ragged_sparse_buffers=None,
    )
    stub._n_valid_column_per_row_buffer = (
        lambda prefix="": stub.model_runner.forward_vars[
            "sparse_attention_n_valid_column_per_row"
        ]
    )
    return AiterAttentionMetadataBuilder, stub


@gpu
@pytest.mark.parametrize("heads", [1, 2])
def test_the_builder_empties_the_rows_past_the_last_request(heads):
    """A step after one that filled every row: the 12 rows of requests are the
    selector's to write, the 8 past them are an empty selection again, and the
    bounds of a request's rows follow its prefix."""
    pytest.importorskip("aiter")
    builder, stub = _builder_stub(heads, max_bs=8, max_qlen=8)
    i32 = {"dtype": torch.int32, "device": "cuda"}
    lens, seq_lens, rows = [3, 1, 8, 0, 0], [2500, 900, 3000, 0, 0], 20
    cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], **i32)
    seq = torch.tensor(seq_lens, **i32)
    kw = {
        "cu_seqlens_q": cu, "seq_lens": seq, "block_table": torch.zeros(5, 32, **i32),
        "slot_mapping": torch.zeros(rows, **i32), "max_seq_len": 3000, "rows": rows,
    }  # fmt: skip
    md = builder._ragged_sparse_decode_metadata(stub, live_rows=rows, **kw)
    prefix_buf, bt_buf, ctx_buf = stub._ragged_sparse_buffers
    bt_buf.fill_(SENTINEL)
    ctx_buf.fill_(SENTINEL)
    md = builder._ragged_sparse_decode_metadata(stub, live_rows=sum(lens), **kw)
    assert stub._ragged_sparse_buffers[0] is prefix_buf  # persistent
    dec = md.decode
    assert dec.max_query_len == 8 and dec.cu_seqlens_q is cu
    assert dec.prefix_lens.tolist() == [2497, 899, 2992, 0, 0]
    bt, ctx = dec.emit_out
    assert bt.shape == (rows * heads, TOPK * PAGES_PER_SPARSE_BLOCK)
    assert ctx.shape == (rows * heads,)
    live = sum(lens) * heads
    assert bool((ctx[:live] == SENTINEL).all()) and bool((ctx[live:] == 0).all())
    assert bool((bt[:live] == SENTINEL).all()) and bool((bt[live:] == 0).all())
    nvalid = md.n_valid_column_per_row.view(heads, rows).cpu()
    want = [
        (p + t + SPARSE_BLOCK_SIZE) // SPARSE_BLOCK_SIZE
        for n, p in zip(lens, [2497, 899, 2992, 0, 0])
        for t in range(n)
    ]
    for h in range(heads):
        assert nvalid[h, : sum(lens)].tolist() == want
        assert nvalid[h, sum(lens) :].tolist() == [0] * (rows - sum(lens))


@gpu
def test_rows_by_capacity_wants_every_target_layer_sparse_and_ragged_on():
    pytest.importorskip("aiter")
    from atom.model_ops.attention_mha import (
        PagedAttentionImpl,
        SparseMHAPagedAttentionImpl,
    )
    from atom.model_ops.attentions.aiter_attention import (
        AiterAttentionMetadataBuilder,
    )

    def impl(cls, layer, kv="fp8", index="fp8", cp=None):
        obj = object.__new__(cls)
        obj.__dict__.update(
            layer_num=layer, kv_cache_dtype=kv, index_cache_dtype=index,
            indexer_cp_group=cp,
        )  # fmt: skip
        return SimpleNamespace(impl=obj)

    def answer(layers, ragged=True, method="dspark", sparse=True, scorers=None):
        config = SimpleNamespace(
            speculative_config=SimpleNamespace(method=method),
            dspark=SimpleNamespace(ragged=ragged),
            parallel_config=SimpleNamespace(data_parallel_size=1),
            enable_tbo=False,
            hf_config=SimpleNamespace(num_hidden_layers=2),
            compilation_config=SimpleNamespace(
                static_forward_context={f"l{i}": m for i, m in enumerate(layers)}
            ),
        )
        stub = SimpleNamespace(
            model_runner=SimpleNamespace(config=config),
            _has_sparse_attention=sparse,
            _index_scorers=scorers or {},
        )
        return AiterAttentionMetadataBuilder._sparse_rows_by_capacity(stub)

    sparse = SparseMHAPagedAttentionImpl
    both = [impl(sparse, 0), impl(sparse, 1)]
    assert answer(both)
    # the drafter's layers past the target's do not count
    assert answer([*both, impl(PagedAttentionImpl, 2)])
    assert not answer(both, ragged=False)
    assert not answer(both, method="mtp")
    assert not answer(both, sparse=False)
    assert not answer(both, scorers={"": object()})
    assert not answer([impl(sparse, 0), impl(PagedAttentionImpl, 1)])
    assert not answer([impl(sparse, 0), impl(sparse, 1, kv="fp4")])
    assert not answer([impl(sparse, 0), impl(sparse, 1, index="nvfp4")])
    assert not answer([impl(sparse, 0), impl(sparse, 1, cp=object())])
