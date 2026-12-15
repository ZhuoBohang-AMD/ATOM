# SPDX-License-Identifier: MIT
"""DSpark device-side allocation under the probability-ratio verify: a step
whose drafts the device split by their survival (`allocate_top_c`) still emits
the target's autoregressive law, through the real sampled draft and verify --
and the same check catches a split that reads the drafts it verifies.

Statistical checks use fixed seeds and tolerances several standard errors
wide, as `test_ratio_verify`'s do.
"""

import pytest
import torch

# The CPU unit job has neither aiter nor triton; both imports stay below these
# guards, or the job fails to collect this file and aborts the whole run.
pytest.importorskip("aiter", reason="the samplers are AITER/Triton ops")
if not torch.cuda.is_available():
    pytest.skip("ROCm GPU required", allow_module_level=True)

from spec_lossless_reference import DEV, draft_args, empty_store, sample, tables, verify

from atom.model_ops.spec_sampling.ratio_verify import ratio_verify_scratch
from atom.spec_decode.dspark_device_alloc import (
    allocate_top_c,
    query_layout,
    spec_indices,
)

# Under these tables a draft is accepted rarely enough that at 60000 requests
# under 2000 reach the third position.
N, VOCAB, RANK, STEPS, ANCHOR, Q_WIDTH = 600000, 50, 16, 3, 3, 7


@pytest.fixture(scope="module")
def chained():
    """``N`` requests drafting ``STEPS`` chained positions from the anchor with
    the sampled draft, and the target near it they are scored by: the drafts
    [N, STEPS], their q store and rows, temperatures, and the target's logits
    given the previous id [VOCAB, VOCAB]."""
    torch.manual_seed(79)
    base, _, w1, w2 = tables(1, VOCAB, RANK, seed=83)
    _, draft_logits = sample(
        base.expand(VOCAB, -1).contiguous(),
        torch.arange(VOCAB, device=DEV),
        w1,
        w2,
        empty_store(VOCAB, 1),
        torch.arange(VOCAB, dtype=torch.int32, device=DEV),
        0,
        *draft_args(VOCAB),
    )
    table = draft_logits + torch.randn(VOCAB, VOCAB, device=DEV) * 0.5
    table[torch.rand(VOCAB, VOCAB, device=DEV) < 0.2] = float("-inf")
    table[:, 0] = 1.0  # every row keeps some mass
    temps, greedy, seed = draft_args(N, step=23)
    store = empty_store(N * STEPS, Q_WIDTH)
    row_base = torch.arange(0, N * STEPS, STEPS, dtype=torch.int32, device=DEV)
    base = base.expand(N, -1).contiguous()
    prev = torch.full((N,), ANCHOR, dtype=torch.int64, device=DEV)
    drafts = []
    for k in range(STEPS):
        out, _ = sample(
            base,
            prev,
            w1,
            w2,
            store,
            row_base,
            k,
            temps,
            greedy,
            seed,
            noise_offset=k * N * VOCAB,
        )
        drafts.append(out)
        prev = out
    drafts = torch.stack(drafts, 1)
    return drafts, store, row_base, temps, table


def _survival(drafts, reads_own_token):
    """A confidence head's survival: each draft's confidence a context term of
    its own plus a term of the id before it -- the head reads ``x_{k-1}`` --
    or, ``reads_own_token``, of the draft's own id. Every request here drafts
    from the same anchor, which would make the first draft's id term one
    constant for all; its context term stands in for a request's own."""
    gen = torch.Generator(device=DEV).manual_seed(97)
    context = torch.randn(N, STEPS, device=DEV, generator=gen)
    gate = torch.randn(VOCAB, device=DEV, generator=gen) * 3
    if reads_own_token:
        term = gate[drafts]
    else:
        term = torch.zeros(N, STEPS, device=DEV)
        term[:, 1:] = gate[drafts[:, :-1]]
    return torch.sigmoid(context + term).cumprod(1)


def _verify_split(chained, survival, budget):
    """Verify each request's share of ``budget`` drafts by ``survival``, laid
    out as the device lays it (`query_layout`, `spec_indices`). Returns the
    emitted tokens [N, STEPS + 1], the accepted drafts and the split."""
    drafts, store, row_base, temps, table = chained
    ell = allocate_top_c(survival, budget)
    lens = ell + 1
    rows = budget + N
    cu = torch.zeros(N + 1, dtype=torch.int32, device=DEV)
    query_layout(lens, N, rows, cu_seqlens_q=cu, batch_ids=None)
    cu_drafts = torch.empty(N, dtype=torch.int32, device=DEV)
    target_rows = torch.empty(budget, dtype=torch.int64, device=DEV)
    bonus_rows = torch.empty(N, dtype=torch.int64, device=DEV)
    spec_indices(
        ell,
        cu,
        budget,
        cu_num_draft_tokens=cu_drafts,
        target_logits_indices=target_rows,
        bonus_logits_indices=bonus_rows,
    )
    # A request's rows: the anchor, then the drafts it verifies.
    prefix = torch.cat(
        [torch.full((N, 1), ANCHOR, dtype=drafts.dtype, device=DEV), drafts], 1
    )
    request = torch.repeat_interleave(torch.arange(N, device=DEV), lens)
    within = torch.arange(rows, device=DEV) - cu[request].long()
    input_ids = prefix[request, within].to(torch.int32).contiguous()
    # Each verified draft is scored given the id before it; the bonus is the
    # target's draw after the last verified draft, as `Sampler` makes it.
    logits = table[input_ids[target_rows].long()].contiguous()
    after = prefix[torch.arange(N, device=DEV), ell.long()]
    bonus = torch.multinomial(torch.softmax(table[after], -1), 1).view(-1)
    out, (accepted, _, _) = verify(
        q=store,
        temperatures=temps,
        q_row_base=row_base,
        ratio_scratch=ratio_verify_scratch(N, STEPS, VOCAB, DEV),
        step=29,
        input_ids=input_ids,
        target_logits_indices=target_rows,
        num_spec_steps=STEPS,
        cu_num_draft_tokens=cu_drafts,
        target_logits=logits,
        bonus_token_ids=bonus.to(torch.int32).contiguous(),
        bonus_logits_indices=bonus_rows,
    )
    return out, accepted, ell


def _excess(table, out, accepted):
    """Each position's chi-square against the mixture of the target's
    conditionals given the emitted id before it, over the requests that reached
    it, as a multiple of a bound six standard deviations past its mean: above 1
    is a bias. Positions too few requests reached are left out. Prints each
    position's requests and excess."""
    cond = torch.softmax(table, -1)
    excess = []
    for k in range(STEPS + 1):
        reached = accepted >= k
        y = out[reached, k].long()
        if y.numel() < 2000:
            print(f"position {k}: {y.numel()} requests, left out")
            continue
        prior = torch.full_like(y, ANCHOR) if k == 0 else out[reached, k - 1].long()
        assert (cond[prior, y] > 0).all(), f"position {k} emitted a zero-mass id"
        expected = cond[prior].double().sum(0)
        counts = torch.bincount(y, minlength=VOCAB).double()
        live = expected > 0
        chi2 = ((counts - expected)[live] ** 2 / expected[live]).sum().item()
        dof = int(live.sum()) - 1
        excess.append(chi2 / (dof + 6 * (2 * dof) ** 0.5))
        print(f"position {k}: {y.numel()} requests, excess {excess[-1]:.3f}")
    return excess


def test_a_device_split_step_emits_the_autoregressive_target(chained):
    """A survival that reads only the ids before each draft splits the step's
    drafts unevenly, and every emitted position still follows the target's
    law given the one before it."""
    budget = N * STEPS // 2
    out, accepted, ell = _verify_split(chained, _survival(chained[0], False), budget)
    shares = torch.bincount(ell.long(), minlength=STEPS + 1)
    print(f"requests by verified drafts: {shares.tolist()}")
    assert int(ell.sum()) == budget
    assert (shares > N // 50).all(), shares.tolist()
    assert (accepted <= ell).all()
    steps = torch.arange(STEPS + 1, device=DEV)
    assert ((out >= 0) == (steps <= accepted[:, None])).all()
    excess = _excess(chained[4], out, accepted)
    assert len(excess) >= STEPS
    assert max(excess) < 1, excess


def test_the_check_catches_a_split_that_reads_the_drafts_it_verifies(chained):
    """The same check on a split whose survival reads each draft's own id --
    what an ell taken from the verified draft does: it biases what is
    emitted, and the check sees it."""
    budget = N * STEPS // 2
    out, accepted, _ = _verify_split(chained, _survival(chained[0], True), budget)
    excess = _excess(chained[4], out, accepted)
    assert max(excess) > 3, excess
