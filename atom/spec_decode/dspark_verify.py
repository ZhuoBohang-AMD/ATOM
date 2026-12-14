import logging
from collections.abc import Sequence

import numpy as np
import torch

logger = logging.getLogger("atom")

# Bounds the queued async ell copies if the GPU falls far behind.
_MAX_ELL_INFLIGHT = 4

# Steps back the adopted ell comes from. >= 2 so its copy has landed (the wait is
# free), < _MAX_ELL_INFLIGHT so record_ell cannot reuse the slot being read.
# >= 2 also keeps probability-ratio verification lossless; see
# `require_ell_from_older_drafts`.
_ELL_GENERATION = 2


def require_ell_from_older_drafts() -> None:
    """Refuse probability-ratio verification unless ell comes from older drafts.

    The ratio test (``ATOM_SPEC_LOSSLESS_SAMPLING``) is lossless only if each
    verified draft token x_k is distributed as q_k. With confidence-scheduled
    verification, the verify length of a block is the ell adopted
    ``_ELL_GENERATION`` steps back, i.e. computed from the confidence of drafts
    at least two steps older than the block being verified, so it does not
    depend on the samples it selects. An ell taken from the draft being
    verified would pick positions by their sampled values and bias the output.
    A request that sat a forward out (a prefill-only step proposes for other
    requests) still verifies the draft the copy ``_ELL_GENERATION`` back was
    computed from, so it is given an older copy's (`_resolve_ell`).

    The one exception, ``device_alloc``, splits a step's total from older
    drafts by the survival of the drafts it verifies: x_k's survival reads only
    the drafts before it, and a request's later drafts never rank above x_k
    (`dspark_device_alloc.allocate_top_c`), so whether x_k is verified does not
    depend on x_k. Under the token rule only, whose verdict at x_k reads
    nothing past it (`ModelRunner._check_dspark_device_alloc`).
    """
    if _ELL_GENERATION < 2:
        raise RuntimeError(
            "probability-ratio verification needs the verify length adopted "
            f"from drafts at least two steps old (_ELL_GENERATION >= 2, got "
            f"{_ELL_GENERATION}); otherwise it depends on the verified samples"
        )


def _landed(entry) -> np.ndarray:
    """An `_ell_pending` entry's ell on the host, once its copy has landed;
    a `skip_ell` step's entry holds its width, every request's ell."""
    event, cpu_buf, req_ids = entry
    if event is None:
        return np.full(len(req_ids), cpu_buf, dtype=np.int64)
    event.synchronize()
    return cpu_buf.numpy()


class VerifyScheduler:
    """Hardware-Aware Prefix Scheduler for confidence-scheduled block drafting.

    Owns the per-request verify-length (``ell``) machinery shared by any
    confidence-scheduled block drafter (DSpark today; e.g. a future Qwen block
    drafter next). Given the draft confidence head output it picks each request's
    verify length ``ell_r`` (paper Algorithm 1), then carries that ell across
    steps keyed by req_id (continuous batching reorders the batch between steps).

    Named for its product (the per-request verify length) rather than its input
    signal: the confidence head is one input to the schedule, but the class's job
    is to decide how many draft tokens each request verifies next step.

    The cost model inputs (``sps_table`` throughput profile, ``sts_temperatures``)
    are bound later by the runner's warmup/calibration; until then a synthetic
    monotone SPS stub keeps the path lossless.

    Sync-free by deferring: ell is adopted from a FIXED generation back, not from
    the latest copy (would pin the host to the GPU tail) nor from whichever has
    landed (per-rank, and ell is a shape under ragged). Stale ell is lossless --
    it only SIZES the next verify, and a short one is re-drafted next step.
    """

    # What `__init__` reads off the DSpark config, at the values that config
    # defaults to.
    early_stop = True
    step_log = None
    _last_confidence: torch.Tensor | None = None
    device_alloc = False
    survival_rows = 0
    _sps_table: torch.Tensor | None = None
    _sps_host: np.ndarray | None = None
    _last_full: int | None = None
    # The requests the kept survival is a row each of, once `record_ell` has
    # named them.
    survival_req_ids: list | None = None

    def __init__(self, runner):
        # runner: provides the shared async D2H stream (tokenID_processor).
        self.runner = runner
        # The width of a step `skip_ell` verified whole, until `record_ell`.
        self._last_full: int | None = None
        self.sps_table: torch.Tensor | None = None
        self.sts_temperatures: torch.Tensor | None = None
        self.calibration_profile = getattr(
            runner.config.dspark, "calibration_profile", None
        )
        if self.calibration_profile is not None:
            from atom.spec_decode.calibration import load_calibration

            self.sps_table, self.sts_temperatures = load_calibration(
                runner.config, runner.device
            )
        # The scheduler's maximum over every admitted count instead of its
        # first local one. Lossless for the reason `_ELL_GENERATION` gives: the
        # length a block is verified at was computed from older drafts.
        self.early_stop = (
            getattr(runner.config.dspark, "scheduler_search", "early_stop") != "global"
        )
        if not self.early_stop:
            require_ell_from_older_drafts()
        # Device-side allocation (`dspark_device_alloc`): the survival of the
        # draft just proposed, [rows of it, width], kept on the device for the
        # step that verifies it.
        self.device_alloc = bool(getattr(runner.config.dspark, "device_alloc", False))
        self._survival: torch.Tensor | None = None
        self.survival_rows = 0
        # Measurement aid: rank 0's per-forward record, and the confidences of
        # the draft just proposed, held until `record_ell` names its requests.
        self.step_log = None
        step_log_path = getattr(runner.config.dspark, "step_log", None)
        if step_log_path is not None and getattr(runner, "rank", 0) == 0:
            from atom.spec_decode.dspark_step_log import StepLog

            self.step_log = StepLog(step_log_path)
            self.step_log.header(runner.config, runner.device)
        self._last_confidence: torch.Tensor | None = None
        self._last_ell: torch.Tensor | None = None
        # FIFO of in-flight async D2H copies of ell, one entry per step:
        # (event, cpu_buf, req_ids). Read by index in _resolve_ell, never popped.
        self._ell_pending: list = []
        # Freshest RESOLVED {req_id: ell}, re-mapped onto each step's (possibly
        # reordered) batch by req_id. Lags the GPU by a step or two whenever the
        # CPU is running ahead -- see the class docstring.
        self._ell_map: dict = {}
        # Pinned landing ring for the D2H, [_MAX_ELL_INFLIGHT, max_num_seqs].
        # Allocated on first use (the runner's config is complete by then).
        self._ell_stage_ring: torch.Tensor | None = None
        self._ell_stage_idx = 0
        # Event of the D2H that last landed in each ring slot (None = unused).
        # Checked before the slot is handed out again: evicting an entry from
        # `_ell_pending` does NOT cancel its in-flight DMA, so queue length
        # alone cannot tell us a slot is free.
        self._ell_slot_event: list = [None] * _MAX_ELL_INFLIGHT
        # The GPU ell each slot's D2H reads, kept with the slot's event and
        # released when `_ell_stage` reuses the slot after that event: the
        # copy runs on the shared side stream, and a dropped ell would go to
        # the next default-stream allocation before a late copy reads it.
        self._ell_slot_source: list = [None] * _MAX_ELL_INFLIGHT
        # (event, ell) for copies into one-off buffers, which have no slot;
        # pruned once their event has completed.
        self._ell_oneoff_inflight: list = []
        # Ring index returned by the last `_ell_stage` call, or None when it
        # fell back to a one-off buffer. Consumed by `record_ell`.
        self._ell_last_slot: int | None = None

    @property
    def sps_table(self) -> torch.Tensor | None:
        return self._sps_table

    @sps_table.setter
    def sps_table(self, table: torch.Tensor | None) -> None:
        # A host copy for the per-step questions below, taken where the table
        # is bound (startup), not where it is asked.
        self._sps_table = table
        self._sps_host = (
            table.detach().float().cpu().numpy()
            if table is not None and table.ndim == 2
            else None
        )
        self._full_wins: dict[tuple[int, int], bool] = {}

    def _sps_row(self, requests: int) -> tuple[np.ndarray, int]:
        host = self._sps_host
        r = min(requests, host.shape[0] - 1)
        return host[r], r

    def full_length_wins(self, requests: int, width: int) -> bool:
        """Whether every draft of a step of ``requests`` is verified whatever
        its confidences (`dspark_scheduler.full_length_dominates`), on a table
        per request count. Depends on the count alone, the same on every rank
        and for every draft, so `skip_ell` taking it stays lossless."""
        if self._sps_host is None or requests <= 0:
            return False
        key = (requests, width)
        wins = self._full_wins.get(key)
        if wins is None:
            from atom.spec_decode.dspark_scheduler import full_length_dominates

            row, r = self._sps_row(requests)
            wins = full_length_dominates(row, r, width + 1)
            self._full_wins[key] = wins
        return wins

    def full_is_cheaper(self, requests: int, tokens: int, full_q: int) -> bool:
        """Whether a step of ``requests`` forwarding ``tokens`` runs no faster
        than at the full length, on a table per request count."""
        if self._sps_host is None:
            return False
        row, r = self._sps_row(requests)
        last = row.shape[0] - 1
        return bool(row[min(tokens, last)] <= row[min(r * full_q, last)])

    def skip_ell(self, confidence: torch.Tensor) -> None:
        """`compute_ell` and `set_last_ell` for a step `full_length_wins`
        holds: every request verifies its whole draft, decided on the host
        with nothing queued on the device."""
        if self.step_log is not None:
            self._last_confidence = confidence.detach()
        self._last_ell = None
        self._last_full = int(confidence.shape[1])
        self.survival_rows = 0

    def compute_ell(self, confidence: torch.Tensor) -> torch.Tensor:
        """Run the Hardware-Aware Prefix Scheduler (paper Algorithm 1) and return
        the per-request verify length ``ell`` as an int tensor [bs].

        This ONLY computes ell — it does not touch the draft tokens. The actual
        variable-length verification (Level B) consumes ell downstream to size
        each request's verification batch, which is where the throughput win
        comes from. Kept sync-free (no .item()/.tolist()) for the decode hot path.

        Args:
            confidence: [bs, L] per-position acceptance probs.
        """
        from atom.spec_decode.dspark_scheduler import schedule_prefix_lengths_tensor

        if self.step_log is not None:
            self._last_confidence = confidence.detach()

        bs, L = confidence.shape
        sps_table = self.sps_table
        if sps_table is not None and sps_table.ndim == 2:
            # A table per request count: what a step costs for its requests
            # whatever it verifies (the draft pass) is not the tokens' cost.
            sps_table = sps_table[min(bs, sps_table.shape[0] - 1)]
        if sps_table is None:
            # Synthetic monotone-decreasing SPS stub until real calibration lands.
            # The stub's slope is ~1/steps, and the prefix scheduler indexes it by
            # B = R + m (R = LOCAL decode bs). Under DP-attention each rank holds
            # only 1/dp_size of the batch, so a local-bs ramp is dp_size x too
            # steep -> throughput looks to drop dp_size x faster per admitted draft
            # -> the scheduler early-stops sooner -> per-request ell is
            # over-truncated (the acceptance tail collapses; a DP-only regression
            # vs TP, which sees the same stub but with a large bs / shallow slope).
            # Scale steps by dp_size so the local B range sits in the shallow head
            # of the ramp, matching the TP curve. (Real DP-aware SPS calibration
            # under ragged is the proper long-term fix; this keeps the stub sane.)
            dp = max(1, self.runner.config.parallel_config.data_parallel_size)
            sps_table = torch.linspace(
                1.0, 0.1, steps=dp * bs * (L + 1) + 1, device=confidence.device
            )
        if self.device_alloc:
            self._keep_survival(confidence)
        return schedule_prefix_lengths_tensor(
            confidence.detach(),
            sps_table,
            sts_temperatures=self.sts_temperatures,
            early_stop=self.early_stop,
        )

    def _keep_survival(self, confidence: torch.Tensor) -> None:
        """Keep the calibrated survival of the draft just proposed for the step
        that verifies it, rank 0's on every tensor-parallel rank: that step's
        layout is split by it, and ranks laying it out differently would add up
        each other's rows without a word."""
        from aiter.dist.parallel_state import get_tp_group

        from atom.spec_decode.dspark_scheduler import (
            calibrate_confidence,
            survival_probabilities,
        )

        rows, width = confidence.shape
        if self._survival is None or self._survival.shape[1] != width:
            self._survival = torch.zeros(
                self.runner.config.max_num_seqs,
                width,
                dtype=torch.float32,
                device=confidence.device,
            )
        kept = self._survival[:rows]
        kept.copy_(
            survival_probabilities(
                calibrate_confidence(confidence.detach(), self.sts_temperatures)
            )
        )
        if rows and not torch.cuda.is_current_stream_capturing():
            get_tp_group().broadcast(kept, src=0)
        self.survival_rows = rows
        self.survival_req_ids = None

    def survival(self, rows: int) -> torch.Tensor | None:
        """The kept survival, if it is of a draft over ``rows`` requests."""
        if self._survival is None or self.survival_rows != rows or rows == 0:
            return None
        return self._survival[:rows]

    def set_last_ell(self, ell: torch.Tensor | None) -> None:
        """Stash the ell computed by this step's propose() (or None)."""
        self._last_ell = ell
        self._last_full = None
        if ell is None:
            self._last_confidence = None
            self.survival_rows = 0

    def _ell_stage(self, n: int) -> torch.Tensor:
        """Free pinned ell landing slot."""
        # pin_memory: a pageable D2H is not async, and this copy sits behind the
        # whole step -- blocking here stalls the host on the GPU's tail.
        ring = self._ell_stage_ring
        width = ring.shape[1] if ring is not None else self.runner.config.max_num_seqs
        if n > width:
            # Unreachable (ell is [decode_bs] <= max_num_seqs); one-off rather
            # than corrupt the ring.
            self._ell_last_slot = None
            return torch.zeros(n, dtype=torch.int64, device="cpu", pin_memory=True)
        if ring is None:
            # device="cpu" is not optional: warmup runs with a GPU default
            # device, where unqualified pin_memory=True allocates on GPU and
            # dies with "Only dense CPU tensors can be pinned".
            ring = torch.zeros(
                _MAX_ELL_INFLIGHT,
                width,
                dtype=torch.int64,
                device="cpu",
                pin_memory=True,
            )
            self._ell_stage_ring = ring
        idx = self._ell_stage_idx
        busy = self._ell_slot_event[idx]
        if busy is not None and not busy.query():
            # Rotation alone does not free a slot: the ring and the _ell_pending
            # cap are the same size, so the index wraps onto an entry being
            # evicted -- and eviction does not cancel its DMA. Two writers, one
            # buffer, torn reads. Park the index and take a one-off buffer.
            self._ell_last_slot = None
            return torch.zeros(n, dtype=torch.int64, device="cpu", pin_memory=True)
        # The slot's previous copy has completed: its source can go.
        self._ell_slot_source[idx] = None
        slot = ring[idx]
        self._ell_last_slot = idx
        self._ell_stage_idx = (idx + 1) % _MAX_ELL_INFLIGHT
        return slot[:n]

    def record_ell(self, req_ids: Sequence) -> None:
        """Fire an ASYNC copy of this step's ell, keyed later by req_id.

        ell was computed in propose() ordered by THIS step's decode batch. We
        save {req_id: ell} so a LATER step can re-map it onto its own (possibly
        reordered) batch by req_id — batch position is not stable across steps
        under continuous batching.

        The copy is queued here; ``_resolve_ell`` adopts it once it is
        ``_ELL_GENERATION`` steps old.
        """
        ell = self._last_ell
        if self.step_log is not None and self._last_confidence is not None:
            self.step_log.draft(req_ids, self._last_confidence, ell)
            self._last_confidence = None
        if self.device_alloc:
            self.survival_req_ids = (
                list(req_ids) if len(req_ids) == self.survival_rows else None
            )
        full, self._last_full = self._last_full, None
        if full is not None:
            # No copy: the width stands in for the buffer (`_landed`).
            self._ell_pending.append((None, full, list(req_ids)))
            if len(self._ell_pending) > _MAX_ELL_INFLIGHT:
                del self._ell_pending[:-_MAX_ELL_INFLIGHT]
            return
        if ell is None:
            self._ell_pending.clear()
            self._ell_map = {}
            return
        ell = ell.detach().reshape(-1)
        # Reuse the runner's shared async D2H stream
        copy_stream = self.runner.tokenID_processor.async_copy_stream
        default_stream = torch.cuda.current_stream()
        event = torch.cuda.Event()
        cpu_buf = self._ell_stage(ell.numel())
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_stream(default_stream)
            cpu_buf.copy_(ell, non_blocking=True)
            event.record(copy_stream)
        # Bind the event and the source to the ring slot this copy is landing
        # in, so the slot is not handed out again, nor ell released, until the
        # DMA completes. This outlives the `_ell_pending` entry on purpose: the
        # eviction below drops bookkeeping, not the copy itself. A one-off
        # buffer has no slot, so its source is held until its event completes.
        if self._ell_oneoff_inflight:
            self._ell_oneoff_inflight = [
                (e, src) for e, src in self._ell_oneoff_inflight if not e.query()
            ]
        if self._ell_last_slot is not None:
            self._ell_slot_event[self._ell_last_slot] = event
            self._ell_slot_source[self._ell_last_slot] = ell
        else:
            self._ell_oneoff_inflight.append((event, ell))
        # Keep req_ids as a plain list snapshot (CPU-only, order-safe).
        self._ell_pending.append((event, cpu_buf, list(req_ids)))
        if len(self._ell_pending) > _MAX_ELL_INFLIGHT:
            del self._ell_pending[:-_MAX_ELL_INFLIGHT]

    def _resolve_ell(self) -> None:
        """Adopt the ell from a FIXED generation back (``_ELL_GENERATION``),
        for each request from a draft older than the one it verifies next.

        The generation is fixed, not "whichever copy happens to have landed".
        Which copies have landed depends on how far THIS rank's CPU has run
        ahead, so an opportunistic pick makes different TP ranks adopt different
        generations. ell sizes the ragged layout, i.e. it is a shape, so the
        ranks then disagree on token counts and hang in aiter's symmetric
        all-reduce, each spinning for peer signals that never come (measured:
        7 ranks at 48 tokens, 1 at 24). A fixed index is identical on every rank
        because ``_ell_pending`` is appended to once per step, host-side.

        The ``synchronize`` is the guarantee, not the cost: generation N-2's copy
        was fired two steps ago and waits only on step N-2's GPU work, so with
        the CPU at most a step or two ahead it has long landed and this is a
        no-op. (N-1 would be the one that actually blocks -- it is queued behind
        the previous step's entire forward.)

        A request verifies next the draft of the newest copy that names it. For
        the requests of the last propose that is a draft newer than the adopted
        copy's. A request that propose left out (it finished its step before a
        prefill-only one, or the batch changed) still holds the draft the
        adopted copy was computed from: an ell of the draft it sizes picks the
        verified positions by their samples, which the probability-ratio test
        does not survive (`require_ell_from_older_drafts`). It takes the newest
        landed copy older than its draft, or none, and verifies at full length.
        Which copy that is follows from the copies' request lists alone, so the
        ranks still agree.
        """
        pending = self._ell_pending
        self._ell_map = {}
        newest = len(pending) - _ELL_GENERATION
        if newest < 0:
            return  # too early to have one -> full length
        req_ids = pending[newest][2]
        if pending[-1][2] == req_ids:
            # Every request of the adopted copy drafted again since.
            ell_np = _landed(pending[newest]).astype(np.int32)
            n = min(len(req_ids), ell_np.shape[0])
            self._ell_map = {req_ids[i]: int(ell_np[i]) for i in range(n)}
            return
        drafted = {}  # request -> the copy of the draft it verifies next
        for index in range(len(pending) - 1, -1, -1):
            for req in pending[index][2]:
                drafted.setdefault(req, index)
        ell_map = {}
        for index in range(newest, -1, -1):
            req_ids = pending[index][2]
            rows = [
                (row, req)
                for row, req in enumerate(req_ids)
                if drafted[req] > index and req not in ell_map
            ]
            if not rows:
                continue
            ell_np = _landed(pending[index])
            for row, req in rows:
                if row < ell_np.shape[0]:
                    ell_map[req] = int(ell_np[row])
        self._ell_map = ell_map

    @property
    def ell_by_req(self) -> dict:
        """{req_id: ell} from a fixed generation back, so every TP rank adopts
        the SAME one — see ``_resolve_ell``. Read this at the top of a step; the
        sync it performs is a no-op there and a real stall anywhere later."""
        self._resolve_ell()
        return self._ell_map

    @ell_by_req.setter
    def ell_by_req(self, value: dict) -> None:
        # Direct assignment (e.g. reset to {}) drops the in-flight copies too.
        self._ell_map = value
        self._ell_pending.clear()

    def ell_nonblocking(self) -> dict:
        """Non-blocking read for the SAME-step postprocess path (carried back to
        the scheduler as fwd_output.dspark_ell).

        Returns the map ``ell_by_req`` already resolved at the top of this step
        WITHOUT re-resolving: by now ``record_ell`` has appended this step's
        entry, so the fixed generation would land on a copy that is still in
        flight and the synchronize would really block. Correctness: the scheduler
        only uses it to set seq.dspark_next_ell for NEXT-step sizing, and the
        worker re-reads ell_by_req next step regardless.
        """
        return dict(self._ell_map)
