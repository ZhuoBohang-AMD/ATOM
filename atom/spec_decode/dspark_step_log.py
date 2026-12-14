# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A per-forward record of what DSpark's confidence-scheduled verify did.

A measurement aid, off unless ``--dspark-config '{"step_log": PATH}'`` names a
file; rank 0 then appends JSON lines to it. From them one fits the confidence
calibration (a draft's confidences against how many of its tokens the target
accepted) and the step-time table (a forward's requests and tokens against how
long the step took), and replays other schedules offline.

Two kinds of line, joined offline by request id and forward number:

* ``draft``: the confidences of the drafts a forward proposed, and the verify
  length the scheduler computed from them. A request's draft is verified by the
  next forward that holds the request.
* ``forward``: the requests a forward held as decodes and the tokens each
  forwarded; the accepted and rejected counts of a verification, the PREVIOUS
  forward's when ``deferred`` (they reach the host a forward late) and this
  one's otherwise; the wall time; and the step times that have resolved since
  the last line.

A draft's line is written once its copy has landed, so it may come after the
line of the forward that verifies it: join by forward number, not line order.

``atom.spec_decode.dspark_calibrate`` reads the file.

Nothing here waits on the GPU: the confidences are copied to the host behind
the draft pass and written once the copy has landed, and the step times are
read off timing events that have already completed. A step time runs from one
forward's outputs to the next one's on the GPU, so it is the step's own as long
as the host keeps ahead of the GPU, which serving does.

``calibration``: the startup replays of the recorded request graphs, one
``[requests, rows, ms]`` per graph (rank 0's own timings), ``unit`` "rows".
"""

from __future__ import annotations

import atexit
import json
import time
from collections import deque
from collections.abc import Sequence

import numpy as np
import torch

_FLUSH_EVERY = 64
_EVENTS_KEPT = 8
# Drafts whose copy is still in flight past this many are waited for: a GPU
# that far behind is stalled anyway.
_DRAFTS_IN_FLIGHT = 64


def _ints(values) -> list[int]:
    if values is None:
        return []
    return np.asarray(values).astype(np.int64).reshape(-1).tolist()


def _plain(value):
    """A request id as JSON takes it: numpy integers are not its integers."""
    return int(value) if isinstance(value, np.integer) else str(value)


class StepLog:
    def __init__(self, path: str):
        self._file = open(path, "a", buffering=1 << 16)  # noqa: SIM115
        atexit.register(self.close)
        # Forwards marked so far: the number the lines are joined by.
        self.forward = 0
        # (forward number, timing event at its outputs), oldest first.
        self._events: deque = deque()
        # (record without its GPU fields, confidence, ell, copy done), oldest
        # first: drafts whose host copy may still be in flight.
        self._drafts: deque = deque()
        # (record, its lengths' host copy or None, copy done or None), oldest
        # first: forwards whose lengths the device split, and those after them,
        # so forward lines keep their order.
        self._forwards: deque = deque()
        self._unflushed = 0

    def header(self, config, device) -> None:
        """The deployment the lines after it are of: what a calibration
        profile fitted from them is bound to."""
        from atom.spec_decode.calibration import calibration_identity

        try:
            identity, error = calibration_identity(config, device), None
        except Exception as exc:  # noqa: BLE001 - the log still serves the rest
            identity, error = None, repr(exc)
        self._write(
            {
                "kind": "header",
                "identity": identity,
                "identity_error": error,
                "draft_width": config.speculative_config.num_speculative_tokens,
                "max_num_seqs": config.max_num_seqs,
                "dspark": dict(getattr(config.dspark, "__dict__", {})),
            }
        )
        self._file.flush()

    def mark_forward_done(self) -> None:
        """Once a forward, where its outputs are complete on the GPU."""
        self.forward += 1
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self._events.append((self.forward, event))
        if len(self._events) > _EVENTS_KEPT:
            self._events.popleft()

    def _resolved_step_ms(self) -> list[list]:
        """``[forward, ms]`` for each step whose two ends have completed.

        A step runs from the previous forward's outputs to this forward's: the
        previous forward's draft pass, then this forward and its verification.
        Only completed events are read, so this never waits on the GPU.
        """
        out = []
        events = self._events
        while len(events) >= 2 and events[1][1].query():
            (before, start), (number, end) = events[0], events[1]
            if number == before + 1:
                out.append([number, round(start.elapsed_time(end), 4)])
            events.popleft()
        return out

    def draft(
        self,
        req_ids: Sequence,
        confidence: torch.Tensor,
        ell: torch.Tensor | None,
    ) -> None:
        """The drafts this forward proposed, one row per request in ``req_ids``.

        Queued behind the draft pass on the current stream; written once the
        copy has landed.
        """
        if confidence.shape[0] != len(req_ids):
            # Rows that cannot be told apart by request are of no use offline.
            self._write(
                {
                    "kind": "draft_mismatch",
                    "forward": self.forward,
                    "requests": len(req_ids),
                    "rows": int(confidence.shape[0]),
                }
            )
            return
        # A non-blocking copy to the host lands in pinned memory and returns at
        # once; the event says when it has landed.
        host = confidence.detach().float().to("cpu", non_blocking=True)
        ell_host = None if ell is None else ell.detach().to("cpu", non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        record = {"kind": "draft", "forward": self.forward, "req_ids": list(req_ids)}
        self._drafts.append((record, host, ell_host, done))
        self._write_landed_drafts(wait=len(self._drafts) > _DRAFTS_IN_FLIGHT)

    def _write_landed_drafts(self, wait: bool = False) -> None:
        drafts = self._drafts
        while drafts:
            record, host, ell_host, done = drafts[0]
            if not done.query():
                if not wait:
                    return
                done.synchronize()
            drafts.popleft()
            record["confidence"] = [[round(c, 6) for c in row] for row in host.tolist()]
            record["ell"] = None if ell_host is None else _ints(ell_host)
            self._write(record)
            wait = False

    def calibration(self, samples) -> None:
        """The startup replays: ``[requests, rows, ms]`` a graph."""
        self._write(
            {
                "kind": "calibration",
                "unit": "rows",
                "samples": [list(s) for s in samples],
            }
        )
        self._file.flush()

    def forward_record(
        self,
        *,
        verified: bool,
        deferred: bool,
        prefill: tuple[int, int],
        req_ids: Sequence,
        lens,
        verdict_req_ids: Sequence,
        bonus,
        rejected,
        host_lens=None,
        rows: int | None = None,
        graph: bool | None = None,
    ) -> None:
        """This forward's decode rows, and the verdict the host has by now.

        ``prefill``: the forward's prefill requests and their tokens, which a
        step time is not comparable across. ``verdict_req_ids``: the requests
        ``bonus`` and ``rejected`` are aligned with. ``lens`` on the GPU: the
        device split the forward's drafts (``device_alloc``) from the host's
        ``host_lens``; the line is written once their copy has landed.
        ``rows``: the rows the forward ran, padding included; ``graph``:
        whether it replayed a recording (one of ``rows``).
        """
        self._write_landed_drafts()
        device_lens = isinstance(lens, torch.Tensor) and lens.is_cuda
        record = {
            "kind": "forward",
            "forward": self.forward,
            "t": round(time.time(), 3),
            "verified": bool(verified),
            "deferred": bool(deferred),
            "prefill": [int(prefill[0]), int(prefill[1])],
            "req_ids": list(req_ids),
            "lens": None if device_lens else _ints(lens),
            "verdict_req_ids": list(verdict_req_ids),
            "bonus": _ints(bonus),
            "rejected": _ints(rejected),
            "step_ms": self._resolved_step_ms(),
        }
        if rows is not None:
            record["rows"] = int(rows)
            record["graph"] = bool(graph)
        if device_lens:
            record["device_alloc"] = True
            record["host_lens"] = _ints(host_lens)
            host = lens.detach().to("cpu", non_blocking=True)
            done = torch.cuda.Event()
            done.record()
            self._forwards.append((record, host, done))
        elif self._forwards:
            self._forwards.append((record, None, None))
        else:
            self._write(record)
            return
        self._write_landed_forwards(wait=len(self._forwards) > _DRAFTS_IN_FLIGHT)

    def _write_landed_forwards(self, wait: bool = False) -> None:
        forwards = self._forwards
        while forwards:
            record, host, done = forwards[0]
            if done is not None and not done.query():
                if not wait:
                    return
                done.synchronize()
            forwards.popleft()
            if host is not None:
                record["lens"] = _ints(host)
            self._write(record)
            wait = False

    def _write(self, record: dict) -> None:
        self._file.write(json.dumps(record, separators=(",", ":"), default=_plain))
        self._file.write("\n")
        self._unflushed += 1
        if self._unflushed >= _FLUSH_EVERY:
            self._file.flush()
            self._unflushed = 0

    def close(self) -> None:
        if self._file.closed:
            return
        try:
            while self._drafts:
                self._write_landed_drafts(wait=True)
            while self._forwards:
                self._write_landed_forwards(wait=True)
        finally:
            self._file.close()
