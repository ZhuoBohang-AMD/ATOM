# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Offline fits from DSpark step logs (``atom.spec_decode.dspark_step_log``).

Two things the confidence-scheduled verify needs and a server cannot make up:

* the per-position temperatures that make a draft's confidences mean what the
  scheduler takes them to mean (the chance its first k tokens are all
  accepted), fitted on some requests and checked on others;
* how long a step takes at a given number of requests and of forwarded
  tokens, on the path the verify actually runs.

``report`` prints the temperature fits and how well they hold.
``capacity-profile`` writes the calibration profile
``--dspark-config '{"calibration_profile": PATH}'`` loads, for a ragged verify
on FULL graphs: its step time is the recording that holds the step's tokens
(`dspark_scheduler.capacity_step_ms`), from a log's startup graph times, plus
what its full-length steps spent besides the graph.

    python -m atom.spec_decode.dspark_calibrate report steps.jsonl
    python -m atom.spec_decode.dspark_calibrate capacity-profile \\
        --confidence-log full.jsonl --calibration startup.jsonl --out profile.json

Fit on a log whose verify ran at the full length: a shortened verify hides
what the tokens past it would have done.
"""

from __future__ import annotations

import argparse
import bisect
import json
import sys
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_TEMPERATURES = np.geomspace(0.2, 5.0, 97)  # symmetric in log, 1.0 in the middle


def read_step_log(path) -> list[dict]:
    """A log's records in the order written. A last line cut short by the
    server's exit is dropped."""
    records = []
    lines = Path(path).read_text().splitlines()
    for number, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if number != len(lines) - 1:
                raise
    return records


def log_header(records: list[dict]) -> dict | None:
    """The deployment a log was taken on: the last one, a log being appended
    to across restarts of one deployment."""
    headers = [r for r in records if r.get("kind") == "header"]
    return headers[-1] if headers else None


# ----------------------------------------------------------------------------
# A draft and what verifying it found
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Verified:
    req_id: object
    draft_forward: int  # the forward that proposed the draft
    forward: int  # the forward that verified it
    confidence: tuple[float, ...]
    ell: int | None  # the verify length the scheduler computed from this draft
    drafts: int  # draft tokens the verify covered
    accepted: int  # of those, how many the target accepted

    @property
    def censored(self) -> bool:
        """Every token the verify covered was accepted: what the ones past it
        would have done is not known."""
        return self.accepted >= self.drafts


def segments(records: list[dict]) -> list[list[dict]]:
    """A log's records between server starts: forward numbers restart at each
    header line."""
    out: list[list[dict]] = [[]]
    for record in records:
        if record.get("kind") == "header" and out[-1]:
            out.append([])
        out[-1].append(record)
    return [segment for segment in out if segment]


def pair_verifications(records: list[dict]) -> list[Verified]:
    """Each verified draft of one log, in the order verified.

    A forward that holds a request as a decode verifies the request's latest
    draft proposed by an earlier forward, unless an earlier forward already
    did. Its verdict is on the forward's own line or, deferred, on the next
    one's. Joined by forward number: a draft's line may come late.
    """
    out: list[Verified] = []
    for segment in segments(records):
        drafts: dict = defaultdict(list)  # request -> [(forward, confidence, ell)]
        forwards = []
        for record in segment:
            kind = record.get("kind")
            if kind == "draft":
                ells = record["ell"] or [None] * len(record["req_ids"])
                for req, confidence, ell in zip(
                    record["req_ids"], record["confidence"], ells
                ):
                    drafts[req].append((record["forward"], tuple(confidence), ell))
            elif kind == "forward":
                forwards.append(record)
        forwards.sort(key=lambda r: r["forward"])
        numbers = {}
        for req, proposed in drafts.items():
            proposed.sort(key=lambda d: d[0])
            numbers[req] = [d[0] for d in proposed]
        last_verified: dict = {}  # request -> forward of its draft verified last
        awaiting: dict = {}  # (forward, request) -> (draft, tokens forwarded)
        for record in forwards:
            if not record["verified"]:
                continue
            forward = record["forward"]
            for req, length in zip(record["req_ids"], record["lens"]):
                if req not in drafts:
                    continue
                i = bisect.bisect_left(numbers[req], forward) - 1
                if i < 0 or numbers[req][i] <= last_verified.get(req, -1):
                    continue
                last_verified[req] = numbers[req][i]
                if length >= 1:
                    awaiting[(forward, req)] = (drafts[req][i], length)
        for record in forwards:
            verdict_of = (
                record["forward"] - 1 if record["deferred"] else record["forward"]
            )
            for req, accepted in zip(record["verdict_req_ids"], record["bonus"]):
                entry = awaiting.pop((verdict_of, req), None)
                if entry is None:
                    continue
                (draft_forward, confidence, ell), length = entry
                drafts_verified = min(length - 1, len(confidence))
                if 0 <= accepted <= drafts_verified:
                    out.append(
                        Verified(
                            req,
                            draft_forward,
                            verdict_of,
                            confidence,
                            ell,
                            drafts_verified,
                            accepted,
                        )
                    )
    return out


# ----------------------------------------------------------------------------
# Sequential temperature scaling
# ----------------------------------------------------------------------------


def survival_labels(samples: list[Verified], width: int):
    """``(confidence, alive, known)``, each ``[samples, width]``.

    ``alive[n, k]``: sample n's first k + 1 draft tokens were all accepted.
    ``known[n, k]``: the verify shows whether they were -- it covered them, or
    it saw a rejection before it ran out.
    """
    confidence = np.array([s.confidence[:width] for s in samples], dtype=np.float64)
    confidence = confidence.reshape(len(samples), width)
    accepted = np.array([s.accepted for s in samples], dtype=np.int64)[:, None]
    drafts = np.array([s.drafts for s in samples], dtype=np.int64)[:, None]
    prefix = np.arange(1, width + 1)[None, :]
    return confidence, accepted >= prefix, (prefix <= drafts) | (accepted < drafts)


def _logit(confidence: np.ndarray) -> np.ndarray:
    """``calibrate_confidence``'s logit, of the confidence clipped as it does."""
    c = np.clip(confidence, 1e-6, 1 - 1e-6)
    return np.log(c) - np.log1p(-c)


def _scaled(confidence: np.ndarray, temperature) -> np.ndarray:
    """``calibrate_confidence``'s arithmetic."""
    return 1.0 / (1.0 + np.exp(-_logit(confidence) / temperature))


def calibration_error(predicted: np.ndarray, outcome: np.ndarray, bins: int = 15):
    """Expected calibration error over equal-count bins of the prediction."""
    if predicted.size == 0:
        return float("nan")
    order = np.argsort(predicted, kind="stable")
    total = 0.0
    for chunk in np.array_split(order, min(bins, predicted.size)):
        total += abs(predicted[chunk].mean() - outcome[chunk].mean()) * chunk.size
    return float(total / predicted.size)


def fit_sts_temperatures(
    confidence: np.ndarray,
    alive: np.ndarray,
    known: np.ndarray,
    *,
    min_samples: int = 200,
    objective: str = "ece",
) -> list[float]:
    """Per-position temperatures, position by position. A position with fewer
    than ``min_samples`` outcomes to fit on keeps temperature 1.

    ``objective``:
      - ``"ece"``: the paper's sequential temperature scaling (DSpark, section
        3.2.1) -- left to right, a grid search for the temperature under which
        the survival to this position, given the temperatures before it, is
        best calibrated against whether the prefix survived. It fits the
        product the scheduler ranks by directly, so each position also absorbs
        what the ones before it left; with few surviving drafts that makes the
        later temperatures swing.
      - ``"likelihood"``: the temperature under which the position's
        confidence best predicts whether its token was accepted, over the
        drafts whose tokens before it all were -- which is what the confidence
        is read as. One slope of a logistic fit: a single optimum.
    """
    if objective not in ("likelihood", "ece"):
        raise ValueError(f"unknown STS objective {objective!r}")
    width = confidence.shape[1]
    temperatures = [1.0] * width
    survival = np.ones(confidence.shape[0])
    reached = np.ones(confidence.shape[0], dtype=bool)
    for k in range(width):
        rows = known[:, k] & reached if objective == "likelihood" else known[:, k]
        if int(rows.sum()) >= min_samples:
            outcome = alive[rows, k].astype(np.float64)
            logit = _logit(confidence[rows, k])
            errors = []
            for t in _TEMPERATURES:
                if objective == "likelihood":
                    # -log sigmoid(z) = softplus(-z): a confidence at the clip
                    # scaled past what a double tells from 1 stays finite.
                    z = logit / t
                    errors.append(
                        float(
                            np.mean(
                                outcome * np.logaddexp(0.0, -z)
                                + (1.0 - outcome) * np.logaddexp(0.0, z)
                            )
                        )
                    )
                else:
                    scaled = _scaled(confidence[rows, k], t)
                    errors.append(calibration_error(survival[rows] * scaled, outcome))
            best = min(errors)
            # Of the temperatures that do as well, the one nearest to none.
            ties = [t for t, e in zip(_TEMPERATURES, errors) if e <= best + 1e-12]
            temperatures[k] = float(min(ties, key=lambda t: abs(np.log(t))))
        survival = survival * _scaled(confidence[:, k], temperatures[k])
        reached = alive[:, k]
    return temperatures


def survival_quality(confidence, alive, known, temperatures) -> list[dict]:
    """Per prefix length: how the predicted survival compares with what
    happened, on the rows where that is known."""
    out = []
    survival = np.ones(confidence.shape[0])
    for k in range(confidence.shape[1]):
        survival = survival * _scaled(confidence[:, k], temperatures[k])
        rows = known[:, k]
        predicted, outcome = survival[rows], alive[rows, k].astype(np.float64)
        some = predicted.size > 0
        out.append(
            {
                "prefix": k + 1,
                "samples": int(rows.sum()),
                "survived": float(outcome.mean()) if some else None,
                "predicted": float(predicted.mean()) if some else None,
                "ece": calibration_error(predicted, outcome) if some else None,
                "brier": float(((predicted - outcome) ** 2).mean()) if some else None,
            }
        )
    return out


def held_out(req_id, percent: int) -> bool:
    """Whether a request's samples are kept out of the fit. By request, so no
    request is both fitted on and checked against."""
    return zlib.crc32(str(req_id).encode()) % 100 < percent


def sts_report(samples: list[Verified], width: int, *, percent: int, min_samples: int):
    """Both fits, on the requests not held out, and how each does on the ones
    that are, next to the confidences as they come."""
    train = [s for s in samples if not held_out(s.req_id, percent)]
    check = [s for s in samples if held_out(s.req_id, percent)]
    labels = survival_labels(check, width)
    out = {
        "samples": {"fit": len(train), "held_out": len(check)},
        "shortened_and_all_accepted": sum(
            s.censored and s.drafts < width for s in samples
        ),
        "temperatures": {},
        "held_out_raw": survival_quality(*labels, [1.0] * width),
        "held_out_fitted": {},
    }
    for objective in ("likelihood", "ece"):
        temperatures = fit_sts_temperatures(
            *survival_labels(train, width),
            min_samples=min_samples,
            objective=objective,
        )
        out["temperatures"][objective] = [round(t, 4) for t in temperatures]
        out["held_out_fitted"][objective] = survival_quality(*labels, temperatures)
    return out


# ----------------------------------------------------------------------------
# Step time: the recorded graphs and what a step spends besides them
# ----------------------------------------------------------------------------


class GraphTimes:
    """Startup replay times of the recorded decode graphs, ``ms[(requests,
    rows)]``, from a step log's ``calibration`` line."""

    def __init__(self, samples):
        self.ms = {(int(r), int(n)): float(ms) for r, n, ms in samples}
        self.sizes = sorted({r for r, _ in self.ms})
        self.row_tiers = {
            r: sorted(n for rr, n in self.ms if rr == r) for r in self.sizes
        }

    def padded(self, requests: int) -> int | None:
        """The graph a step of ``requests`` decodes runs on."""
        return next((size for size in self.sizes if size >= requests), None)

    def full(self, size: int, width: int) -> float:
        """The graph of ``size`` requests each verifying ``width`` drafts."""
        return self.ms[(size, size * (width + 1))]


def graph_times(records: list[dict]) -> GraphTimes | None:
    lines = [r for r in records if r.get("kind") == "calibration"]
    return GraphTimes(lines[-1]["samples"]) if lines else None


@dataclass
class Step:
    forward: int
    ms: float  # measured, at the full length
    verified: list[Verified]  # the step's requests, in row order


def full_length_steps(records: list[dict], width: int) -> list[Step]:
    """The steady steps of a full-length log: a verifying forward and the one
    before it with no prefill, every request at the full length and every
    verdict known, and the step's time resolved."""
    steps: list[Step] = []
    for segment in segments(records):
        forwards = {r["forward"]: r for r in segment if r.get("kind") == "forward"}
        step_ms = {}
        for record in forwards.values():
            for number, ms in record["step_ms"]:
                step_ms[number] = float(ms)
        by_forward = defaultdict(dict)
        for v in pair_verifications(segment):
            by_forward[v.forward][v.req_id] = v
        for number in sorted(forwards):
            record = forwards[number]
            if not record["verified"] or not record["req_ids"]:
                continue
            before = forwards.get(number - 1)
            if before is None or record["prefill"][0] or before["prefill"][0]:
                continue
            if number not in step_ms or any(n != width + 1 for n in record["lens"]):
                continue
            rows = [by_forward[number].get(req) for req in record["req_ids"]]
            if any(v is None or v.drafts != width for v in rows):
                continue
            steps.append(Step(number, step_ms[number], rows))
    return steps


def base_ms_by_size(steps, times, width: int, sizes) -> dict[int, float]:
    """What a step costs besides the target graph, at each capture size: the
    median over full-length ``steps`` of the step less its graph, linear in
    the size between sizes those steps ran at and held flat past them."""
    other = defaultdict(list)
    for step in steps:
        size = times.padded(len(step.verified))
        if size is not None:
            other[size].append(step.ms - times.full(size, width))
    if not other:
        raise SystemExit("no steady full-length step to measure the rest of a step on")
    seen = sorted(other)
    medians = [float(np.median(other[s])) for s in seen]
    return {int(s): float(np.interp(s, seen, medians)) for s in sizes}


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------


def _load(paths):
    samples, headers = [], []
    for path in paths:
        records = read_step_log(path)
        samples.extend(pair_verifications(records))
        header = log_header(records)
        if header is None:
            raise SystemExit(f"{path}: no header line; not a step log")
        headers.append(header)
    first = dict(headers[0])
    for header in headers[1:]:
        for key in ("identity", "draft_width"):
            if header[key] != first[key]:
                raise SystemExit(f"the logs differ in {key}: not one deployment")
        first["max_num_seqs"] = max(first["max_num_seqs"], header["max_num_seqs"])
    return samples, first


def _report(args) -> dict:
    samples, header = _load(args.logs)
    width = header["draft_width"]
    return {
        "draft_width": width,
        "verified_drafts": len(samples),
        "verified_by_next_forward": sum(
            s.forward == s.draft_forward + 1 for s in samples
        ),
        "sts": sts_report(
            samples, width, percent=args.held_out, min_samples=args.min_sts_samples
        ),
    }


def _capacity_profile(args) -> dict:
    from atom.spec_decode.dspark_scheduler import capacity_step_ms

    samples, header = _load(args.confidence_log)
    records = [r for path in args.confidence_log for r in read_step_log(path)]
    calibration = read_step_log(args.calibration)
    time_header = log_header(calibration)
    if time_header is None:
        raise SystemExit(f"{args.calibration}: no header line; not a step log")
    for key in ("identity", "draft_width"):
        if header[key] != time_header[key]:
            raise SystemExit(f"the two sets of logs differ in {key}")
    if header["identity"] is None:
        raise SystemExit("the logs carry no deployment identity")
    width = header["draft_width"]
    full_q = width + 1
    times = graph_times(calibration)
    if times is None:
        raise SystemExit(f"{args.calibration}: no calibration line")
    max_num_seqs = args.max_num_seqs or header["max_num_seqs"]
    steps = full_length_steps(records, width)
    base_ms = base_ms_by_size(steps, times, width, times.sizes)
    step_ms = capacity_step_ms(times.ms, times.sizes, full_q, max_num_seqs, base_ms)
    by_requests = 1000.0 / step_ms
    full = [s for s in samples if s.drafts >= width]
    temperatures = fit_sts_temperatures(
        *survival_labels(
            [s for s in full if not held_out(s.req_id, args.held_out)], width
        ),
        min_samples=args.min_sts_samples,
        objective=args.sts_objective,
    )
    return {
        "version": 1,
        "identity": header["identity"],
        "draft_width": width,
        "max_num_seqs": max_num_seqs,
        "sts_temperatures": [round(t, 4) for t in temperatures],
        "sps_table": [round(float(x), 4) for x in by_requests[max_num_seqs]],
        "sps_by_requests": [[round(float(x), 4) for x in row] for row in by_requests],
        "measured": {
            "cost": "capacity",
            "graph_sizes": times.sizes,
            "graph_rows": {str(s): times.row_tiers[s] for s in times.sizes},
            "base_ms_by_size": {str(s): round(v, 4) for s, v in base_ms.items()},
            "full_length_steps": len(steps),
            "full_length_drafts": len(full),
            "sts_objective": args.sts_objective,
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub):
        sub.add_argument("--held-out", type=int, default=30, metavar="PERCENT")
        sub.add_argument("--min-sts-samples", type=int, default=200)

    report = commands.add_parser(
        "report", help="print the temperature fits and their quality"
    )
    report.add_argument("logs", nargs="+")
    common(report)
    capacity = commands.add_parser(
        "capacity-profile",
        help="write a calibration profile for a ragged verify on FULL graphs",
    )
    capacity.add_argument("--confidence-log", nargs="+", required=True)
    capacity.add_argument(
        "--calibration", required=True, help="a step log with a calibration line"
    )
    capacity.add_argument("--out", required=True)
    capacity.add_argument("--max-num-seqs", type=int, default=None)
    capacity.add_argument(
        "--sts-objective", choices=("ece", "likelihood"), default="ece"
    )
    common(capacity)
    args = parser.parse_args(argv)

    if args.command == "report":
        json.dump(_report(args), sys.stdout, indent=1)
        sys.stdout.write("\n")
    else:
        Path(args.out).write_text(json.dumps(_capacity_profile(args)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
