# SPDX-License-Identifier: MIT
"""Offline fits from a DSpark step log: pairing drafts with their verdicts,
the temperature fit and its held-out check, and the calibration profile's
step time."""

import json

import numpy as np
import pytest

from atom.spec_decode import dspark_calibrate as cal
from atom.spec_decode.calibration import validate_calibration

WIDTH = 7
HEADER = {
    "kind": "header",
    "identity": {"model": "m"},
    "draft_width": WIDTH,
    "max_num_seqs": 4,
}


def _draft(forward, req_ids, confidence, ell=None):
    return {
        "kind": "draft",
        "forward": forward,
        "req_ids": req_ids,
        "confidence": confidence,
        "ell": ell,
    }


def _forward(forward, req_ids, lens, verdict_req_ids=(), bonus=(), **kw):
    return {
        "kind": "forward",
        "forward": forward,
        "verified": kw.get("verified", True),
        "deferred": kw.get("deferred", True),
        "prefill": kw.get("prefill", [0, 0]),
        "req_ids": list(req_ids),
        "lens": list(lens),
        "verdict_req_ids": list(verdict_req_ids),
        "bonus": list(bonus),
        "rejected": [],
        "step_ms": kw.get("step_ms", []),
    }


# ----------------------------------------------------------------------------
# pairing
# ----------------------------------------------------------------------------


def test_deferred_verdict_is_paired_with_the_draft_it_judged():
    a, b = [0.9] * WIDTH, [0.2] * WIDTH
    records = [
        HEADER,
        # Forward 1 proposes; forward 2 verifies (request 8 shortened to two
        # drafts) and proposes again; forward 3 carries forward 2's verdict.
        _draft(1, [7, 8], [a, b], [7, 2]),
        _forward(1, [7, 8], [1, 1], verified=False),
        _draft(2, [7, 8], [b, a], [1, 7]),
        _forward(2, [7, 8], [8, 3], [7, 8], [0, 0]),
        _draft(3, [7, 8], [a, a]),
        _forward(3, [7, 8], [8, 8], [7, 8], [5, 2]),
    ]
    first, second = cal.pair_verifications(records)
    assert (first.req_id, first.draft_forward, first.forward) == (7, 1, 2)
    assert (first.confidence, first.ell, first.drafts, first.accepted) == (
        tuple(a),
        7,
        7,
        5,
    )
    assert not first.censored
    assert (second.confidence, second.drafts, second.accepted) == (tuple(b), 2, 2)
    assert second.censored  # both verified tokens accepted: the rest unknown


def test_a_draft_line_written_after_its_verification_still_pairs():
    """The log writes a draft once its host copy lands: possibly after the
    line of the forward that verified it."""
    a, b = [0.9] * WIDTH, [0.3] * WIDTH
    records = [
        HEADER,
        _forward(1, [7], [1], verified=False),
        _forward(2, [7], [8]),
        _draft(1, [7], [a]),
        _forward(3, [7], [8], [7], [4]),
        _draft(2, [7], [b]),
        _forward(4, [7], [1], [7], [1], verified=False),
        _draft(3, [7], [a]),
    ]
    first, second = cal.pair_verifications(records)
    assert (first.draft_forward, first.forward, first.confidence, first.accepted) == (
        1,
        2,
        tuple(a),
        4,
    )
    assert (second.draft_forward, second.forward, second.confidence) == (2, 3, tuple(b))
    assert second.accepted == 1


def test_undeferred_verdict_is_the_forward_s_own():
    records = [
        HEADER,
        _draft(1, ["a"], [[0.5] * WIDTH]),
        _forward(1, ["a"], [1], ["a"], [0], verified=False, deferred=False),
        _draft(2, ["a"], [[0.6] * WIDTH]),
        _forward(2, ["a"], [8], ["a"], [3], deferred=False),
    ]
    (only,) = cal.pair_verifications(records)
    assert (only.draft_forward, only.forward, only.accepted) == (1, 2, 3)
    assert only.confidence == (0.5,) * WIDTH


def test_a_restart_and_an_impossible_count_pair_nothing():
    records = [
        HEADER,
        _draft(1, [7], [[0.5] * WIDTH]),
        _forward(1, [7], [1], verified=False),
        HEADER,  # the server restarted: forward numbers start over
        _forward(1, [7], [8]),
        _forward(2, [7], [8], [7], [3]),
        _draft(2, [9], [[0.5] * WIDTH]),
        _forward(3, [9], [4], [], []),
        _forward(4, [9], [4], [9], [6]),  # more accepted than were verified
    ]
    assert cal.pair_verifications(records) == []


# ----------------------------------------------------------------------------
# temperatures
# ----------------------------------------------------------------------------


def _synthetic(samples, temperature, *, seed=0, drafts=WIDTH):
    """Drafts whose tokens are accepted with the probability their confidence
    means at ``temperature``, the confidences themselves being off by it."""
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0.3, 0.995, size=(samples, WIDTH))
    truth = cal._scaled(raw, temperature)
    accepted_each = rng.uniform(size=raw.shape) < truth
    out = []
    for n in range(samples):
        run = 0
        while run < drafts and accepted_each[n, run]:
            run += 1
        out.append(cal.Verified(n % 500, 0, 1, tuple(raw[n]), None, drafts, run))
    return out


def test_fit_recovers_overconfidence_and_holds_on_other_requests():
    samples = _synthetic(40000, 2.0)
    report = cal.sts_report(samples, WIDTH, percent=30, min_samples=200)
    assert report["samples"]["fit"] + report["samples"]["held_out"] == 40000
    assert report["samples"]["held_out"] > 8000
    assert all(
        1.8 < t < 2.25 for t in report["temperatures"]["likelihood"][:4]
    ), report["temperatures"]
    raw = report["held_out_raw"]
    for objective in ("likelihood", "ece"):
        fitted = report["held_out_fitted"][objective]
        for k in range(4):
            assert fitted[k]["ece"] < raw[k]["ece"] / 2, (objective, raw[k], fitted[k])
            assert fitted[k]["brier"] < raw[k]["brier"]


def test_calibrated_confidence_is_left_alone():
    labels = cal.survival_labels(_synthetic(40000, 1.0, seed=3), WIDTH)
    temperatures = cal.fit_sts_temperatures(*labels)
    assert all(0.9 < t < 1.12 for t in temperatures[:4]), temperatures


def test_confidence_at_the_clip_that_was_rejected_still_fits():
    # A head that says 1 (past the 1 - 1e-6 clip) and is wrong now and then:
    # at the coldest temperatures that scales past what a double tells from
    # 1, where the log of the rejection's chance must not turn into NaN.
    rng = np.random.default_rng(5)
    raw = np.where(
        rng.uniform(size=(4000, WIDTH)) < 0.3,
        1.0,
        rng.uniform(0.3, 0.99, (4000, WIDTH)),
    )
    samples = []
    for n in range(4000):
        run = 0
        while run < WIDTH and rng.uniform() < (
            0.9 if raw[n, run] == 1.0 else raw[n, run]
        ):
            run += 1
        samples.append(cal.Verified(n % 500, 0, 1, tuple(raw[n]), None, WIDTH, run))
    first = {}
    for objective in ("likelihood", "ece"):
        temperatures = cal.fit_sts_temperatures(
            *cal.survival_labels(samples, WIDTH), objective=objective
        )
        assert all(np.isfinite(temperatures)), (objective, temperatures)
        first[objective] = temperatures[0]
    # Overconfident at the clip: the fit warms it, never cools it. One
    # temperature cannot calibrate both the drafts at the clip and the rest,
    # so the survival's calibration error may leave it alone.
    assert first["likelihood"] > 1.0
    assert first["ece"] >= 1.0


def test_a_shortened_verify_only_counts_where_its_outcome_is_known():
    samples = [
        cal.Verified(1, 0, 1, (0.9,) * WIDTH, None, 2, 2),  # censored after 2
        cal.Verified(2, 0, 1, (0.9,) * WIDTH, None, 2, 1),  # rejected at 2
        cal.Verified(3, 0, 1, (0.9,) * WIDTH, None, WIDTH, WIDTH),
    ]
    _, alive, known = cal.survival_labels(samples, WIDTH)
    assert known[0].tolist() == [True, True] + [False] * 5
    assert known[1].all() and alive[1].tolist() == [True] + [False] * 6
    assert known[2].all() and alive[2].all()
    # Too few outcomes to fit on: no temperature is made up.
    for objective in ("likelihood", "ece"):
        assert (
            cal.fit_sts_temperatures(
                *cal.survival_labels(samples, WIDTH), objective=objective
            )
            == [1.0] * WIDTH
        )
    with pytest.raises(ValueError, match="objective"):
        cal.fit_sts_temperatures(*cal.survival_labels(samples, WIDTH), objective="x")


# ----------------------------------------------------------------------------
# step time
# ----------------------------------------------------------------------------


def test_graph_times_read_the_last_calibration_line():
    stale = {"kind": "calibration", "unit": "rows", "samples": [[2, 16, 99.0]]}
    line = {
        "kind": "calibration",
        "unit": "rows",
        "samples": [[2, 2 * q, 10.0 + q] for q in range(1, 9)]
        + [[4, 4 * q, 12.0 + 2 * q] for q in range(1, 9)]
        + [[4, 10, 17.0]],
    }
    times = cal.graph_times([HEADER, stale, line])
    assert times.sizes == [2, 4]
    assert times.row_tiers[4] == [4, 8, 10, 12, 16, 20, 24, 28, 32]
    assert times.padded(1) == 2 and times.padded(3) == 4 and times.padded(5) is None
    assert times.full(2, WIDTH) == 18.0 and times.full(4, WIDTH) == 28.0
    assert cal.graph_times([HEADER]) is None


def _two_request_log(steps=10, step_ms=20.0):
    """Two requests at the full length, the first accepting 3 drafts a step and
    the second none; verdicts a forward late, each step's time a line late."""
    sure = [0.95] * 3 + [0.05] * (WIDTH - 3)
    lines = [HEADER]
    last = steps + 1
    for forward in range(1, last + 2):
        late = forward > 2
        lines.append(
            _forward(
                forward,
                [1, 2],
                [WIDTH + 1] * 2 if 2 <= forward <= last else [1, 1],
                [1, 2] if late else (),
                [3, 0] if late else (),
                verified=2 <= forward <= last,
                step_ms=[[forward - 1, step_ms]] if late else [],
            )
        )
        lines.append(_draft(forward, [1, 2], [sure, [0.05] * WIDTH]))
    return lines


def test_full_length_steps_are_the_steady_ones():
    records = _two_request_log()
    records[3]["prefill"] = [1, 100]  # forward 2
    records[9]["lens"] = [WIDTH + 1, 3]  # forward 5
    steps = cal.full_length_steps(records, WIDTH)
    # 2 has a prefill, 3 follows it, 5 was shortened, 12 verified nothing.
    assert [s.forward for s in steps] == [4, 6, 7, 8, 9, 10, 11]
    assert all(s.ms == 20.0 and len(s.verified) == 2 for s in steps)


def _write_log(path, lines, tail=""):
    path.write_text("\n".join(map(json.dumps, lines)) + "\n" + tail)


def test_capacity_profile_costs_the_recording_that_holds_the_step(tmp_path, capsys):
    """A ragged verify on FULL graphs replays the recording that holds its
    tokens: the startup time of that graph, plus what the full-length steps
    spent besides theirs."""
    lines = [dict(HEADER, max_num_seqs=2)]
    forward = 0
    for sample in _synthetic(3000, 1.5, seed=11):
        req = sample.req_id
        lines.append(_draft(forward + 1, [req], [list(sample.confidence)]))
        lines.append(_forward(forward + 1, [req], [1], verified=False))
        lines.append(
            _forward(forward + 2, [req], [WIDTH + 1], step_ms=[[forward + 2, 30.0]])
        )
        lines.append(
            _forward(forward + 3, [req], [1], [req], [sample.accepted], verified=False)
        )
        forward += 3
    confidence_log = tmp_path / "full.jsonl"
    _write_log(confidence_log, lines)

    def graph(size, q):
        return 2.0 * size + q

    samples = [[s, s * q, graph(s, q)] for s in (1, 2) for q in range(1, WIDTH + 2)]
    calibration_log = tmp_path / "startup.jsonl"
    _write_log(
        calibration_log,
        [
            dict(HEADER, max_num_seqs=2),
            {"kind": "calibration", "unit": "rows", "samples": samples},
        ],
    )

    out = tmp_path / "profile.json"
    arguments = [
        "--confidence-log", str(confidence_log),
        "--calibration", str(calibration_log),
        "--out", str(out),
    ]  # fmt: skip
    assert cal.main(["capacity-profile", *arguments]) == 0
    profile = json.loads(out.read_text())
    # One request's full-length step took 30 ms on a graph of 2 + 8; two
    # requests never ran, and take the same.
    assert profile["measured"]["base_ms_by_size"] == {"1": 20.0, "2": 20.0}
    # 3000 drafts pin the first position's temperature; the later ones, fitted
    # on the survival's calibration error, swing on so few.
    assert 1.25 < profile["sts_temperatures"][0] < 1.8
    by_requests = profile["sps_by_requests"]
    ms = {(r, b): 1000.0 / by_requests[r][b] for r in (1, 2) for b in (1, 2, 3, 5, 16)}
    assert ms[(1, 1)] == pytest.approx(20 + graph(1, 1), rel=1e-3)
    assert ms[(1, 5)] == pytest.approx(20 + graph(1, 5), rel=1e-3)
    assert ms[(2, 2)] == pytest.approx(20 + graph(2, 1), rel=1e-3)
    # One of two requests forwarding two tokens is off the single-token path.
    assert ms[(2, 3)] == pytest.approx(20 + graph(2, 2), rel=1e-3)
    assert ms[(2, 16)] == pytest.approx(20 + graph(2, 8), rel=1e-3)
    validate_calibration(
        profile, HEADER["identity"], width=WIDTH, max_batch=2, monotone=False
    )
    short = dict(profile, sps_by_requests=by_requests[:2])
    with pytest.raises(ValueError, match="incomplete"):
        validate_calibration(
            short, HEADER["identity"], width=WIDTH, max_batch=2, monotone=False
        )

    capsys.readouterr()
    assert cal.main(["report", str(confidence_log)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["verified_drafts"] == 3000
    assert report["verified_by_next_forward"] == 3000
    assert set(report["sts"]["temperatures"]) == {"likelihood", "ece"}
