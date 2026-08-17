"""CPU self-test for p8diag/ff_s1end.py — no GPU, no checkpoint.

The tool carries the curriculum arm's PRIMARY decision rule
(task_designs.md §A4C.1), so what has to be pinned is not a number but
a PROPERTY: the three bands partition every (LEVEL, RISE) a run can
produce, with no gap and no overlap. That is the defect the vg3 FF
verifier found in the filed clause 5/6 pair, and a regression here would
re-open it silently.

  PYTHONPATH=. python p8diag/test_ff_s1end.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from p7.data_tasks import FF_S1_END                           # noqa: E402
from p8diag.ff_s1end import (BASE_IT, BOUND_PINNED, MARGIN,   # noqa: E402
                             QB_PINNED, WINDOW_PINNED, classify,
                             envelopes, read_row, terminal_signature)

LO, HI = round(QB_PINNED + MARGIN, 2), round(BOUND_PINNED + MARGIN, 2)


def test_envelopes_match_the_committed_table():
    """The bars are DERIVED from the frozen generator, then asserted —
    ff_verifier_fixpass.txt PART B is the committed table."""
    qb, bound, window = envelopes()
    assert qb == QB_PINNED, (qb, QB_PINNED)
    assert bound == BOUND_PINNED, (bound, BOUND_PINNED)
    assert window == WINDOW_PINNED, (window, WINDOW_PINNED)
    assert (LO, HI) == (0.28, 0.92), (LO, HI)
    print(f"envelopes OK: QB {qb:.7f} -> F0 bar {LO}, bounded lookback "
          f"ceiling {bound:.7f} -> F1/F2 bar {HI}")


def test_the_disclosed_window_ceiling_is_above_the_bar():
    """§A4C2.1, pinned so it cannot be quietly forgotten: the F1/F2 bar
    clears the w-COMMAND lookback family and does NOT clear the
    positional-window family on the same cell. This test asserts the
    DEFECT, not its absence — the disclosure is the shipped state, and a
    later round that closes it has to delete this test on purpose."""
    _, bound, window = envelopes()
    assert bound < HI < window, (bound, HI, window)
    assert round(window + MARGIN, 2) > 1.0, window
    print(f"disclosure OK: lookback ceiling {bound:.4f} < bar {HI} < "
          f"window ceiling {window:.4f}; window+m = "
          f"{round(window + MARGIN, 2)} > 1.0, so no F2 band exists at "
          f"the window family's ceiling + margin (§A4C2.1)")


def test_terminal_signatures_are_an_exhaustive_partition():
    """§A4C2.3: clause 7's two named signatures are boxes on
    (value-EM, unset-EM) and everything else is UNCLASSIFIED, which
    licenses nothing. Every pair on a fine grid gets exactly one label,
    and the two verifier examples that were readable BOTH ways are now
    readable neither way."""
    seen, n = set(), 0
    for i in range(0, 101):
        for j in range(0, 101):
            k = terminal_signature(i / 100, j / 100)
            assert k in ("EE", "RECENCY", "UNCLASSIFIED"), k
            seen.add(k)
            n += 1
    assert seen == {"EE", "RECENCY", "UNCLASSIFIED"}, seen
    # the anchors of §A4.4's state table land where the clause says
    assert terminal_signature(1.0000, 0.0000) == "EE"      # copy circuit
    assert terminal_signature(0.4576, 0.0000) == "UNCLASSIFIED"  # S1 law
    assert terminal_signature(0.1751, 0.5696) == "RECENCY"  # last-written
    assert terminal_signature(0.0000, 1.0000) == "UNCLASSIFIED"  # basin
    assert terminal_signature(1.0000, 1.0000) == "UNCLASSIFIED"  # oracle
    # every bounded-window reader sits at unset-EM 1.0000 -> never EE
    assert terminal_signature(0.8757, 1.0000) == "UNCLASSIFIED"  # x256
    assert terminal_signature(0.8644, 1.0000) == "UNCLASSIFIED"  # w8
    # the verifier's two "reader's choice" pairs
    assert terminal_signature(0.70, 0.40) == "UNCLASSIFIED"
    assert terminal_signature(0.80, 0.80) == "UNCLASSIFIED"
    assert terminal_signature(None, None) == "UNCLASSIFIED"
    print(f"terminal signatures OK: {n} (value, unset) points, exactly "
          f"one label each, both named boxes reachable, and the five "
          f"§A4.4 anchors land as filed")


def test_bands_partition_the_plane():
    """Every (LEVEL, RISE) lands in exactly one band. Swept on a fine
    grid that straddles both bars from both sides."""
    seen = set()
    n = 0
    for i in range(0, 1001):
        level = i / 1000
        for rise in (-0.5, -0.001, 0.0, MARGIN - 1e-9, MARGIN,
                     MARGIN + 1e-9, 0.5, 1.0):
            k = classify(level, rise, LO, HI)
            assert k in ("F0", "F1", "F2"), k
            seen.add(k)
            n += 1
    assert seen == {"F0", "F1", "F2"}, seen
    # the boundaries are where the correction says they are
    assert classify(LO, 0.0, LO, HI) == "F0"
    assert classify(LO + 1e-9, 0.0, LO, HI) == "F1"
    assert classify(LO, MARGIN, LO, HI) == "F1"      # flat but rising
    assert classify(HI, 0.0, LO, HI) == "F1"
    assert classify(HI + 1e-9, 0.0, LO, HI) == "F2"
    assert classify(0.0, 1.0, LO, HI) == "F1"        # rise wins at 0
    print(f"partition OK: {n} (level, rise) points, all three bands "
          f"reachable, boundaries at {LO} / {HI} as filed")


def _row(path, tag, s1_at_end, s1_base, gate_ff=0.3086, pass_at=None):
    recs = [{"header": 1, "tag": tag, "args": {"recipe": "ffcur"}}]
    for it in range(500, 48001, 500):
        v = s1_base if it <= BASE_IT else s1_at_end
        r = {"it": it, "loss": 1.0, "gate_ff": gate_ff,
             "gate_ff_value": 0.0, "gate_ff_unset": 1.0,
             "gate_ff_s1": v}
        if pass_at is not None and it >= pass_at:
            r["gate_ff"] = 0.95
        recs.append(r)
    with open(path, "w") as f:
        f.write("\n".join(json.dumps(r) for r in recs) + "\n")
    return path


def test_read_row_on_synthetic_logs():
    """LEVEL is the S1-end record, RISE is measured against the EARLY
    MAXIMUM, and a criterion pass before S1-end is flagged rather than
    classified (the §A4C.1 anomaly case)."""
    with tempfile.TemporaryDirectory() as d:
        cases = [("flat", 0.17, 0.17, None, "F0"),
                 ("flat-but-rising", 0.27, 0.05, None, "F1"),
                 ("forming", 0.55, 0.20, None, "F1"),
                 ("formed", 0.98, 0.20, None, "F2"),
                 ("at-F0-bar", LO, LO, None, "F0"),
                 ("at-F1F2-bar", HI, 0.10, None, "F1")]
        for tag, end, base, pat, want in cases:
            p = _row(os.path.join(d, f"{tag}.jsonl"), tag, end, base,
                     pass_at=pat)
            r = read_row(p, FF_S1_END)
            assert r["it"] == FF_S1_END, r["it"]
            assert abs(r["level"] - end) < 1e-12, r
            assert abs(r["rise"] - (end - base)) < 1e-12, r
            assert not r["passed_before"], tag
            got = classify(r["level"], r["rise"], LO, HI)
            assert got == want, (tag, got, want)
        p = _row(os.path.join(d, "pass.jsonl"), "pass", 0.18, 0.18,
                 pass_at=8000)
        r = read_row(p, FF_S1_END)
        # a pass that STARTS before S1-end also persists past it, so both
        # flags are set; §A4C2.2 gives `passed_before` precedence (the
        # anomaly re-score comes first, since the instrument is suspect)
        assert r["passed_before"] and r["passed_after"], r
        # a pass AFTER S1-end is not the anomaly case — but §A4C2.2 says
        # it is not silently F0 either
        p = _row(os.path.join(d, "late.jsonl"), "late", 0.18, 0.18,
                 pass_at=30000)
        r = read_row(p, FF_S1_END)
        assert not r["passed_before"] and r["passed_after"], r
        assert classify(r["level"], r["rise"], LO, HI) == "F0", r
        print("read_row OK: 6 classification cases, early-max RISE, and "
              "the pre-S1-end criterion pass flagged separately from "
              "the post-S1-end one")


def test_the_late_pass_cell_is_not_read_as_F0():
    """§A4C2.2's major finding, on the shipped tool: a row that is F0 at
    S1-end and fires the criterion at it=30000 was printed as
    'ARM CLASSIFICATION: F0 -> the curriculum lever CLOSES' while
    A4.7 clause 8 would certify the same row as the FF recipe. It must
    now come out PASS-LATE, with the F0 band demoted to mechanism
    evidence."""
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        p = _row(os.path.join(d, "latepass.jsonl"), "ff_cur_s0",
                 0.18, 0.18, pass_at=30000)
        out = subprocess.run(
            [sys.executable, os.path.join(ROOT, "p8diag", "ff_s1end.py"),
             p], capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": ROOT})
        assert out.returncode == 0, out.stderr
        assert "ARM CLASSIFICATION" in out.stdout
        arm = [x for x in out.stdout.splitlines()
               if x.startswith("ARM CLASSIFICATION")][0]
        assert "PASS-LATE" in arm, arm
        assert "the curriculum lever CLOSES" not in out.stdout, out.stdout
        assert "MECHANISM evidence only" in out.stdout
        assert "VOIDED for this row" in out.stdout
        print("late-pass OK: the F0-at-S1-end / criterion-at-30000 row "
              "is PASS-LATE, not 'the lever closes'")


def test_no_early_baseline_is_a_refusal_not_a_crash():
    """§A4C2.4: a gate cadence with no record at or before it=4000
    leaves RISE with no early maximum. The pre-stated behaviour is the
    refusal, not `ValueError: max() iterable argument is empty`."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "cadence5k.jsonl")
        with open(p, "w") as f:
            f.write(json.dumps({"header": 1, "tag": "ff_cur_s0",
                                "args": {"recipe": "ffcur"}}) + "\n")
            for it in range(5000, 48001, 5000):
                f.write(json.dumps({"it": it, "gate_ff": 0.31,
                                    "gate_ff_value": 0.0,
                                    "gate_ff_unset": 1.0,
                                    "gate_ff_s1": 0.40}) + "\n")
        try:
            read_row(p, FF_S1_END)
        except SystemExit as e:
            assert "no gate_ff_s1 record at or before it=4000" in str(e), e
            assert "re-run" in str(e), e
            print("refusal OK: the cadence-differs case refuses on the "
                  "RISE baseline instead of raising ValueError")
            return
        except ValueError as e:                        # pragma: no cover
            raise AssertionError(f"regressed to an uncaught crash: {e}")
    raise AssertionError("a row with no early baseline was accepted")


def test_the_no_bar_pilot_is_excluded_from_the_arm_class():
    """§A4C.1 excludes `vg3ff_cur_bdh_pilot` from the arm class; the
    tool took the max over whatever it was given. A pilot at F2 beside
    a gptrope row at F0 must leave the arm class F0."""
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        a = _row(os.path.join(d, "s0.jsonl"), "ff_cur_s0", 0.18, 0.18)
        b = _row(os.path.join(d, "pil.jsonl"), "ff_cur_bdh_pilot",
                 0.98, 0.20)
        out = subprocess.run(
            [sys.executable, os.path.join(ROOT, "p8diag", "ff_s1end.py"),
             a, b], capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": ROOT})
        assert out.returncode == 0, out.stderr
        arm = [x for x in out.stdout.splitlines()
               if x.startswith("ARM CLASSIFICATION")][0]
        assert "F0   [F0]" in arm, arm
        assert "pilot, excluded: F2" in arm, arm
        assert "EXCLUDED from the arm class" in out.stdout
        print("pilot OK: an F2 bdh pilot does not raise an F0 arm class")


def test_non_ffcur_row_is_refused():
    """A row without gate_ff_s1 is not an ffcur row: the tool must
    refuse rather than classify something else."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ffmix.jsonl")
        with open(p, "w") as f:
            f.write(json.dumps({"header": 1, "tag": "e90",
                                "args": {"recipe": "ffmix90"}}) + "\n")
            for it in range(500, 2001, 500):
                f.write(json.dumps({"it": it, "gate_ff": 0.3086}) + "\n")
        try:
            read_row(p, FF_S1_END)
        except SystemExit as e:
            assert "no gate_ff_s1" in str(e), e
            print("refusal OK: a non-ffcur row cannot be classified")
            return
    raise AssertionError("a non-ffcur row was accepted")


if __name__ == "__main__":
    test_envelopes_match_the_committed_table()
    test_the_disclosed_window_ceiling_is_above_the_bar()
    test_terminal_signatures_are_an_exhaustive_partition()
    test_bands_partition_the_plane()
    test_read_row_on_synthetic_logs()
    test_the_late_pass_cell_is_not_read_as_F0()
    test_no_early_baseline_is_a_refusal_not_a_crash()
    test_the_no_bar_pilot_is_excluded_from_the_arm_class()
    test_non_ffcur_row_is_refused()
    print("ALL FF-S1END TESTS PASS")
