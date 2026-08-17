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
                             QB_PINNED, classify, envelopes,
                             read_row)

LO, HI = round(QB_PINNED + MARGIN, 2), round(BOUND_PINNED + MARGIN, 2)


def test_envelopes_match_the_committed_table():
    """The bars are DERIVED from the frozen generator, then asserted —
    ff_verifier_fixpass.txt PART B is the committed table."""
    qb, bound = envelopes()
    assert qb == QB_PINNED, (qb, QB_PINNED)
    assert bound == BOUND_PINNED, (bound, BOUND_PINNED)
    assert (LO, HI) == (0.28, 0.92), (LO, HI)
    print(f"envelopes OK: QB {qb:.7f} -> F0 bar {LO}, bounded ceiling "
          f"{bound:.7f} -> F1/F2 bar {HI}")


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
        assert read_row(p, FF_S1_END)["passed_before"]
        # a pass AFTER S1-end is not the anomaly case
        p = _row(os.path.join(d, "late.jsonl"), "late", 0.18, 0.18,
                 pass_at=30000)
        assert not read_row(p, FF_S1_END)["passed_before"]
        print("read_row OK: 6 classification cases, early-max RISE, and "
              "the pre-S1-end criterion pass flagged (late pass is not)")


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
    test_bands_partition_the_plane()
    test_read_row_on_synthetic_logs()
    test_non_ffcur_row_is_refused()
    print("ALL FF-S1END TESTS PASS")
