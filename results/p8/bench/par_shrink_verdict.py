"""PAR shrink-the-task verdict scorer — written BEFORE the wave landed.

Committed while 4 of 8 rows were still running, so the reading is
computed rather than composed. It implements the reading rule frozen in
`results/p8/prereg/par_shrink.md` §4 mechanically, the way
`par_reading_order_check.py` and `p8e2/analyze.py::reading_order` do for
their families: the first matching branch is the verdict, and no branch
may be added after the data are seen.

Frozen rule, restated exactly as §4 has it:

  Report x/6 control first passages, against par_curr_s0..s5 = 0/6 at
  k_hi = 16.

  * If >= 1/6 controls pass  -> R4(i)'s hypothesis is CONFIRMED: PAR at
    body 384 with k_hi = 16 was miscalibrated for ~30M, and the
    3/4-vs-0/6 contrast is AT LEAST IN PART a range-calibration artifact
    rather than an architecture contrast. §A9.3's licensed sentence must
    be restated to say so, and a sixth over-reach joins §A8.5's five.
  * If 0/6 -> the shrink-the-task axis is SPENT. PAR's pre-registered
    remedy set is then genuinely exhausted (what Amendment 8 §A8.6
    claimed and Amendment 9 withdrew), and the clause "and a third
    (R4(i)'s shrink-the-task axis) is named by the pre-registration and
    has not been run" closes. The comparative claim KEEPS its §A6.4
    provenance clause regardless.
  * Neither outcome licenses a reverse claim: the 2 BDH rows are
    task-validity rows by construction, score no criterion, and enter no
    comparative statistic.
  * Censoring: a row that does not REACH 48000 is reported as censored
    with its last gate and is NOT scored as a failure (the U-family
    lesson). Note the trainer writes censored=True for any row that hits
    the cap without passing; that is right-censoring of a waiting time,
    not the "did not reach the cap" case §4 excludes. Both are reported
    separately here so the distinction cannot be lost.

Run: PYTHONPATH=. python results/p8/bench/par_shrink_verdict.py
"""
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
CAP = 48000
CONTROLS = [f"par_shrink_s{i}" for i in range(6)]
BDH = [f"par_shrink_bdh_s{i}" for i in range(2)]
# the k_hi=16 control denominator this wave is compared against
BASELINE = [f"par_curr_s{i}" for i in range(6)]


def load(tag):
    fs = glob.glob(os.path.join(ROOT, f"results/p8/{tag}.*.jsonl"))
    if not fs:
        return None
    rows = []
    for f in sorted(fs):
        rows += [json.loads(l) for l in open(f)]
    gates = [r for r in rows if r.get("it") is not None]
    log = os.path.join(ROOT, f"results/p8/{tag}.log")
    met, done, censored, done_it = None, False, None, None
    if os.path.exists(log):
        txt = open(log, errors="replace").read()
        m = re.search(r"criterion met at (\d+)", txt)
        met = int(m.group(1)) if m else None
        d = re.findall(r"^done tag=\S+ it=(\d+) censored=(\w+)", txt, re.M)
        if d:
            done = True
            done_it = int(d[-1][0])
            censored = d[-1][1] == "True"
    return {"tag": tag, "gates": gates, "criterion_it": met,
            "done": done, "censored": censored, "done_it": done_it,
            "last_it": gates[-1]["it"] if gates else None}


def cells(r):
    return {k: r.get(f"gate_par_k{k}") for k in (3, 4, 7, 8, 15, 16)}


def constant_parity(r):
    """The degenerate readout par_gate_ks exists to cap at min-EM 0."""
    c = cells(r)
    ev = [c[k] for k in (4, 8, 16) if c[k] is not None]
    od = [c[k] for k in (3, 7, 15) if c[k] is not None]
    if not ev or not od:
        return None
    if min(ev) > 0.95 and max(od) < 0.05:
        return "constant-even"
    if min(od) > 0.95 and max(ev) < 0.05:
        return "constant-odd"
    return None


def main():
    print("PAR SHRINK-THE-TASK — verdict, computed from the frozen §4 rule\n")
    rows = {t: load(t) for t in CONTROLS + BDH}
    missing = [t for t, v in rows.items() if v is None or not v["done"]]
    if missing:
        print(f"INCOMPLETE — still running or absent: {', '.join(sorted(missing))}")
        print("The verdict is not scored until every row is done.\n")

    def table(tags, label):
        print(f"--- {label}")
        print(f"{'row':22s} {'last it':>8s} {'pass':>5s} {'at':>6s} "
              f"{'reached cap':>12s} {'terminal readout':>18s}")
        n_pass = 0
        for t in tags:
            v = rows.get(t)
            if v is None:
                print(f"{t:22s} {'ABSENT':>8s}")
                continue
            g = v["gates"][-1] if v["gates"] else {}
            cp = constant_parity(g) or "mixed/other"
            passed = v["criterion_it"] is not None
            n_pass += passed
            if passed:
                reach = "n/a — passed"
            elif (v["done_it"] or 0) >= CAP:
                reach = "yes"
            else:
                reach = "NO — CENSORED"
            print(f"{t:22s} {str(v['done_it'] or v['last_it']):>8s} "
                  f"{'YES' if passed else 'no':>5s} "
                  f"{str(v['criterion_it'] or '-'):>6s} {reach:>12s} "
                  f"{cp:>18s}")
        return n_pass

    n_ctl = table(CONTROLS, "CONTROLS (gating; the lever)")
    print()
    n_bdh = table(BDH, "BDH (NON-GATING task-validity control; scores no criterion)")

    done_ctl = [t for t in CONTROLS if rows.get(t) and rows[t]["done"]]
    short = [t for t in done_ctl if (rows[t]["done_it"] or 0) < CAP
             and rows[t]["criterion_it"] is None]
    print(f"\ncontrol first passages: {n_ctl}/{len(done_ctl)} scored"
          f" ({len(CONTROLS)} planned)")
    if short:
        print(f"NOT scored as failures (did not reach the cap): {short}")
    print(f"baseline for comparison: 0/6 at k_hi=16 (par_curr_s0..s5)")
    print(f"BDH task-validity rows passing: {n_bdh}/{len(BDH)}"
          f"  [reported, not scored]")

    if missing:
        print("\nVERDICT: WITHHELD — wave incomplete.")
        return 0

    print("\n" + "=" * 70)
    if n_ctl >= 1:
        print("VERDICT: R4(i) CONFIRMED — the task was miscalibrated at k_hi=16.")
        print("  The 3/4-vs-0/6 contrast at k_hi=16 is AT LEAST IN PART a")
        print("  range-calibration artifact rather than an architecture")
        print("  contrast. §A9.3's licensed sentence must be restated, and a")
        print("  sixth over-reach joins §A8.5's five.")
    else:
        print("VERDICT: SHRINK-THE-TASK AXIS SPENT — 0/6 controls pass.")
        print("  PAR's pre-registered remedy set is now genuinely exhausted;")
        print("  the 'a third lever is named and unrun' clause closes.")
        print("  The comparative claim KEEPS its §A6.4 provenance clause: a")
        print("  BDH-derived curriculum is not made neutral by exhausting")
        print("  the remedy set.")
    print("  Neither outcome licenses a reverse claim; the BDH rows are")
    print("  task-validity rows and enter no comparative statistic.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
