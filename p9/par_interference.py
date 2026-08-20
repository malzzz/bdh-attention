"""PAR interference — what goes DOWN when a new parity case comes up.

The pivot the coordinator called for after the pre-exposure result:

  "The arms do not differ in acquiring the newly exposed parity case.
   They differ in preserving the previously acquired parity case while
   acquiring the new one."

Both architectures acquire whichever cell the curriculum newly exposes,
essentially instantly (12/12 within one gate at the k_hi=8 transition).
So the discriminating variable is not reachability. It is **coexistence**:
does acquiring k_new displace k_old?

This measures that directly, from committed per-gate logs, at zero GPU
cost. `par_stage_v1` ramps the window top, and `train.py` logs
gate_par_k{3,4,7,8} (plus 15,16 at k_hi=16) at every gate, so every
curriculum transition already has a before/after pair on disk.

  k_hi=8  transitions: top 5->6 @8500, 6->7 @12000, 7->8 @16500
  k_hi=16 transitions: eleven, 5->6 @7000 through 15->16 @17500

Per transition where a LOGGED cell enters the window:
  S(t)       SIMULTANEOUS COMPETENCE: min over every in-range logged cell
             at gate t. This is the statistic that discriminates, and it
             is strictly STRONGER than the criterion at k_hi=16, where
             gate_par reads only {7,8,15,16} while S also requires {3,4}.
  new_gain   change on the entering cell across the transition
  old_delta  change on each cell already in range
  S_before   min over in-range cells before   (simultaneous competence)
  S_after    min over in-range cells after
  displaced  an in-range cell that was >=0.9 before and <0.9 after
  recovered  a displaced cell that later returns to >=0.9

EXPLORATORY. This is re-analysis of committed rows, designed after seeing
the pre-exposure result. It is not pre-registered, it re-scores no
confirmatory claim, and its statistics are descriptive.

Run: PYTHONPATH=. python p9/par_interference.py
"""
import glob
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAR = 0.9

CELLS = {
    ("gptrope", 16): [f"par_curr_s{i}" for i in range(6)],
    ("gptrope", 8): [f"par_shrink_s{i}" for i in range(6)],
    ("bdh", 16): ["par_curr_bdh_pilot"] + [f"par_curr_bdh_s{i}" for i in (1, 2, 3)]
                 + [f"par_basin_bdh16_s{i}" for i in (4, 5)],
    ("bdh", 8): [f"par_shrink_bdh_s{i}" for i in (0, 1)]
                + [f"par_basin_bdh8_s{i}" for i in (2, 3, 4, 5)],
}


def load(tag):
    fs = (glob.glob(os.path.join(ROOT, f"results/p8/{tag}.*.jsonl"))
          + glob.glob(os.path.join(ROOT, f"results/p9/{tag}.*.jsonl")))
    if not fs:
        return None
    g = [json.loads(l) for l in open(fs[0])]
    return [r for r in g if r.get("it") is not None]


def logged_cells(r):
    return sorted(int(k.split("k")[-1]) for k in r if k.startswith("gate_par_k"))


def analyse(rows):
    ks = logged_cells(rows[0])
    out = []
    for i in range(1, len(rows)):
        a, b = rows[i - 1], rows[i]
        hi_a, hi_b = a["par_stage"][1], b["par_stage"][1]
        if hi_b <= hi_a:
            continue                       # not a transition
        entering = [k for k in ks if hi_a < k <= hi_b]
        in_before = [k for k in ks if k <= hi_a]
        if not in_before:
            continue                       # nothing to displace yet
        rec = {"it": b["it"], "top": [hi_a, hi_b], "entering": entering,
               "in_before": in_before,
               "S_before": min(a[f"gate_par_k{k}"] for k in in_before),
               "S_after": min(b[f"gate_par_k{k}"] for k in in_before),
               "old_delta": {k: b[f"gate_par_k{k}"] - a[f"gate_par_k{k}"]
                             for k in in_before},
               "new_gain": {k: b[f"gate_par_k{k}"] - a[f"gate_par_k{k}"]
                            for k in entering}}
        rec["displaced"] = [k for k in in_before
                            if a[f"gate_par_k{k}"] >= BAR
                            and b[f"gate_par_k{k}"] < BAR]
        # recovery: does a displaced cell return to >= BAR later?
        rec["recovered"] = [k for k in rec["displaced"]
                            if any(r[f"gate_par_k{k}"] >= BAR
                                   for r in rows[i + 1:])]
        out.append(rec)
    return out


def main():
    # D6: numbers the document quotes must exist in an artifact, filled from
    # the same values that are printed so the two cannot drift.
    ART = {"experiment": "PAR interference / simultaneous competence",
           "bar": BAR, "ramp_max_it": 18000,
           "simultaneous_competence": {}, "conditional_interference": {}}
    print("PAR INTERFERENCE / SIMULTANEOUS COMPETENCE")
    print("Exploratory re-analysis of committed rows. No GPU.\n")

    # ---- 1. simultaneous competence over all gates
    print("1. SIMULTANEOUS COMPETENCE — every in-range logged cell >= 0.9 at")
    print("   the same gate. Ramp phase is it <= 18000.\n")
    print(f"{'cell':14s} {'ramp gates':>11s} {'S>=0.9 ramp':>14s} "
          f"{'all gates':>10s} {'S>=0.9 overall':>16s}")
    print("-" * 70)
    for cell in [("gptrope", 16), ("bdh", 16), ("gptrope", 8), ("bdh", 8)]:
        rg = rs = ag = asum = 0
        for t in CELLS[cell]:
            rr = load(t)
            if not rr:
                continue
            ks = logged_cells(rr[0])
            for r in rr:
                inb = [k for k in ks if k <= r["par_stage"][1]]
                if not inb:
                    continue
                sv = min(r[f"gate_par_k{k}"] for k in inb)
                ag += 1
                asum += sv >= BAR
                if r["it"] <= 18000:
                    rg += 1
                    rs += sv >= BAR
        ART["simultaneous_competence"][f"{cell[0]}_k{cell[1]}"] = {
            "ramp_gates": rg, "ramp_simultaneous": rs,
            "all_gates": ag, "all_simultaneous": asum,
            "ramp_rate": rs / max(rg, 1), "overall_rate": asum / max(ag, 1)}
        print(f"{cell[0]+'/k'+str(cell[1]):14s} {rg:11d} "
              f"{str(rs)+' ('+str(round(100*rs/max(rg,1)))+'%)':>14s} "
              f"{ag:10d} {str(asum)+' ('+str(round(100*asum/max(ag,1)))+'%)':>16s}")

    # ---- 2. the conditional interference rate
    print("\n2. CONDITIONAL INTERFERENCE — given the row held ALL in-range")
    print("   cells before a curriculum transition, did it still hold them")
    print("   at the first gate after?\n")
    print(f"{'cell':14s} {'had all before':>15s} {'kept all after':>15s} {'rate':>7s}")
    print("-" * 56)
    for cell in [("gptrope", 16), ("bdh", 16), ("gptrope", 8), ("bdh", 8)]:
        had = kept = 0
        for t in CELLS[cell]:
            rr = load(t)
            if not rr:
                continue
            for x in analyse(rr):
                if x["S_before"] >= BAR:
                    had += 1
                    kept += x["S_after"] >= BAR
        ART["conditional_interference"][f"{cell[0]}_k{cell[1]}"] = {
            "had_all_before": had, "kept_all_after": kept,
            "rate": (kept / had) if had else None}
        rate = f"{kept/had:.3f}" if had else "n/a"
        print(f"{cell[0]+'/k'+str(cell[1]):14s} {had:15d} {kept:15d} {rate:>7s}")
    print("\n   NOTE: where 'had all before' is 0 the interference question")
    print("   CANNOT BE ASKED — the arm never reaches the precondition. That")
    print("   is itself the finding, not a missing measurement.")
    out = os.path.join(ROOT, "results/p9/par_interference.json")
    with open(out, "w") as f:
        json.dump(ART, f, indent=1, default=float)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
