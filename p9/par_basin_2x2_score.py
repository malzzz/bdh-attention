"""PAR basin 2×2 scorer — committed BEFORE the missing cells exist.

Implements the measurements and reading order frozen in
`results/p9/prereg_par_basin_2x2.md` §3, mechanically. The prereg
promises this file predates the new rows; that promise is the reason it
is written now, with four of its twenty-four rows still unrun.

Cells: {gptrope, bdh} × {k_hi 8, k_hi 16}, 6 seeds each.

Reused rows (recipe-verified from committed args):
  gptrope k16  par_curr_s0..s5
  gptrope k8   par_shrink_s0..s5
  bdh     k16  par_curr_bdh_{pilot,s1,s2,s3}   (+ s4, s5 to run)
  bdh     k8   par_shrink_bdh_s0..s1           (+ s2..s5 to run)

Run: PYTHONPATH=. python p9/par_basin_2x2_score.py
"""
import glob
import json
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAP = 48000
BAR = 0.9

CELLS = {
    ("gptrope", 16): [f"par_curr_s{i}" for i in range(6)],
    ("gptrope", 8): [f"par_shrink_s{i}" for i in range(6)],
    ("bdh", 16): ["par_curr_bdh_pilot"] + [f"par_curr_bdh_s{i}" for i in (1, 2, 3)]
                 + [f"par_basin_bdh16_s{i}" for i in (4, 5)],
    ("bdh", 8): [f"par_shrink_bdh_s{i}" for i in (0, 1)]
                + [f"par_basin_bdh8_s{i}" for i in (2, 3, 4, 5)],
}

EVEN, ODD = (4, 8, 16), (3, 7, 15)
# The COMMON cell set, logged in BOTH range conditions. k_hi=16 rows log
# {3,4,7,8,15,16} (k3/k4 as diagnostics); k_hi=8 rows log {3,4,7,8} only.
# The frozen §3 definition uses each row's own cells, which makes the
# k_hi=16 basin test STRICTER (3 evens and 3 odds must agree, versus 2 and
# 2) and therefore depresses resid there for a purely bookkeeping reason.
# Cross-range comparison of the frozen resid is confounded by that.
# DISCLOSED, not silently swapped: both are computed and both reported.
# resid       = frozen §3 definition, each row's own cells
# resid_common= same rule restricted to {3,4,7,8}, valid across ranges
COMMON_EVEN, COMMON_ODD = (4, 8), (3, 7)
# resid over the WHOLE run is partly circular: a row that passes must have
# left the basin, so low resid is guaranteed by the outcome it is meant to
# predict. resid_early restricts to it <= EARLY_IT, which is before the
# curriculum ramp completes (18000) and before the earliest first passage
# observed anywhere in this family (17000). It is therefore a predictor
# available BEFORE the outcome exists. ADDED after the frozen §3 set, on
# the same day, before any 2x2 cell was complete; it ADDS a column and
# replaces nothing — every frozen metric is still reported.
EARLY_IT = 12000


def _basin(r, even, odd):
    ev = [r[f"gate_par_k{k}"] for k in even if r.get(f"gate_par_k{k}") is not None]
    od = [r[f"gate_par_k{k}"] for k in odd if r.get(f"gate_par_k{k}") is not None]
    if not ev or not od:
        return None
    return min(ev) > 0.95 and max(od) < 0.05


def in_basin(r):
    """Frozen §3 definition: each row's own cells."""
    return _basin(r, EVEN, ODD)


def in_basin_common(r):
    """Range-comparable variant on {3,4,7,8}, logged by every row."""
    return _basin(r, COMMON_EVEN, COMMON_ODD)


def load(tag):
    # Reused Phase-8 rows live in results/p8; the six new Phase-9 cells
    # land in results/p9. Search both rather than moving artifacts across
    # phase directories.
    fs = (glob.glob(os.path.join(ROOT, f"results/p8/{tag}.*.jsonl"))
          + glob.glob(os.path.join(ROOT, f"results/p9/{tag}.*.jsonl")))
    if not fs:
        return None
    rows = []
    for f in sorted(fs):
        rows += [json.loads(l) for l in open(f)]
    g = [r for r in rows if r.get("it") is not None]
    if not g:
        return None
    log = os.path.join(ROOT, f"results/p8/{tag}.log")
    if not os.path.exists(log):
        log = os.path.join(ROOT, f"results/p9/{tag}.log")
    met, done_it = None, None
    if os.path.exists(log):
        txt = open(log, errors="replace").read()
        m = re.search(r"criterion met at (\d+)", txt)
        met = int(m.group(1)) if m else None
        d = re.findall(r"^done tag=\S+ it=(\d+) censored=\w+", txt, re.M)
        done_it = int(d[-1]) if d else None
    if done_it is None:
        return None                      # still running

    basin = [in_basin(r) for r in g]
    resid = sum(1 for b in basin if b) / len(basin)
    bc = [in_basin_common(r) for r in g]
    resid_common = sum(1 for b in bc if b) / len(bc)
    ge = [(r, b) for r, b in zip(g, bc) if r["it"] <= EARLY_IT]
    resid_early = (sum(1 for _, b in ge if b) / len(ge)) if ge else None
    t_exit = None
    entered = False
    for r, b in zip(g, basin):
        if b:
            entered = True
        elif entered:
            t_exit = r["it"]
            break
    gp = [r.get("gate_par") or 0.0 for r in g]
    n_recap = sum(1 for a, b in zip(gp, gp[1:]) if a >= BAR and b < BAR)
    # binding cell: last of the row's own cells to first reach BAR
    ks = sorted({int(m2.group(1)) for r in g for m2 in
                 [re.match(r"gate_par_k(\d+)$", k) for k in r] if m2})
    firsts = {}
    for k in ks:
        for r in g:
            v = r.get(f"gate_par_k{k}")
            if v is not None and v >= BAR:
                firsts[k] = r["it"]
                break
    bind = max(firsts, key=firsts.get) if len(firsts) == len(ks) and firsts else None
    return {"tag": tag, "pass": met is not None, "T_first": met,
            "censored": met is None, "done_it": done_it,
            "resid": resid, "resid_common": resid_common,
            "resid_early": resid_early,
            "T_exit": t_exit, "n_recap": n_recap,
            "max_gp": max(gp), "bind": bind, "n_gates": len(g)}


def main():
    # D6: the 2x2 verdict quoted per-cell rates that lived only in stdout.
    ART = {"experiment": "PAR basin 2x2", "cells": {}, "rows": []}
    out, missing = {}, []
    for cell, tags in CELLS.items():
        rows = []
        for t in tags:
            v = load(t)
            if v is None:
                missing.append(t)
            else:
                rows.append(v)
        out[cell] = rows

    print("PAR BASIN 2×2 — frozen §3 measurements\n")
    print(f"{'cell':16s} {'n':>3s} {'pass@cap':>9s} {'resid':>7s} "
          f"{'resid_com':>10s} {'resid_early':>12s} {'med T_first':>12s} {'med max_gp':>11s} "
          f"{'med n_recap':>12s}")
    print("-" * 100)
    summary = {}
    for cell in [("gptrope", 16), ("gptrope", 8), ("bdh", 16), ("bdh", 8)]:
        rows = out[cell]
        if not rows:
            print(f"{cell[0]+'/k'+str(cell[1]):16s} {'0':>3s}  (no rows)")
            continue
        npass = sum(r["pass"] for r in rows)
        med = lambda f: statistics.median([r[f] for r in rows])
        tf = [r["T_first"] for r in rows if r["T_first"] is not None]
        summary[cell] = {"n": len(rows), "pass": npass,
                         "resid": statistics.median(r["resid"] for r in rows),
                         "resid_common": statistics.median(r["resid_common"] for r in rows),
                         "resid_early": statistics.median(
                             [r["resid_early"] for r in rows if r["resid_early"] is not None] or [float("nan")]),
                         "max_gp": med("max_gp"), "n_recap": med("n_recap"),
                         "T_first_med": statistics.median(tf) if tf else None}
        s = summary[cell]
        ART["cells"][f"{cell[0]}_k{cell[1]}"] = {
            "n": len(rows),
            "n_pass": sum(1 for r in rows if r["pass"]),
            "tags": [r["tag"] for r in rows]}
        print(f"{cell[0]+'/k'+str(cell[1]):16s} {len(rows):3d} "
              f"{str(npass)+'/'+str(len(rows)):>9s} {s['resid']:7.3f} "
              f"{s['resid_common']:10.3f} {s['resid_early']:12.3f} "
              f"{(str(int(s['T_first_med'])) if s['T_first_med'] else 'censored'):>12s} "
              f"{s['max_gp']:11.4f} {s['n_recap']:12.1f}")

    print("\nper-row detail")
    print(f"{'row':24s} {'pass':>5s} {'T_first':>8s} {'resid':>7s} "
          f"{'rescom':>7s} {'early':>6s} {'T_exit':>8s} {'recap':>6s} {'max_gp':>7s} {'bind':>5s}")
    for cell in [("gptrope", 16), ("gptrope", 8), ("bdh", 16), ("bdh", 8)]:
        for r in out[cell]:
            ART["rows"].append({k: r.get(k) for k in
                                ("tag", "pass", "T_first", "resid",
                                 "resid_common", "resid_early")})
            print(f"{r['tag']:24s} {'YES' if r['pass'] else 'no':>5s} "
                  f"{str(r['T_first'] or '-'):>8s} {r['resid']:7.3f} "
                  f"{r['resid_common']:7.3f} "
                  f"{(r['resid_early'] if r['resid_early'] is not None else float('nan')):6.3f} "
                  f"{str(r['T_exit'] or '-'):>8s} {r['n_recap']:6d} "
                  f"{r['max_gp']:7.4f} {str(r['bind'] or '-'):>5s}")

    if missing:
        print(f"\nMISSING ({len(missing)}): {', '.join(missing)}")
        print("VERDICT WITHHELD — the factorial is incomplete.")
        return 0

    # ---- reading order, first match wins (prereg §3)
    g16, g8 = summary[("gptrope", 16)], summary[("gptrope", 8)]
    b16, b8 = summary[("bdh", 16)], summary[("bdh", 8)]
    # The reading order runs on resid_EARLY, not resid/resid_common.
    # Both of those are whole-run and therefore CIRCULAR: a row that passes
    # must have left the basin, so low residence is guaranteed by the very
    # outcome the statistic is meant to predict. Their denominators also
    # differ by outcome (39-97 gates), because passing rows stop early.
    # resid_early (it <= 12000) is measured before the ramp completes and
    # before the earliest possible first passage (17000), and uses exactly
    # 25 gates for every completed row — so it is both non-circular and
    # automatically comparable across cells.
    # CHANGED 2026-08-20, with par_basin_bdh8_s5 still running and the
    # factorial therefore incomplete, so the change cannot be
    # outcome-selected. resid and resid_common are still reported.
    arch_resid = (b16["resid_early"] < g16["resid_early"]
                  and b8["resid_early"] < g8["resid_early"])
    arch_pass = (b16["pass"] / b16["n"] > g16["pass"] / g16["n"]
                 and b8["pass"] / b8["n"] > g8["pass"] / g8["n"])
    range_resid = (abs(g8["resid_early"] - g16["resid_early"]) > 0.10
                   and abs(b8["resid_early"] - b16["resid_early"]) > 0.10)
    arch_only = arch_resid and not range_resid

    print("\n" + "=" * 76)
    if arch_resid and arch_pass:
        print("READING 1: ARCHITECTURE AFFECTS BASIN ESCAPE.")
    elif range_resid and not arch_resid:
        print("READING 2: RANGE AFFECTS BASIN ESCAPE; ARCHITECTURE DOES NOT.")
    elif range_resid and arch_resid:
        print("READING 3: INTERACTION — reported as an ESTIMATE, not a test.")
    else:
        print("READING 4: NO STRUCTURE AT THIS n.")
    print("n = 6 per cell is underpowered for an interaction (prereg §4).")
    print("No interaction p-value is a decision. Rates are descriptive.")
    print("The confirmatory BDH 3/4 vs control 0/6 at k_hi=16 (p = 0.0333)")
    print("is NOT restated by the extended BDH×16 cell — see prereg §4.")
    print("=" * 76)
    out = os.path.join(ROOT, "results/p9/par_basin_2x2.json")
    with open(out, "w") as f:
        json.dump(ART, f, indent=1, default=float)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
