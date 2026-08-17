"""R1 (release) and R8b (censored-but-drifting) — the two U reading
rules that had no implementation.

task_designs.md §A3.7 R1 releases a row on `gate_u_latest >= 0.55 AND
gate_u_retain >= 0.45` over >= 3 consecutive gate reads, and
pre-classifies ONE query-blind signature (chain-latest's latest-up /
retain-at-floor) as shortcut adoption rather than progress. The
re-verifier's major (a): that exclusion was written for a single point
when the whole query-blind FRONTIER sits above R1's bar. On the frozen
primary cell the completed query-blind hull holds retain 0.5154 at
latest 0.550, so a per-episode mixture of emit-2nd-latest and the
odd-one-out readout — neither of which reads the probe key — clears
R1's 0.55/0.45 with slack. §A3C2.2 generalizes R1's own shortcut clause
from that one point to the hull, at the §A3C.2 margin m = 0.10.

§A3C.2's R8b turns on "at least one row's back-half means sit more than
0.10 in L-inf from the nearest key-blind family member on the primary
cell". results/p8/bench/u_plateau_readouts.py::part_b computes an L-inf
only for a hardcoded vg1/vg2 glob and prints d:sampler / d:uniform /
d:keyed, not the min over the family — so the vg3 rows had no tool and
the phrase named a statistic nobody computed. §A3C2.5 binds the
statistic to this script.

Both rules read the run's OWN jsonl gate records. Nothing here touches
a pool byte, a checkpoint or the trainer; it is a reading instrument.

Usage:
  PYTHONPATH=. python p8diag/u_drift.py --jsonl results/p8/<run>.jsonl
  PYTHONPATH=. python p8diag/u_drift.py --self-test
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from p7.data_tasks import u_eval_episodes                      # noqa: E402
from p7.gates import U_GATE_DECOR, U_SEED_OFF                  # noqa: E402
from p8diag.u_loadsweep import (GATE_N, KEY_BLIND, MARGIN,     # noqa: E402
                                PRIMARY, SEED_BASE, readout_scores)

U_KEYS = ("gate_u_latest", "gate_u_retain", "gate_u_decor")
SPLITS = ("latest", "retain", "decor")

# §A3.7 R1 as filed
R1_LATEST, R1_RETAIN, R1_CONSEC = 0.55, 0.45, 3

# §A3C2.2: the query-blind (latest, retain) upper hull on the frozen
# primary cell, re-derived below and asserted against these vertices.
# emit-2nd-latest is the only interior vertex; the ends are the
# odd-one-out readout (0.000, 1.000) and chain-latest (1.000, 0.000).
PINNED_HULL = ((0.000, 1.000), (0.643, 0.433), (1.000, 0.000))


def primary_table(n: int = GATE_N) -> dict:
    """Every closed-form readout's (latest, retain, decor) on the
    FROZEN primary cell — the same generators gate_u reads."""
    K, R = PRIMARY
    eps = u_eval_episodes(SEED_BASE + U_SEED_OFF + 10 * K + R, K, R, n,
                          decor_frac=U_GATE_DECOR)
    sc = [readout_scores(e) for e in eps]
    idx = {s: [] for s in SPLITS}
    for i, e in enumerate(eps):
        idx[e["probe_kind"]].append(i)
        if e["probe_kind"] == "latest" and e["post_writes"] >= 1:
            idx["decor"].append(i)
    return {name: tuple(sum(sc[i][name] for i in idx[s])
                        / max(len(idx[s]), 1) for s in SPLITS)
            for name in sc[0]}, tuple(len(idx[s]) for s in SPLITS)


def _upper_hull(P):
    P = sorted(set(P))
    H = []
    for p in P:
        while len(H) >= 2:
            (x1, y1), (x2, y2) = H[-2], H[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0:
                H.pop()
            else:
                break
        H.append(p)
    return H


def qb_hull(tab) -> list:
    """Upper-left frontier of the query-blind (latest, retain) points.
    On a PAIR of splits a mixture is NOT bounded by the per-readout max
    (§A3.1: the family is not closed under mixtures), so R1 — which
    reads two splits jointly — must be checked against the hull, not
    against the point set."""
    H = _upper_hull([(tab[n][0], tab[n][1]) for n in KEY_BLIND])
    H = [(x, y) for x, y in H if y > 0 or x >= 1.0]
    for (px, py), (hx, hy) in zip(PINNED_HULL, H):
        assert abs(px - hx) < 5e-3 and abs(py - hy) < 5e-3, \
            f"query-blind hull drifted: pinned {PINNED_HULL} got {H}"
    assert len(H) == len(PINNED_HULL), f"hull vertex count {H}"
    return H


def hull_retain(lat: float, H) -> float:
    """The most retain a query-blind mixture can hold at this latest."""
    best = 0.0
    for (x1, y1), (x2, y2) in zip(H, H[1:]):
        if x1 <= lat <= x2:
            best = max(best, y1 if x2 == x1 else
                       y1 + (y2 - y1) * (lat - x1) / (x2 - x1))
    return best


def r1_read(lat: float, ret: float, H) -> tuple[bool, float]:
    """§A3C2.2: a gate read qualifies for R1 only if it clears the
    filed bar AND sits m above the query-blind hull in the retain
    direction. Returns (qualifies, the effective retain bar)."""
    bar = max(R1_RETAIN, hull_retain(lat, H) + MARGIN)
    return (lat >= R1_LATEST and ret >= bar), bar


def r1_streak(reads, H) -> tuple[int, int]:
    """(longest filed-R1 streak, longest corrected-R1 streak)."""
    a = b = amax = bmax = 0
    for lat, ret in reads:
        a = a + 1 if (lat >= R1_LATEST and ret >= R1_RETAIN) else 0
        b = b + 1 if r1_read(lat, ret, H)[0] else 0
        amax, bmax = max(amax, a), max(bmax, b)
    return amax, bmax


def linf_keyblind(means, tab) -> tuple[float, str]:
    """§A3C2.5 / R8b: L-inf over the three splits to the NEAREST member
    of the completed key-blind family on the primary cell."""
    d = {n: max(abs(means[i] - tab[n][i]) for i in range(3))
         for n in KEY_BLIND}
    nearest = min(d, key=d.get)
    return d[nearest], nearest


def read_run(path: str):
    recs = [json.loads(l) for l in open(path)]
    hdr = recs[0] if recs and "args" in recs[0] else {}
    cap = (hdr.get("args") or {}).get("cap", 48000)
    gates = [r for r in recs if "it" in r and U_KEYS[0] in r]
    return hdr, cap, gates


def report(path: str, tab, H) -> dict:
    hdr, cap, gates = read_run(path)
    tag = (hdr.get("args") or {}).get("tag", os.path.basename(path))
    if not gates:
        print(f"  {tag:<20s} (no gate_u records)")
        return {"tag": tag, "gates": 0}
    reads = [(g["gate_u_latest"], g["gate_u_retain"]) for g in gates]
    filed, corrected = r1_streak(reads, H)
    back = [g for g in gates if g["it"] >= cap // 2]
    means = [sum(g[k] for g in back) / len(back) for k in U_KEYS]
    d, nearest = linf_keyblind(means, tab)
    rel = corrected >= R1_CONSEC
    env = filed >= R1_CONSEC and not rel
    print(f"  {tag:<20s} cap {cap} gates {len(gates)} back-half "
          f"{len(back)}")
    print(f"    back-half means  latest {means[0]:.3f}  retain "
          f"{means[1]:.3f}  decor {means[2]:.3f}")
    print(f"    R1 streak  filed(0.55/0.45) {filed}  corrected"
          f"(hull+{MARGIN}) {corrected}   need {R1_CONSEC}")
    print(f"    R1 verdict: {'RELEASED' if rel else 'not released'}"
          + ("   [query-blind-envelope adoption — §A3C2.2: closes the "
             "row, confirms no mechanism, does not trigger R7 or R10(b)]"
             if env else ""))
    print(f"    R8b statistic: min L-inf to the key-blind family = "
          f"{d:.3f} (nearest {nearest}) -> "
          f"{'DRIFTING (> 0.10)' if d > MARGIN else 'inside the envelope'}")
    return {"tag": tag, "cap": cap, "gates": len(gates),
            "back_half_means": [round(x, 4) for x in means],
            "r1_streak_filed": filed, "r1_streak_corrected": corrected,
            "r1_released": rel, "r1_envelope_adoption": env,
            "r8b_linf": round(d, 4), "r8b_nearest": nearest,
            "r8b_drifting": d > MARGIN}


def self_test(tab, H):
    """Pins every claim §A3C2.2 / §A3C2.5 make, from the frozen cell."""
    assert abs(tab["emit-2nd-latest"][0] - 0.643) < 5e-3
    assert abs(tab["emit-2nd-latest"][1] - 0.433) < 5e-3
    assert abs(tab["singleton-uniform"][1] - 1.000) < 5e-4, \
        "the odd-one-out readout no longer saturates primary retain"
    assert abs(tab["chain-latest"][0] - 1.000) < 5e-4
    h55 = hull_retain(0.55, H)
    assert abs(h55 - 0.5154) < 5e-3, h55
    # the exposure the correction closes: R1 as filed is BELOW the hull
    ok_filed, _ = (0.55 >= R1_LATEST and 0.515 >= R1_RETAIN), None
    assert ok_filed, "filed R1 would have accepted the query-blind point"
    q, bar = r1_read(0.550, 0.515, H)
    assert not q and abs(bar - 0.6154) < 5e-3, (q, bar)
    # a genuinely keyed read still releases
    q2, _ = r1_read(0.700, 0.520, H)
    assert q2, "corrected R1 refuses a read 0.156 above the hull"
    # the fire bar is NOT exposed: max min-split over the hull << 0.9
    best = max(min(x1 + t / 1000 * (x2 - x1), y1 + t / 1000 * (y2 - y1))
               for (x1, y1), (x2, y2) in zip(H, H[1:])
               for t in range(1001))
    assert best < 0.60, best
    assert abs(best - 0.5316) < 5e-3, best
    # R8b reproduces the committed control figures over the COMPLETED
    # family (u_plateau_readouts.txt PART B: 0.021-0.036, d:sampler)
    seen = 0
    for pat in ("vg_u_gpt_s1.*.jsonl", "vg2_u_gpt_s0.*.jsonl",
                "vg2_u_gpt_s1.*.jsonl", "vg2_u_bdh_pilot.*.jsonl"):
        for p in sorted(glob.glob(os.path.join(ROOT, "results/p8/fleet",
                                               pat)))[:1]:
            _h, cap, gates = read_run(p)
            back = [g for g in gates if g["it"] >= cap // 2]
            means = [sum(g[k] for g in back) / len(back) for k in U_KEYS]
            d, nearest = linf_keyblind(means, tab)
            assert 0.020 <= d <= 0.037, (p, d)
            assert nearest == "recency-sampler", (p, nearest)
            reads = [(g["gate_u_latest"], g["gate_u_retain"])
                     for g in gates]
            assert r1_streak(reads, H) == (0, 0), p
            seen += 1
    assert seen == 4, f"expected 4 committed control runs, found {seen}"
    print("ALL U-DRIFT TESTS PASS: query-blind hull pinned "
          f"{[(round(a, 3), round(b, 3)) for a, b in H]}, hull retain at "
          f"latest 0.55 = {h55:.4f} (R1 filed bar 0.45, corrected "
          f"{h55 + MARGIN:.4f}), max min-split over the hull "
          f"{best:.4f} << 0.9, and all 4 committed control runs "
          "reproduce L-inf 0.021-0.036 to the recency sampler under the "
          "COMPLETED family with R1 streak 0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", nargs="*", default=[],
                    help="run jsonl(s); globs allowed")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tab, counts = primary_table()
    assert counts == (129, 127, 83), counts
    H = qb_hull(tab)
    print("# U drift / release instrument (task_designs.md §A3C2.2 R1, "
          "§A3C2.5 R8b)")
    print(f"# frozen primary cell {SEED_BASE + U_SEED_OFF + 21} K2R1 "
          f"n={GATE_N} splits {counts}; query-blind hull "
          f"{[(round(a, 3), round(b, 3)) for a, b in H]}; margin {MARGIN}")
    if args.self_test:
        self_test(tab, H)
        return
    if not args.jsonl:
        ap.error("--jsonl or --self-test")
    paths = [p for pat in args.jsonl for p in sorted(glob.glob(pat))]
    if not paths:
        ap.error(f"no jsonl matched {args.jsonl}")
    recs = [report(p, tab, H) for p in paths]
    drift = [r for r in recs if r.get("r8b_drifting")]
    rel = [r for r in recs if r.get("r1_released")]
    print()
    print(f"  WAVE: {len(rel)} released (corrected R1), "
          f"{len(drift)} drifting (R8b) of {len(recs)} rows")
    if not rel and drift:
        print("  -> R8's axis closures do NOT fire; §A3C.2 R8b's partial "
              "move applies (repeat seed + load-sweep re-score + "
              "decomposition of the drifting row)")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"tool": "u_drift", "margin": MARGIN,
                       "hull": H, "rows": recs}, f, indent=1)
        print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
