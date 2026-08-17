"""vg3 U re-verifier round: the COMPLETED query-blind envelope.

Every number in task_designs.md "Amendment 3 correction 2" is produced
here. CPU only, deterministic, every seed and draw count printed beside
its number.

The re-verifier's blocker: §A3C.2's key-blind envelope KB -- the floor
the whole R2 licensing rule stands on -- was a max over a family that
OMITS the min-write-count / "odd-one-out" readout. That readout is
query-blind (it never looks at the probe key), closed-form, and the
exact complement of chain-latest, which IS in the filed family ("the
last value of the MOST-written key"). Its complement is "the value of
the LEAST-written key", and on a U episode the least-written keys are
exactly the distractors -- whose values are exactly what the RETAIN
split asks for.

PART A  the completed family on all six plain cells, both splits
PART B  the K=2 structural degeneracy, proved episode-by-episode
PART C  how much head-room the enumeration can still be hiding:
        the query-blind BAYES ceiling over the observable key pattern
PART D  the corrected bar table, and each band's width against
        2 binomial SE at the phase-wide --gate-n 256
PART E  R1's release trigger against the completed query-blind hull
PART F  R8b's trigger statistic on the four committed control runs

Run:  PYTHONPATH=. python results/p8/bench/u_envelope_round3.py
"""
from __future__ import annotations

import collections
import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))          # .../results/p8/bench -> repo
assert os.path.isdir(os.path.join(ROOT, "p7")), ROOT
sys.path.insert(0, ROOT)

from p7.data_tasks import u_eval_episodes                      # noqa: E402
from p7.gates import U_GATE_DECOR, U_SEED_OFF                  # noqa: E402

SEED_BASE = 777
GATE_N = 256
PRIMARY = (2, 1)
LOAD_SWEEP = [(2, 2), (2, 3), (2, 4), (3, 1), (4, 1)]
CELLS = [PRIMARY] + LOAD_SWEEP
MARGIN = 0.10

# posterior-estimation draw for PART C; disjoint from every committed
# gate seed (U spans 898-951, REC 778-781, FF 980-989, PAR 1077-1141)
QB_SEED, QB_N = 30030, 100000


# --------------------------------------------------------------- family
# Re-implemented here from the episode dict rather than imported, so this
# filing's numbers are independent of p8diag/u_loadsweep.py (which this
# filing also edits).

def _distinct_recent_first(ev):
    seen, out = set(), []
    for k, v in reversed(ev):
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def readouts(ep) -> dict:
    """Expected EM of each closed-form readout on ONE episode."""
    ev, ans, pk = ep["events"], ep["answer"], ep["probe_key"]
    vals = _distinct_recent_first(ev)
    o = {"uniform-value": 1.0 / len(vals),
         "emit-latest": float(ev[-1][1] == ans),
         "emit-first": float(ev[0][1] == ans),
         "emit-2nd-latest": float(ev[-2][1] == ans),
         "recency-sampler": (
             sum((1.0 / (r + 1)) * (v == ans) for r, v in enumerate(vals))
             / sum(1.0 / (r + 1) for r in range(len(vals))))}
    last, first, cnt = {}, {}, {}
    for i, (k, v) in enumerate(ev):
        last[k] = (v, i)
        first.setdefault(k, (v, i))
        cnt[k] = cnt.get(k, 0) + 1
    top = max(cnt, key=lambda k: (cnt[k], last[k][1]))
    o["chain-latest"] = float(last[top][0] == ans)
    for w in (1, 2, 3):
        win = ev[-w:]
        hit = [v for k, v in win if k == pk]
        pred = hit[-1] if hit else ev[max(0, len(ev) - w)][1]
        o[f"lookback-w{w}"] = float(pred == ans)
    o["keyed-oracle"] = float(last[pk][0] == ans)
    # ---- the completion (this round): min-write-count / odd-one-out
    lo = min(cnt.values())
    S = [k for k in cnt if cnt[k] == lo]
    o["singleton-uniform"] = sum(last[k][0] == ans for k in S) / len(S)
    o["singleton-first"] = float(
        last[min(S, key=lambda k: first[k][1])][0] == ans)
    o["singleton-latest"] = float(
        last[max(S, key=lambda k: last[k][1])][0] == ans)
    o["perkey-uniform"] = sum(last[k][0] == ans for k in cnt) / len(cnt)
    o["chain-first"] = float(first[top][0] == ans)
    return o


FILED_KEY_BLIND = ("uniform-value", "emit-latest", "emit-first",
                   "emit-2nd-latest", "chain-latest", "recency-sampler",
                   "lookback-w1")
ADDED_KEY_BLIND = ("singleton-uniform", "singleton-first",
                   "singleton-latest", "perkey-uniform", "chain-first")
KEY_BLIND = FILED_KEY_BLIND + ADDED_KEY_BLIND
KEYED = ("lookback-w2", "lookback-w3", "keyed-oracle")
SPLITS = ("latest", "retain", "decor")


def cell_table(K, R, n=GATE_N):
    eps = u_eval_episodes(SEED_BASE + U_SEED_OFF + 10 * K + R, K, R, n,
                          decor_frac=U_GATE_DECOR)
    sc = [readouts(e) for e in eps]
    idx = {s: [] for s in SPLITS}
    for i, e in enumerate(eps):
        idx[e["probe_kind"]].append(i)
        if e["probe_kind"] == "latest" and e["post_writes"] >= 1:
            idx["decor"].append(i)
    tab = {name: tuple(sum(sc[i][name] for i in idx[s]) / max(len(idx[s]), 1)
                       for s in SPLITS)
           for name in sc[0]}
    counts = tuple(len(idx[s]) for s in SPLITS)
    facts = sorted({len(e["events"]) for e in eps})
    return eps, tab, counts, facts


# ------------------------------------------------------------- PART A/B

def part_a(tabs):
    print("PART A - the completed closed-form family, per plain cell "
          f"(n={GATE_N} frozen gate episodes)")
    print("    filed family = the §A3.4 standing rider; ADDED = this "
          "round's completion\n")
    for K, R in CELLS:
        _, tab, counts, facts = tabs[(K, R)]
        seed = SEED_BASE + U_SEED_OFF + 10 * K + R
        print(f"    cell {seed} K{K}R{R}  facts/ep {facts}  "
              f"splits l/r/d {counts}")
        print(f"      {'readout':<20s} {'latest':>7s} {'retain':>7s} "
              f"{'decor':>7s}")
        for name in FILED_KEY_BLIND:
            print(f"      {name:<20s} " +
                  " ".join(f"{tab[name][i]:7.3f}" for i in range(3)))
        for name in ADDED_KEY_BLIND:
            print(f"    * {name:<20s} " +
                  " ".join(f"{tab[name][i]:7.3f}" for i in range(3)))
        for name in KEYED:
            print(f"      {name:<20s} " +
                  " ".join(f"{tab[name][i]:7.3f}" for i in range(3)))
        print()


def part_b(tabs):
    print("PART B - why the three K=2 load-sweep cells go degenerate, "
          "proved per episode\n")
    print("    A U episode binds key A R+1 times and each of the K-1 "
          "distractors ONCE\n    (make_u_episode), so at R>=1 the "
          "min-write-count key set IS the distractor set.\n    A RETAIN "
          "probe asks for a distractor's value. At K=2 that set is a "
          "SINGLETON,\n    so the retain answer is determined WITHOUT "
          "the probe key.\n")
    print(f"      {'cell':>10s} {'K':>2s} {'retain eps':>10s} "
          f"{'min-count set size':>19s} {'singleton-uniform':>18s}")
    for K, R in CELLS:
        eps, tab, counts, _ = tabs[(K, R)]
        sizes = set()
        exact = 0
        nret = 0
        for e in eps:
            if e["probe_kind"] != "retain":
                continue
            nret += 1
            cnt = collections.Counter(k for k, _ in e["events"])
            lo = min(cnt.values())
            S = [k for k in cnt if cnt[k] == lo]
            sizes.add(len(S))
            last = {}
            for k, v in e["events"]:
                last[k] = v
            exact += all(last[k] == e["answer"] for k in S)
        seed = SEED_BASE + U_SEED_OFF + 10 * K + R
        print(f"      {seed:>10d} {K:>2d} {nret:>10d} "
              f"{str(sorted(sizes)):>19s} {tab['singleton-uniform'][1]:18.3f}"
              + ("   <- determined on every episode" if exact == nret else ""))
    print("\n    K=2 cells: the min-count set is a singleton on every "
          "retain episode and its\n    value IS the answer -- retain "
          "ceiling 1.000 BY CONSTRUCTION. Under the SH-U2\n    rider "
          "precedent (2026-08-16 amendment item 3, 'ceiling 1.000 by "
          "construction\n    is never above-ceiling evidence') those "
          "cells cannot certify anything on\n    retain, at any bar.\n")


# --------------------------------------------------------------- PART C

def _pattern(ep):
    """The observable key pattern: 'C' at each write of the most-written
    key, 'a','b','c' at singleton writes in order of appearance. Values
    are fresh nonces, so this is the structural statistic a query-blind
    reader has."""
    ev = ep["events"]
    cnt = collections.Counter(k for k, _ in ev)
    lo = min(cnt.values())
    chain = max(cnt, key=lambda k: cnt[k])
    lab, nxt, pat = {}, 0, []
    for k, _ in ev:
        if k == chain and cnt[k] > lo:
            pat.append("C")
        else:
            if k not in lab:
                lab[k] = "abcd"[nxt]
                nxt += 1
            pat.append(lab[k])
    return "".join(pat), lab.get(ep["probe_key"])


def part_c(tabs):
    print("PART C - can the enumeration still be hiding head-room?\n")
    print("    QB = the query-blind BAYES ceiling: for each frozen retain "
          "episode, the\n    posterior P(label is the probed key | key "
          "pattern) estimated from an\n    INDEPENDENT draw "
          f"(seed {QB_SEED}+10K+R, n={QB_N}/cell), maximized over labels, "
          "averaged\n    over the frozen episodes. It upper-bounds every "
          "query-blind readout that\n    is a function of the pattern -- "
          "enumerated or not.\n")
    print(f"      {'cell':>10s} {'KB filed':>9s} {'KB completed':>13s} "
          f"{'QB(pattern)':>12s} {'patterns':>9s}")
    out = {}
    for K, R in CELLS:
        eps, tab, counts, _ = tabs[(K, R)]
        kbf = max(tab[n][1] for n in FILED_KEY_BLIND)
        kbc = max(tab[n][1] for n in KEY_BLIND)
        if K == 2:
            qb, npat = 1.0, 0            # exact, PART B
        else:
            big = u_eval_episodes(QB_SEED + 10 * K + R, K, R, QB_N,
                                  decor_frac=U_GATE_DECOR)
            post = collections.defaultdict(collections.Counter)
            for e in big:
                if e["probe_kind"] == "retain":
                    p, l = _pattern(e)
                    post[p][l] += 1
            hit = tot = 0.0
            for e in eps:
                if e["probe_kind"] != "retain":
                    continue
                p, _ = _pattern(e)
                tot += 1
                c = post.get(p)
                hit += (max(c.values()) / sum(c.values())) if c else 1.0
            qb, npat = hit / tot, len(post)
        seed = SEED_BASE + U_SEED_OFF + 10 * K + R
        tag = "  (exact, PART B)" if K == 2 else ""
        print(f"      {seed:>10d} {kbf:9.3f} {kbc:13.3f} {qb:12.4f} "
              f"{npat:9d}{tag}")
        out[(K, R)] = (kbf, kbc, qb)
    print("\n    On both K>=3 cells the COMPLETED enumeration already "
          "scores at or above the\n    pattern-Bayes ceiling on the "
          "frozen set (0.592 vs 0.585; 0.442 vs 0.380):\n    "
          "singleton-first is effectively the best query-blind reader "
          "there, so the\n    completed KB is not leaving a further "
          "readout un-enumerated. The residual\n    gap is frozen-set "
          "sampling noise, in the conservative direction.\n")
    return out


# --------------------------------------------------------------- PART D

def part_d(tabs, kbs):
    print("PART D - the corrected bar table (margin m = 0.10, as filed)\n")
    print(f"      {'cell':>10s} {'n_ret':>5s} {'KB':>6s} {'W3':>6s} "
          f"{'L1=KB+m':>8s} {'L2=W3+m':>8s} {'2 SE':>6s} "
          f"{'L1 band':>8s}  status")
    for K, R in CELLS:
        _, tab, counts, _ = tabs[(K, R)]
        kb = kbs[(K, R)][1]
        w3 = tab["lookback-w3"][1]
        n = counts[1]
        se2 = 2 * math.sqrt(0.25 / n)
        band = (w3 + MARGIN) - (kb + MARGIN)
        if K == 2:
            st = ("DEGENERATE (retain ceiling 1.000 by construction) "
                  "- never classifies")
        elif kb + MARGIN >= w3 + MARGIN:
            st = "INVERTED - cannot classify"
        else:
            st = "informative"
        if (K, R) == PRIMARY:
            st = "PRIMARY (criterion cell; w3-degenerate) - never classifies"
        seed = SEED_BASE + U_SEED_OFF + 10 * K + R
        print(f"      {seed:>10d} {n:>5d} {kb:6.3f} {w3:6.3f} "
              f"{kb + MARGIN:8.3f} {w3 + MARGIN:8.3f} {se2:6.3f} "
              f"{band:8.3f}  {st}")
    print("\n      where a w3 (bounded 3-fact keyed window) reader lands "
          "under the corrected bars:")
    for K, R in LOAD_SWEEP:
        _, tab, _, _ = tabs[(K, R)]
        kb, w3 = kbs[(K, R)][1], tab["lookback-w3"][1]
        if K == 2:
            v = "DEGEN (excluded)"
        elif w3 >= w3 + MARGIN:
            v = "L2"
        elif w3 >= kb + MARGIN:
            v = f"L1 (by {w3 - kb - MARGIN:+.3f})"
        else:
            v = f"L0 (short by {kb + MARGIN - w3:.3f})"
        print(f"        K{K}R{R}  w3 retain {w3:.3f}  ->  {v}")
    print()


# --------------------------------------------------------------- PART E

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


def hull_retain(lat, H):
    """max retain a query-blind MIXTURE can hold at this latest value."""
    best = 0.0
    for (x1, y1), (x2, y2) in zip(H, H[1:]):
        if x1 <= lat <= x2:
            best = max(best, y1 if x2 == x1 else
                       y1 + (y2 - y1) * (lat - x1) / (x2 - x1))
    return best


def part_e(tabs):
    print("PART E - R1's release trigger vs the completed query-blind "
          "frontier\n            (frozen primary cell 898 K2R1, "
          f"n={GATE_N})\n")
    _, tab, counts, _ = tabs[PRIMARY]
    pts_all = [(tab[n][0], tab[n][1]) for n in KEY_BLIND]
    pts_filed = [(tab[n][0], tab[n][1]) for n in FILED_KEY_BLIND]
    Hf, Ha = _upper_hull(pts_filed), _upper_hull(pts_all)
    print(f"      filed-family hull     {[(round(a,3), round(b,3)) for a,b in Hf]}")
    print(f"      completed-family hull {[(round(a,3), round(b,3)) for a,b in Ha]}")
    print(f"\n      {'latest':>7s} {'filed hull':>11s} {'completed':>10s} "
          f"{'R1 bar':>7s} {'completed+m':>12s}")
    for lat in (0.55, 0.60, 0.643, 0.70, 0.80, 0.90):
        print(f"      {lat:7.3f} {hull_retain(lat, Hf):11.4f} "
              f"{hull_retain(lat, Ha):10.4f} {0.45:7.2f} "
              f"{hull_retain(lat, Ha) + MARGIN:12.4f}")
    best = 0.0
    for (x1, y1), (x2, y2) in zip(Ha, Ha[1:]):
        for i in range(100001):
            t = i / 100000
            best = max(best, min(x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
    print(f"\n      max min(latest, retain) over the completed "
          f"query-blind hull = {best:.4f}\n      (the FIRE bar is 0.9 on "
          "all three splits, so R2 is NOT exposed; R1 is:\n       at "
          f"latest 0.55 the hull holds retain {hull_retain(0.55, Ha):.4f}, "
          "R1 asks 0.45)\n")
    return Ha


# --------------------------------------------------------------- PART F

VG_U_RUNS = [("vg1_u_gpt_s1", "vg_u_gpt_s1.*.jsonl"),
             ("vg2_u_gpt_s0", "vg2_u_gpt_s0.*.jsonl"),
             ("vg2_u_gpt_s1", "vg2_u_gpt_s1.*.jsonl"),
             ("vg2_u_bdh_pilot", "vg2_u_bdh_pilot.*.jsonl")]
U_KEYS = ("gate_u_latest", "gate_u_retain", "gate_u_decor")


def part_f(tabs):
    print("PART F - R8b's trigger statistic, over the COMPLETED family\n")
    print("      back-half gate means vs the nearest key-blind family "
          "member, L-inf over\n      the three splits on the primary "
          "cell. R8b fires when this exceeds 0.10.\n")
    _, tab, _, _ = tabs[PRIMARY]
    print(f"      {'run':<17s} {'cap':>6s} {'n':>4s} {'latest':>7s} "
          f"{'retain':>7s} {'decor':>7s} {'min L-inf':>10s} {'nearest':<18s}")
    for tag, pat in VG_U_RUNS:
        hits = sorted(glob.glob(os.path.join(ROOT, "results/p8/fleet", pat)))
        if not hits:
            print(f"      {tag:<17s} (no committed jsonl)")
            continue
        recs = [json.loads(l) for l in open(hits[0])]
        cap = recs[0].get("args", {}).get("cap", 48000)
        back = [r for r in recs
                if "it" in r and U_KEYS[0] in r and r["it"] >= cap // 2]
        m = [sum(r[k] for r in back) / len(back) for k in U_KEYS]
        d = {name: max(abs(m[i] - tab[name][i]) for i in range(3))
             for name in KEY_BLIND}
        nearest = min(d, key=d.get)
        print(f"      {tag:<17s} {cap:6d} {len(back):4d} {m[0]:7.3f} "
              f"{m[1]:7.3f} {m[2]:7.3f} {d[nearest]:10.3f} {nearest:<18s}")
    print("\n      The completion does not move these: the added readouts "
          "sit far from the\n      observed plateau (singleton-* at "
          "(0.000, 1.000, 0.000), perkey-uniform at\n      (0.500, 0.500, "
          "0.500)), so the recency sampler is still the nearest member\n"
          "      and the committed 0.021-0.036 figures stand.\n")


def main():
    tabs = {c: cell_table(*c) for c in CELLS}
    print("=" * 78)
    print("vg3 U re-verifier round - the completed query-blind envelope")
    print(f"seed base {SEED_BASE}, U offset {U_SEED_OFF}, cells "
          f"777+100+10K+R, gate n={GATE_N}, decor {U_GATE_DECOR}")
    print("=" * 78)
    print()
    part_a(tabs)
    part_b(tabs)
    kbs = part_c(tabs)
    part_d(tabs, kbs)
    part_e(tabs)
    part_f(tabs)
    print("=" * 78)


if __name__ == "__main__":
    main()
