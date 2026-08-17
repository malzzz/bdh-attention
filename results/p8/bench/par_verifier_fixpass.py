"""PAR verifier fix pass: the findings that needed a NEW measurement.

The vg3 PAR adversarial verifier returned fix_required against
task_designs.md Amendment 5. Two of its findings are closed inside the
existing benches (the truncated window family and the gate-cost axis, in
par_rp_shortcuts.py; the mixed-orientation table in
par_curriculum_shortcuts.py). The rest need measurements that did not
exist anywhere, and this file is their committed source. The verifier's
own numbers have no standing here either: every value below is recomputed
from the frozen generators / the committed vg1 jsonls by an
implementation written in THIS file.

  PART A  (major, finding 4) the vg1 PAR RE-ANALYSIS, which §A5.1 stated
          with NO committed script — the RP critique's repair (e)
          required committing the counting script with the number.
          Sign-flip counts, EVERY non-zero gate_par read with its four
          cells and its neighbours, the PAIR-SUM invariant that
          separates a constant readout mid-crossing from counting, the
          BDH pilot's recapture window, and the row walls. §A5.1's
          "gpt_s1's single non-zero gate_par" is FALSE: there are three.
  PART B  (major, finding 1) what `gate_par_run` HIGH can and cannot
          certify. A trailing-window counter of w ~ 320 tokens clears the
          pre-stated HIGH >= 0.9 bar on the running law AND on the exact
          seed-1177 pool while being worth nothing at the criterion, so
          "running parity acquired" is not what HIGH means. The window
          family is measured on the law, on the pool, on the pool's SPAN
          quartiles (the new logged keys gate_par_run_s1..s4) and at the
          frozen criterion cells side by side.
  PART C  (major, finding 3) the gate cost on the axis the amendment
          named. p7/gates.py::_pad_tensors fixed-pads every gate episode
          to PAD_T = 512, so the added forward cost is per EPISODE and
          independent of row length: +25.0%, not the +16.3% content-token
          count Amendment 5 carried.
  PART D  (minor) the RP mechanism claim, re-scoped honestly: the running
          law's c-marginal against the terminal law's k-marginal. PAR-RP
          is refuge removal + probe-geometry variety; it is NOT a
          curriculum substitute on the COUNT axis, and the marginals say
          so numerically.

Deterministic and CPU-only. Every seed and draw count is a module
constant, printed with its number.

Run: PYTHONPATH=. python results/p8/bench/par_verifier_fixpass.py
(~6 min)
"""
import glob
import json
import os
import random
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from p7.data_tasks import (PAR_BODY, PAR_DIAG_KS, PAR_RUN_C_EVEN,
                           PAR_RUN_C_ODD, PAR_RUN_P_HI, PAR_RUN_P_LO,
                           make_par_episode, make_par_running_episode,
                           par_eval_episodes, par_running_eval_episodes)
from p7.gates import (PAD_T, PAR_RUN_SEED, PAR_RUN_SPAN_QS, PAR_SEED_OFF,
                      _family_tensors, par_gate_ks)

# ------------------------------------------------------------- constants
FLEET = os.path.join(ROOT, "results", "p8", "fleet")
ROWS = ("vg_par_gpt_s0", "vg_par_gpt_s1", "vg_par_bdh_pilot")
N_LAW = 100000              # draws per law table (parity readouts)
LAW_SEED = 4242             # PINNED, par_rp_shortcuts.py's LAW_SEED
GATE_N = 256                # p7/gates.py --gate-n, phase-wide
K_HI = 16
WINS = (96, 111, 192, 256, 288, 320, 352, 383)   # trailing windows
HIGH, LOW = 0.9, 0.6        # the pre-stated gate_par_run thresholds


# --------------------------------------------------------------- PART A

def gate_reads(tag):
    """Every gate record of one committed vg1 PAR row, in order."""
    paths = sorted(glob.glob(os.path.join(FLEET, f"{tag}.*.jsonl")))
    assert len(paths) == 1, f"{tag}: {paths}"
    recs, wall = [], 0.0
    for line in open(paths[0]):
        d = json.loads(line)
        if "dt" in d:
            # `dt` is CUMULATIVE elapsed seconds (monotone, asserted),
            # not a per-record delta: the row wall is its LAST value
            assert d["dt"] >= wall, f"{tag}: dt is not cumulative"
            wall = d["dt"]
        if "gate_par" in d:
            recs.append(d)
    return os.path.basename(paths[0]), recs, wall


def cells(r):
    return [r[f"gate_par_k{k}"] for k in (7, 8, 15, 16)]


def side(r):
    """Which parity the model is emitting: 'E' if the even cells carry
    the mass, 'O' if the odd ones, '-' if neither (all-zero init read)."""
    k7, k8, k15, k16 = cells(r)
    ev, od = (k8 + k16) / 2, (k7 + k15) / 2
    return "E" if ev > od else ("O" if od > ev else "-")


def part_a():
    print("PART A - the vg1 PAR re-analysis, recomputed from the "
          "committed jsonls\n")
    print("    A CONSTANT readout scores EM x on one cell of an "
          "adjacent-parity pair and EXACTLY 1 - x on the other, so its "
          "PAIR SUM\n    (EM_k7 + EM_k8, EM_k15 + EM_k16) is pinned at "
          "1.000 however the crossing wobbles. Counting drives both "
          "cells up: pair sum -> 2.\n    That is the discriminator "
          "§A5.1 asserted in words and never measured, and it is what "
          "§A5C.5 R8 now binds.\n")
    out = {}
    for tag in ROWS:
        fn, recs, wall = gate_reads(tag)
        seq = [side(r) for r in recs]
        res = [s for s in seq if s != "-"]
        flips = sum(1 for a, b in zip(res, res[1:]) if a != b)
        nz = [r for r in recs if r["gate_par"] > 0]
        print(f"    {tag}  ({fn})")
        print(f"      gate reads {len(recs)}   resolved-sign reads "
              f"{len(res)}   SIGN FLIPS {flips} "
              f"(counting the all-zero it=0 read as a transition: "
              f"{sum(1 for a, b in zip(seq, seq[1:]) if a != b)})")
        print(f"      wall (final cumulative dt) {wall / 60:.1f} min "
              f"— §A5.5's planning envelope reproduces")
        print(f"      NON-ZERO gate_par reads: {len(nz)} of {len(recs)}")
        for r in nz:
            i = recs.index(r)
            k7, k8, k15, k16 = cells(r)
            nb = [f"{recs[j]['it']}:{side(recs[j])}"
                  f"({recs[j]['gate_par']:.3f})"
                  for j in range(max(0, i - 1), min(len(recs), i + 3))]
            print(f"        it={r['it']:6d} gate_par {r['gate_par']:.4f}"
                  f"  k7 {k7:.4f} k8 {k8:.4f} k15 {k15:.4f} k16 {k16:.4f}"
                  f"  PAIR SUMS {k7 + k8:.3f} / {k15 + k16:.3f}")
            print(f"                 neighbourhood " + "  ".join(nb))
        pm = [(r["it"], min(r["gate_par_k7"], r["gate_par_k8"]),
               r["gate_par_k15"], r["gate_par_k16"]) for r in recs]
        best = sorted(pm, key=lambda t: -t[1])[:1][0]
        print(f"      best pair-min{{7,8}} {best[1]:.4f} at it={best[0]} "
              f"(k15/k16 there {best[2]:.3f}/{best[3]:.3f})")
        out[tag] = {"reads": len(recs), "flips": flips, "nz": len(nz),
                    "wall": wall / 60, "recs": recs}
        print()
    # the pilot's recapture window, in full
    recs = out["vg_par_bdh_pilot"]["recs"]
    print("    THE BDH PILOT'S ACQUISITION AND RECAPTURE (§A5.1 fact 2), "
          "read off the same records:")
    print(f"      {'it':>6s} {'pair-min{7,8}':>13s} {'k7':>7s} {'k8':>7s} "
          f"{'k15':>7s} {'k16':>7s} {'sum{7,8}':>9s}")
    for r in recs:
        if r["it"] < 44500:
            continue
        k7, k8, k15, k16 = cells(r)
        print(f"      {r['it']:6d} {min(k7, k8):13.4f} {k7:7.4f} "
              f"{k8:7.4f} {k15:7.4f} {k16:7.4f} {k7 + k8:9.3f}")
    print("      the pair sum at {7,8} runs 1.9+ through the window "
          "(genuine small-k counting, NOT a constant) while {15,16} "
          "stays\n      pinned at the constant-even readout "
          "(0.000/1.000, pair sum 1.000) — small-k only, the "
          "bounded-window signature.\n")
    return out


# --------------------------------------------------------------- PART B

def draw_run(rng):
    e = make_par_running_episode(rng)
    pos = [i for i, t in enumerate(e["ctx"]) if t == "<mark>"]
    return {"p": e["p"], "c": e["c"], "odd": e["c"] % 2, "pos": pos,
            "span": e["p"] - pos[0]}


def draw_term(rng):
    e = make_par_episode(rng, k_hi=K_HI)
    pos = [i for i, t in enumerate(e["ctx"]) if t == "<mark>"]
    return {"p": PAR_BODY, "c": e["k"], "odd": e["k"] % 2, "pos": pos,
            "span": PAR_BODY - pos[0] if pos else 0}


def win_parity(e, w):
    return sum(1 for i in e["pos"] if i >= e["p"] - w) % 2


def em(eps, w):
    """Best-orientation EM of the trailing-window-w parity readout."""
    if not eps:
        return float("nan")
    h = sum(win_parity(e, w) == e["odd"] for e in eps)
    return max(h / len(eps), 1 - h / len(eps))


def em_at(eps, w, flip):
    """EM of the trailing-window-w readout at a FIXED orientation.

    §A5C2.6 (re-verifier round 3, minor finding 6): the SPAN-profile table
    below used to call em() on each span bin independently, so each bin
    took its own best orientation and the four bins could not reproduce
    the overall EM printed beside them. The trainer has no orientation
    freedom at all — p7/gates.py::gate_par_run logs
    gate_par_run_s{i} = (hits & mask).sum() / n_i on raw (pred == gold) —
    so a reader implementing one w-window readout produces ONE
    orientation across every split. The profile is therefore printed at
    the single orientation the whole pool is read at, and the bins now
    reproduce the overall by construction (asserted below)."""
    if not eps:
        return float("nan")
    h = sum((win_parity(e, w) ^ flip) == e["odd"] for e in eps)
    return h / len(eps)


def orient(eps, w):
    """The orientation em() picks for the WHOLE population: 1 = flipped."""
    h = sum(win_parity(e, w) == e["odd"] for e in eps)
    return int(h / max(len(eps), 1) < 0.5)


def part_b():
    print("PART B - what a HIGH gate_par_run certifies, and what it does "
          "not\n")
    rng = random.Random(LAW_SEED)
    law = [draw_run(rng) for _ in range(N_LAW)]
    rng = random.Random(LAW_SEED)
    term = [draw_term(rng) for _ in range(N_LAW)]
    pool = [{"p": e["p"], "c": e["c"], "odd": e["c"] % 2,
             "pos": [i for i, t in enumerate(e["ctx"]) if t == "<mark>"],
             "span": e["p"] - e["ctx"].index("<mark>")}
            for e in par_running_eval_episodes(PAR_RUN_SEED, GATE_N)]
    pools = {k: par_eval_episodes(777 + PAR_SEED_OFF + k, k, GATE_N)
             for k in par_gate_ks(K_HI)}

    def crit_pairmin(w):
        ems = []
        for k in par_gate_ks(K_HI):
            h = sum((sum(1 for i, t in enumerate(e["ctx"])
                         if t == "<mark>" and i >= PAR_BODY - w) % 2)
                    == e["k"] % 2 for e in pools[k])
            ems.append(h / GATE_N)
        return max(min(ems), min(1 - x for x in ems))

    span_ = PAR_RUN_P_HI - PAR_RUN_P_LO + 1
    print(f"    Trailing-window-w parity, best orientation. LAW columns "
          f"are {N_LAW} draws at seed {LAW_SEED}; POOL is the exact "
          f"seed-{PAR_RUN_SEED}\n    gate_par_run pool (n={GATE_N}, the "
          f"one the trainer scores); CRITERION is the same readout's "
          f"pair-min over cells "
          f"{par_gate_ks(K_HI)}\n    — i.e. what that same reader would "
          f"score as `gate_par`.\n")
    print(f"      {'w':>5s} {'P(p<=w)':>8s} {'RUN law':>8s} "
          f"{'RUN pool':>9s} {'TERM law':>9s} {'CRITERION':>10s}   "
          f"vs the HIGH bar")
    for w in WINS:
        cov = max(0, min(span_, w - PAR_RUN_P_LO + 1)) / span_
        r, p, t, c = (em(law, w), em(pool, w), em(term, w),
                      crit_pairmin(w))
        flag = "  CLEARS HIGH on the pool, worth %.4f at the criterion" \
            % c if p >= HIGH else ""
        print(f"      {w:5d} {cov:8.3f} {r:8.4f} {p:9.4f} {t:9.4f} "
              f"{c:10.4f}{flag}")
    print(f"      (w = {PAR_RUN_P_HI} is printed as the calibration row, "
          f"not as a shortcut: it covers the whole prefix on 100% of the "
          f"running law\n       and misses only content position 0 of "
          f"the {PAR_BODY}-token criterion body — it IS the task on both "
          f"surfaces, like w = {PAR_BODY} at 1.0000.)")
    print(f"\n    THE CONFOUND, stated in one line: a w = 320 trailing "
          f"window scores {em(pool, 320):.4f} on the gate_par_run pool — "
          f"clearing the pre-stated\n    HIGH >= {HIGH} bar — while the "
          f"SAME reader scores {crit_pairmin(320):.4f} pair-min at the "
          f"frozen criterion cells, i.e. nothing. "
          f"gate_par_run >= {HIGH}\n    therefore certifies 'counts over "
          f"a trailing window of roughly >= 320 tokens' and NOT 'running "
          f"parity acquired'.\n    Excess over chance on the two train "
          f"laws at w=320: running {em(law, 320) - 0.5:+.4f} vs terminal "
          f"{em(term, 320) - 0.5:+.4f}\n    ({(em(law, 320) - 0.5) / (em(term, 320) - 0.5):.1f}x) "
          f"— the running law rewards bounded-window counting far more "
          f"than the law the controls already train.\n")

    # the SPAN profile: the new logged keys, and what a window reader
    # does to them
    print(f"    THE SPAN PROFILE (p7/gates.py `gate_par_run_s1..s4`, "
          f"added by this fix pass). span = p - (first marker position) "
          f"is the\n    reach a reader must cover to see every marker; a "
          f"w-window is exact exactly when w >= span. Quartiles are cut "
          f"on the POOL's\n    own spans, exactly as the trainer cuts "
          f"them (PAR_RUN_SPAN_QS = {PAR_RUN_SPAN_QS}).\n")
    spans = sorted(e["span"] for e in pool)
    cuts = [spans[int(q * len(spans)) - 1] for q in PAR_RUN_SPAN_QS]
    bins, lo, labels = [], None, []
    for i, hi in enumerate(cuts + [None]):
        bins.append([e for e in pool
                     if (lo is None or e["span"] > lo)
                     and (hi is None or e["span"] <= hi)])
        labels.append(f"s{i + 1} span in ({'-inf' if lo is None else lo}, "
                      f"{'inf' if hi is None else hi}]")
        lo = hi
    print(f"    Every row is printed at ONE orientation — the one the "
          f"whole pool is read at — because the trainer's "
          f"gate_par_run_s{{i}}\n    keys have no orientation freedom "
          f"(raw hits/n). The four bins therefore reproduce the overall "
          f"EM exactly (asserted).\n")
    print(f"      {'reader':<22s} " + " ".join(f"{lab.split()[0]:>8s}"
                                               for lab in labels)
          + f" {'overall':>9s} {'orient':>8s}   shape")
    for w in WINS:
        fl = orient(pool, w)
        vals = [em_at(b, w, fl) for b in bins]
        ov = em_at(pool, w, fl)
        assert abs(ov - em(pool, w)) < 1e-12
        assert abs(sum(v * len(b) for v, b in zip(vals, bins))
                   / len(pool) - ov) < 1e-12
        shape = "FLAT" if vals[0] - vals[-1] < 0.10 else \
            f"declines {vals[0] - vals[-1]:.3f} from s1 to s4"
        print(f"      window-{w:<15d} "
              + " ".join(f"{v:8.4f}" for v in vals)
              + f" {ov:9.4f} {'flipped' if fl else 'as-is':>8s}"
              + f"   {shape}")
    for lab, b in zip(labels, bins):
        print(f"      {lab}: n={len(b)}")
    print(f"\n    A whole-prefix counter is FLAT across s1..s4 at 1.000; "
          f"every trailing window narrower than the widest span declines. "
          f"That\n    is the diagnostic §A5C.1 registers beside the "
          f"overall EM. It does not make the pool able to certify a "
          f"384-token counter —\n    NO sub-population can, because "
          f"p <= {PAR_RUN_P_HI} < {PAR_BODY} everywhere in the running "
          f"law — which is exactly why §A5C.3 moves the "
          f"pool-changing\n    R3 branch onto the CRITERION side "
          f"({{7,8}} pair-min, audited ceiling 0.5117 in "
          f"par_curriculum_shortcuts.txt PART C).\n")


# --------------------------------------------------------------- PART C

def part_c():
    print("PART C - the gate cost on the axis Amendment 5 named\n")
    pool = par_running_eval_episodes(PAR_RUN_SEED, GATE_N)
    ks = par_gate_ks(K_HI)
    xr = _family_tensors(pool, "cpu")[0]
    shapes = {}
    for k in ks:
        shapes[k] = tuple(_family_tensors(
            par_eval_episodes(777 + PAR_SEED_OFF + k, k, GATE_N),
            "cpu")[0].shape)
    lens = sorted(len(e["ctx"]) + len(e["probe"]) for e in pool)
    mean = sum(lens) / len(lens)
    print(f"    p7/gates.py::_pad_tensors builds x = "
          f"torch.zeros((len(seqs), PAD_T)) with PAD_T = {PAD_T}: every "
          f"gate episode is\n    FIXED-padded, so a forward costs the "
          f"same whatever the episode's true length.")
    print(f"      criterion cell tensors  " + " ".join(
        f"k={k}:{shapes[k]}" for k in ks) + "   (true lens 388)")
    print(f"      gate_par_run tensor     {tuple(xr.shape)}"
          f"   (true lens {lens[0]}/{mean:.1f}/{lens[-1]})")
    fwd_base, fwd_run = GATE_N * PAD_T * len(ks), GATE_N * PAD_T
    diag = GATE_N * PAD_T * len(PAR_DIAG_KS)
    tok_base = sum(sum(len(e["ctx"]) + len(e["probe"]) for e in
                       par_eval_episodes(777 + PAR_SEED_OFF + k, k,
                                         GATE_N)) for k in ks)
    tok_run = sum(lens)
    print(f"\n      {'quantity':<34s} {'criterion':>12s} "
          f"{'+gate_par_run':>14s} {'+{3,4} diag':>13s}")
    print(f"      {'FORWARD tokens (rows x PAD_T)':<34s} "
          f"{fwd_base:12d} {fwd_run:14d} {diag:13d}")
    print(f"      {'  as a fraction of the gate':<34s} "
          f"{'':>12s} {fwd_run / fwd_base:13.1%} "
          f"{diag / fwd_base:12.1%}")
    print(f"      {'CONTENT tokens (episode text)':<34s} "
          f"{tok_base:12d} {tok_run:14d} {'(same as fwd)':>13s}")
    print(f"      {'  as a fraction of the gate':<34s} "
          f"{'':>12s} {tok_run / tok_base:13.1%} {'+50.0%':>13s}")
    print(f"\n    Amendment 5 §A5.2/§A5.6 R2 carry '+64,871 tokens = "
          f"+16.3%' as gate_par_run's cost. That number is the CONTENT "
          f"count and it\n    reproduces exactly ({tok_run} tokens, "
          f"{tok_run / tok_base:+.1%}) — but it is not the gate's cost. "
          f"The forward cost is "
          f"{fwd_run / fwd_base:+.1%}: one extra n={GATE_N}\n    cell "
          f"against four, INDEPENDENT of row length. §A5.8 therefore "
          f"superseded a CORRECT panel figure ('~1/4 of the PAR gate') "
          f"with an\n    incorrect one. R2's ordering is unaffected: "
          f"{fwd_run / fwd_base:.1%} (Arm B) < {diag / fwd_base:.1%} "
          f"(Arm A) on both axes.\n")


# --------------------------------------------------------------- PART D

def part_d():
    print("PART D - the RP mechanism claim, re-scoped against the "
          "c-marginal\n")
    pc = defaultdict(float)
    for c in PAR_RUN_C_EVEN:
        pc[c] += 0.5 / len(PAR_RUN_C_EVEN)
    for c in PAR_RUN_C_ODD:
        pc[c] += 0.5 / len(PAR_RUN_C_ODD)
    pk = {k: 1 / (K_HI + 1) for k in range(K_HI + 1)}
    rng = random.Random(LAW_SEED)
    drawn = [make_par_running_episode(rng)["c"] for _ in range(20000)]
    print(f"    running law c-marginal (exact, from PAR_RUN_C_EVEN / "
          f"PAR_RUN_C_ODD) vs the frozen D9 terminal law's k ~ "
          f"U{{0..{K_HI}}}:")
    print(f"      {'threshold':<12s} {'P(c <= t) running':>18s} "
          f"{'P(k <= t) terminal':>19s} {'drawn (20000)':>14s}")
    for t in (2, 4, 6, 8, 10):
        print(f"      c <= {t:<7d} "
              f"{sum(v for c, v in pc.items() if c <= t):18.4f} "
              f"{sum(v for k, v in pk.items() if k <= t):19.4f} "
              f"{sum(1 for c in drawn if c <= t) / len(drawn):14.4f}")
    er = sum(c * v for c, v in pc.items())
    ek = sum(k * v for k, v in pk.items())
    print(f"      {'E[.]':<12s} {er:18.3f} {ek:19.3f} "
          f"{sum(drawn) / len(drawn):14.3f}")
    print(f"\n    RE-SCOPING (the RP critique's mandated repair, adopted "
          f"verbatim in §A5C.4): PAR-RP delivers REFUGE REMOVAL (the "
          f"constant\n    readout is 0.500 by construction, presence is "
          f"dead) plus PROBE-GEOMETRY VARIETY (the probe moves over "
          f"p ~ U{{{PAR_RUN_P_LO}..{PAR_RUN_P_HI}}} instead of\n    "
          f"sitting at 384). It is NOT a curriculum substitute on the "
          f"COUNT axis: P(c <= 4) = "
          f"{sum(v for c, v in pc.items() if c <= 4):.4f} on the running "
          f"law against P(k <= 4) =\n    "
          f"{sum(v for k, v in pk.items() if k <= 4):.4f} on the "
          f"terminal law the controls already train — the running law "
          f"gives LESS small-count exposure, not more, and its\n    mean "
          f"count is HIGHER ({er:.2f} vs {ek:.2f}). Any claim that Arm B "
          f"substitutes for Arm A's warm stage is unsupported by its own "
          f"draw law.\n    (The verifier reported 0.292 vs 0.294 here; "
          f"0.292 is the c-marginal of the DESIGNER'S ORIGINAL support "
          f"c|even ~ U{{0,2..16}},\n    which is not what shipped. The "
          f"shipped repaired law is further from the terminal marginal, "
          f"not closer — the finding stands, and\n    its numbers are "
          f"corrected here.)\n")


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
    part_d()
