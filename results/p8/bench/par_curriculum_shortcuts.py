"""PAR k-curriculum (vg3 PAR1): what every closed-form readout scores on
each stage's TRAINING window, what the criterion cells score (unchanged),
and what the stream really pays per step.

Why this exists. Amendment 2 item 3 diagnosed PAR as shortcut adoption,
not starvation, and named a k-curriculum as the leading remedy; the
panel's k-curriculum design then predicted a warm-stage shortcut family
max of "0.50 + noise" and its critic showed that claim rests on an
INCOMPLETE family — the committed shortcut audit
(results/p8/prereg/shortcut_audit.md, PAR section) already measured two
stronger probes the design omitted: bounded-suffix-window counting
(w=288 -> 0.587 on the full law) and fitted position classifiers
(first 0.535 / last 0.523). This file re-measures the FULL audited
family on every curriculum window from the SHIPPED generator, so the
schedule's anti-shortcut claim is a measurement rather than a
prediction. Panel-round numbers have no standing until they appear here.

  PART A  the shipped schedule (data_tasks.par_stage_v1) and the
          exposure each phase buys at the measured answers/step.
  PART B  the FULL closed-form family on EVERY training window —
          constants, parity(ep_len), marker-presence, parity(band-count),
          parity(last-marker position), the BOUNDED SUFFIX WINDOW family
          w in {96,192,288} (+ w=384, which IS the task), and FITTED
          first/last position classifiers (fit and test on disjoint
          draws). The honest warm-stage family max is restated here.
  PART C  the EVAL side: the same family's pair-min on the frozen
          criterion cells. The curriculum adds no eval distribution, so
          this is invariant across phases — and it is what makes the
          paired-cell cap hold at every phase. CORRECTED 2026-08-17 (vg3
          PAR verifier, minor finding 4): every deterministic row is now
          printed at the SAME orientation its pair-min is taken at, and
          the per-pair ceilings {3,4} / {7,8} / {15,16} are printed
          because §A5C.3 binds the R3 pool-change branch to the {7,8}
          pair.
  PART D  MEASURED supervision economics through the real ParStreamer,
          per curriculum phase (the packed-U lesson). NOTE: this
          replaces the design's "LM packed survival" measurement, which
          names a lane that does not exist — in --data par EVERY row is
          episode-aligned (ParStreamer.batch), so there is no packed
          buffer and no severing to survive.
  PART E  frozen PAR eval-pool byte-identity shas, plain and unary
          (Amendment-2 procedure), pinned as a regression in
          p7/test_tasks.py::test_par_eval_pool_bytes.

Run: PYTHONPATH=. python results/p8/bench/par_curriculum_shortcuts.py
(CPU, ~3 min). Every seed and draw count is a module constant, printed
with its number.
"""
import hashlib
import os
import random
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from p7.data_tasks import (PAR_BAND, PAR_BODY, PAR_DIAG_KS, PAR_RAMP_END,
                           PAR_WARM_END, PAR_WARM_HI, PAR_WARM_LO,
                           ParStreamer, make_par_episode,
                           par_eval_episodes, par_stage_v1)
from p7.gates import PAR_SEED_OFF, par_gate_ks

# ------------------------------------------------------------- constants
GATE_N = 256                  # p7/gates.py --gate-n, phase-wide
K_HI = 16                     # the binding D9 trained range
N_FIT = 20000                 # train draws per window, fitted classifiers
N_TEST = 20000                # disjoint test draws per window
STAGE_SEED = 4242             # PINNED
ECON_SEED = 7                 # ff_severing_survival.py's ECON_SEED
NBATCH = 600                  # steps replayed per economics cell
B, T = 16, 512                # the §A3 training geometry
CAP = 48000                   # the §A3 protocol budget
WINDOWS = (96, 192, 288, PAR_BODY)     # bounded suffix windows
POS_BIN = 8                   # position-classifier bin width
CELLS = (0, 1, 3, 4, 7, 8, 15, 16, 23, 24, 31, 32, 47, 48, 63, 64)


def marks(ep):
    return [i for i, t in enumerate(ep["ctx"]) if t == "<mark>"]


def det_readouts(ep):
    """Every DETERMINISTIC closed-form readout, as a predicted parity bit
    (1 = odd). Gold = ep["k"] % 2."""
    pos = marks(ep)
    out = {
        "constant-even": 0,
        "constant-odd": 1,
        "parity(ep_len)": ep["ep_len"] % 2,
        "marker-presence": int(bool(pos)),
        "parity(last-mark-pos)": (pos[-1] % 2) if pos else 0,
        "parity(band-count)": sum(1 for i in pos
                                  if i >= PAR_BODY - PAR_BAND) % 2,
    }
    for w in WINDOWS:
        out[f"parity(window-{w})"] = sum(1 for i in pos
                                         if i >= PAR_BODY - w) % 2
    return out


def fit_features(ep):
    """Feature tuples for the FITTED classifiers (the audit's convention:
    fit on one draw set, report EM on a disjoint one)."""
    pos = marks(ep)
    out = {"fit:first-pos": ((pos[0] // POS_BIN) if pos else -1,),
           "fit:last-pos": ((pos[-1] // POS_BIN) if pos else -1,)}
    for w in WINDOWS[:-1]:
        out[f"fit:window-{w}-count"] = (sum(1 for i in pos
                                            if i >= PAR_BODY - w),)
    return out


def family_table(draw, n_fit=N_FIT, n_test=N_TEST, seed=STAGE_SEED):
    """{readout: score} on one distribution. Deterministic readouts are
    reported at their BEST ORIENTATION (max(EM, 1-EM)) — a shortcut is
    free to flip its output, so the orientation-optimal value is the
    honest ceiling; fitted classifiers are held-out EM."""
    rng = random.Random(seed)
    fit = [draw(rng) for _ in range(n_fit)]
    test = [draw(rng) for _ in range(n_test)]
    res, raw = {}, {}
    for k in det_readouts(fit[0]):
        hits = sum(det_readouts(e)[k] == e["k"] % 2 for e in test)
        raw[k] = hits / len(test)
        res[k] = max(raw[k], 1 - raw[k])
    tables = {k: defaultdict(lambda: [0, 0]) for k in fit_features(fit[0])}
    for e in fit:
        f = fit_features(e)
        for k, key in f.items():
            tables[k][key][e["k"] % 2] += 1
    for k, tab in tables.items():
        hits = 0
        for e in test:
            c = tab.get(fit_features(e)[k])
            hits += (0 if (c is None or c[0] >= c[1]) else 1) == e["k"] % 2
        res[k] = raw[k] = hits / len(test)
    return res, raw


ORDER = (["constant-even", "constant-odd", "parity(ep_len)",
          "marker-presence", "parity(band-count)",
          "parity(last-mark-pos)"]
         + [f"parity(window-{w})" for w in WINDOWS]
         + ["fit:first-pos", "fit:last-pos"]
         + [f"fit:window-{w}-count" for w in WINDOWS[:-1]])
# w = PAR_BODY IS the task (count every marker), not a shortcut — it is
# printed for calibration and excluded from the family max, exactly as
# `keyed-oracle` is in the FF table.
TASK_READOUTS = {f"parity(window-{PAR_BODY})"}


# --------------------------------------------------------------- PART A

def part_a():
    print("PART A - the shipped k-curriculum schedule "
          "(data_tasks.par_stage_v1)\n")
    print(f"    warm   it <  {PAR_WARM_END:<6d} k ~ U{{{PAR_WARM_LO}.."
          f"{PAR_WARM_HI}}}   (2 even + 2 odd values: BOTH constants "
          "pinned at 0.500 on-train;")
    print(f"           k_lo = {PAR_WARM_LO} is the anti-presence "
          "mechanism — every episode carries markers, so the presence")
    print("           readout degenerates to a constant instead of "
          "scoring 1.000, which is what a naive U{0..1} warm stage "
          "would teach)")
    print(f"    ramp   it <  {PAR_RAMP_END:<6d} k ~ U{{{PAR_WARM_LO}.."
          f"hi(it)}}, hi = {PAR_WARM_HI} + round({K_HI - PAR_WARM_HI} * "
          f"(it - {PAR_WARM_END}) / {PAR_RAMP_END - PAR_WARM_END})")
    print(f"    frozen it >= {PAR_RAMP_END:<6d} k ~ U{{0..{K_HI}}}  = the "
          "BINDING D9 law, verbatim, for the last "
          f"{CAP - PAR_RAMP_END} of a {CAP} cap")
    print("\n    realized window at it "
          + " / ".join(str(i) for i in (0, PAR_WARM_END, 12000,
                                        PAR_RAMP_END, CAP)) + ":  "
          + " / ".join(str(par_stage_v1(i, K_HI))
                       for i in (0, PAR_WARM_END, 12000, PAR_RAMP_END,
                                 CAP)))
    print(f"    diagnostic cells logged while the flag is on: "
          f"gate_par_k{PAR_DIAG_KS[0]}/gate_par_k{PAR_DIAG_KS[1]} "
          f"(seeds {777 + PAR_SEED_OFF + PAR_DIAG_KS[0]}/"
          f"{777 + PAR_SEED_OFF + PAR_DIAG_KS[1]}, already-registered "
          "§4.3 curve cells; logged, never gating)")
    crit_ks = par_gate_ks(K_HI)
    tok = {}
    for k in set(crit_ks) | set(PAR_DIAG_KS):
        eps = par_eval_episodes(777 + PAR_SEED_OFF + k, k, GATE_N)
        tok[k] = sum(len(e["ctx"]) + len(e["probe"]) for e in eps)
    base = sum(tok[k] for k in crit_ks)
    add = sum(tok[k] for k in PAR_DIAG_KS if k not in crit_ks)
    print(f"    GATE-COST DELTA, counted not estimated: the criterion "
          f"gate is {len(crit_ks)} cells x n={GATE_N} = {base} forward "
          f"tokens; the two diagnostic\n    cells add {add} "
          f"({add / base:+.1%}) — every PAR episode is the same length, "
          f"so the delta is exactly 2/{len(crit_ks)} of the PAR gate at "
          f"cadence 500.\n    First-row measured wall supersedes this "
          f"arithmetic as usual.\n")


# --------------------------------------------------------------- PART B

def window_draw(lo, hi):
    return lambda rng: make_par_episode(rng, k_hi=hi, k_lo=lo)


def part_b():
    print(f"PART B - the FULL audited closed-form family on EVERY "
          f"training window\n    (fit {N_FIT} / test {N_TEST} draws per "
          f"window, seed {STAGE_SEED} — PINNED; deterministic readouts "
          f"at best orientation)\n")
    stages = [("warm  U{2..5}", (PAR_WARM_LO, PAR_WARM_HI))]
    stages += [(f"ramp  U{{2..{hi}}}", (PAR_WARM_LO, hi))
               for hi in range(PAR_WARM_HI + 1, K_HI + 1)]
    stages += [(f"final U{{0..{K_HI}}}", (0, K_HI))]
    cols = [r for r in ORDER if r not in TASK_READOUTS]
    print("    Degeneracies to read with the table (all exact, not "
          "coincidence): ep_len is constant 390, so parity(ep_len) IS "
          "constant-even;\n    on any window with k_lo >= 1 every "
          "episode carries markers, so marker-presence IS constant-odd; "
          "and the D9 band [288, 383]\n    IS the 96-token suffix "
          "window, so parity(band-count) == parity(window-96).\n")
    print(f"    {'window':<16s} " + " ".join(f"{r[:13]:>13s}"
                                             for r in ORDER))
    tabs = {}
    for label, (lo, hi) in stages:
        res, _raw = family_table(window_draw(lo, hi))
        tabs[label] = res
        print(f"    {label:<16s} " + " ".join(f"{res[r]:13.4f}"
                                              for r in ORDER))
    print(f"\n    {'window':<16s} {'family max':>11s}  "
          f"{'argmax':<24s} {'constants':>10s} {'presence':>9s}")
    for label, _w in stages:
        res = tabs[label]
        best = max(cols, key=lambda r: res[r])
        print(f"    {label:<16s} {res[best]:11.4f}  {best:<24s} "
              f"{max(res['constant-even'], res['constant-odd']):10.4f} "
              f"{res['marker-presence']:9.4f}")
    warm = tabs["warm  U{2..5}"]
    wbest = max(cols, key=lambda r: warm[r])
    fin = tabs[f"final U{{0..{K_HI}}}"]
    print(f"\n    HONEST RESTATEMENT (the k-curriculum critic's repair). "
          f"The design claimed a warm-stage family max of\n    "
          f"'0.50 + noise' from a 6-member family. On the FULL audited "
          f"family the warm max is {warm[wbest]:.4f} "
          f"({wbest}) —\n    bounded-suffix-window counting is "
          f"quasi-counting, not a positional trick, and it is the "
          f"strongest\n    thing ANY window teaches. What the design "
          f"got right survives: both constants are pinned at "
          f"{max(warm['constant-even'], warm['constant-odd']):.4f} on "
          f"the\n    warm window (2 even + 2 odd values) and presence is "
          f"dead at {warm['marker-presence']:.4f} because k_lo = 2 "
          f"means every\n    episode carries markers. The ramp's "
          f"constant transient peaks at "
          f"{max(max(tabs[l]['constant-even'], tabs[l]['constant-odd']) for l, _ in stages):.4f} "
          f"(hi = 6, 3/5 of the window) and\n    the final law is the "
          f"vg1 distribution verbatim: constants "
          f"{max(fin['constant-even'], fin['constant-odd']):.4f} "
          f"(= 9/17), presence "
          f"{fin['marker-presence']:.4f}.\n")
    print(f"    Why a w < {PAR_BODY} counter cannot become a criterion "
          f"pass: it must resolve k to +-1 at the {K_HI}-marker cells to "
          f"clear\n    0.9, i.e. count the WHOLE body — w = {PAR_BODY} "
          f"scores {tabs['warm  U{2..5}'][f'parity(window-{PAR_BODY})']:.4f} "
          f"on the warm window and IS the task. PART C measures what the "
          f"family\n    actually scores at the criterion. NAMED FAILURE "
          f"SIGNATURE (new, from this table): a warm-taught bounded "
          f"counter\n    shows up as {{3,4}} passing while {{15,16}} "
          f"sticks near 0.6 — read it as the bounded-window basin, not "
          f"as progress.\n")
    return tabs


# --------------------------------------------------------------- PART C

def part_c():
    print("PART C - the EVAL side: the same family's pair-min on the "
          f"FROZEN criterion cells (n={GATE_N})\n")
    ks = par_gate_ks(K_HI)
    pools = {k: par_eval_episodes(777 + PAR_SEED_OFF + k, k, GATE_N)
             for k in ks}
    print(f"    criterion cells {ks}, seeds "
          f"{[777 + PAR_SEED_OFF + k for k in ks]}, gate_par = min over "
          "cells (p7/gates.py::gate_par)")
    print("    A deterministic readout is free to flip its output, so "
          "each row is shown AT THE ORIENTATION THAT MAXIMISES ITS "
          "PAIR-MIN\n    (`orient` = `as-is` or `flipped`), and the "
          "gate_par column is then the min of the four cells PRINTED ON "
          "THAT ROW. The\n    committed version of this table printed "
          "the as-is cells beside the flipped pair-min, so the reported "
          "family max could not be\n    derived from the row a reader "
          "sees (vg3 PAR verifier, minor finding 4). Fitted rows have no "
          "free flip — the fit chose it.")
    print(f"      {'readout':<24s} " + " ".join(f"{'k=' + str(k):>8s}"
                                                for k in ks)
          + f" {'gate_par':>9s}  orient")
    worst = None
    for r in ORDER:
        if r.startswith("fit:"):
            continue
        ems = []
        for k in ks:
            eps = pools[k]
            hits = sum(det_readouts(e)[r] == e["k"] % 2 for e in eps)
            ems.append(max(hits / len(eps), 0.0))
        # a constant-orientation flip is free: take the better one and
        # print the CELLS of the orientation that produced it
        if min(1 - x for x in ems) > min(ems):
            ems, orient = [1 - x for x in ems], "flipped"
        else:
            orient = "as-is"
        g = min(ems)
        if r not in TASK_READOUTS:
            worst = (r, g) if worst is None or g > worst[1] else worst
        print(f"      {r:<24s} " + " ".join(f"{e:8.4f}" for e in ems)
              + f" {g:9.4f}  {orient}")
    # the FITTED classifiers, trained on the final-law TRAIN distribution
    # and applied to the frozen cells (a fitted readout has no free
    # orientation flip — the fit already chose it)
    rng = random.Random(STAGE_SEED)
    fit = [make_par_episode(rng, k_hi=K_HI) for _ in range(N_FIT)]
    tables = {k: defaultdict(lambda: [0, 0]) for k in fit_features(fit[0])}
    for e in fit:
        for k, key in fit_features(e).items():
            tables[k][key][e["k"] % 2] += 1
    for r in [x for x in ORDER if x.startswith("fit:")]:
        ems = []
        for k in ks:
            hits = 0
            for e in pools[k]:
                c = tables[r].get(fit_features(e)[r])
                hits += (0 if (c is None or c[0] >= c[1])
                         else 1) == e["k"] % 2
            ems.append(hits / GATE_N)
        g = min(ems)
        worst = (r, g) if worst is None or g > worst[1] else worst
        print(f"      {r:<24s} " + " ".join(f"{e:8.4f}" for e in ems)
              + f" {g:9.4f}  fit")
    print(f"\n    Family max at the criterion: {worst[1]:.4f} "
          f"({worst[0]}) vs the 0.9 bar — the paired-cell cap "
          f"(SH-P1)\n    holds, and it is INVARIANT across curriculum "
          f"phases because the curriculum adds no eval distribution: "
          f"the pools\n    above are byte-identical to vg1/vg2's (PART "
          f"E). Both constants score pair-min 0.000 by construction "
          f"(both parities\n    present at every pair) and presence "
          f"scores 0.000 at every pair except the already-flagged "
          f"presence-confounded {{0,1}}.\n")
    # PER-PAIR ceilings (vg3 PAR verifier fix pass, §A5C.3): the R3
    # branch that would shrink k_hi 16 -> 8 is now gated on the {7,8}
    # pair — the cells that WOULD BECOME the top load — so that pair
    # needs its own audited ceiling, and the two diagnostic cells {3,4}
    # do too (§A5.4's named failure signature is stated on them).
    print("    PER-PAIR ceilings (the same family, pair-min within one "
          "adjacent-parity pair). §A5C.3 binds the R3 pool-change branch\n"
          "    to the {7,8} pair, so it is the pair whose shortcut "
          "ceiling has to be on the record:")
    diag = {k: par_eval_episodes(777 + PAR_SEED_OFF + k, k, GATE_N)
            for k in PAR_DIAG_KS}
    allp = {**pools, **diag}
    for pair in (PAR_DIAG_KS, (7, 8), (15, 16)):
        best = (None, 0.0)
        for r in ORDER:
            if r in TASK_READOUTS:
                continue
            if r.startswith("fit:"):
                ems = []
                for k in pair:
                    hits = 0
                    for e in allp[k]:
                        c = tables[r].get(fit_features(e)[r])
                        hits += (0 if (c is None or c[0] >= c[1])
                                 else 1) == e["k"] % 2
                    ems.append(hits / GATE_N)
                g = min(ems)
            else:
                ems = [sum(det_readouts(e)[r] == e["k"] % 2
                           for e in allp[k]) / GATE_N for k in pair]
                g = max(min(ems), min(1 - x for x in ems))
            if g > best[1]:
                best = (r, g)
        print(f"      pair {str(tuple(pair)):<8s} family max "
              f"{best[1]:.4f}  ({best[0]}) vs the 0.9 bar")
    print()


# --------------------------------------------------------------- PART D

def econ(running_frac=0.0, window=None, seed=ECON_SEED, nbatch=NBATCH):
    """Realized supervision per optimizer step, by replaying the REAL
    ParStreamer.batch() — the call train.py makes — and counting the
    mask the trainer multiplies in. `window` applies a curriculum
    k-window."""
    s = ParStreamer(seed, running_frac=running_frac)
    if window is not None:
        s.set_k_window(*window)
    par_ans = lm_tok = par_rows = lm_rows = term = run = 0
    for _ in range(nbatch):
        _x, _y, m = s.batch(B, T, "cpu")
        for b in range(B):
            tot = int(m[b].sum())
            if tot == 1:
                par_rows += 1
                par_ans += 1
                if int(m[b].argmax()) == 387:      # the terminal answer
                    term += 1                      # (ids index 388)
                else:
                    run += 1
            else:
                lm_rows += 1
                lm_tok += tot
    return {"par_answers/step": par_ans / nbatch,
            "terminal/step": term / nbatch, "running/step": run / nbatch,
            "lm_tokens/step": lm_tok / nbatch,
            "par_rows/step": par_rows / nbatch,
            "lm_rows/step": lm_rows / nbatch,
            "par_eps_per_cap": par_rows / nbatch * CAP}


def part_d():
    print("PART D - MEASURED supervision economics through the real "
          f"ParStreamer (B={B}, T={T}, {NBATCH} steps, seed "
          f"{ECON_SEED})\n")
    print("    NOTE (the k-curriculum critic's repair): the design's "
          "'LM packed survival, stage-invariant' names a lane that")
    print("    does NOT exist. In --data par every row is "
          "episode-aligned, including the LM filler rows (D10, "
          "ParStreamer.batch),")
    print("    so there is no packed buffer, no O2 severing mask and "
          "nothing to survive: every drawn PAR answer reaches the loss")
    print("    (survival 1.000). The LM lane here is short aligned rows, "
          "not the 405-token/step packed lane of umix/ffmix.\n")
    print(f"    {'phase (window)':<26s} {'PAR ans/step':>12s} "
          f"{'PAR rows/step':>14s} {'LM tok/step':>12s} "
          f"{'LM rows/step':>13s} {'PAR eps/48k':>12s}")
    cells = [("frozen law (0, 16)", (0, K_HI)),
             (f"warm ({PAR_WARM_LO}, {PAR_WARM_HI})",
              (PAR_WARM_LO, PAR_WARM_HI)),
             ("ramp mid (2, 11)", par_stage_v1(12000, K_HI)),
             ("ramp end (2, 16)", par_stage_v1(PAR_RAMP_END - 1, K_HI))]
    rows = {}
    for label, w in cells:
        e = econ(window=w)
        rows[label] = e
        print(f"    {label:<26s} {e['par_answers/step']:12.2f} "
              f"{e['par_rows/step']:14.2f} {e['lm_tokens/step']:12.1f} "
              f"{e['lm_rows/step']:13.2f} {e['par_eps_per_cap']:12.0f}")
    base = rows["frozen law (0, 16)"]["par_answers/step"]
    spread = max(abs(r["par_answers/step"] - base) for r in rows.values())
    assert all(abs(r["par_answers/step"] - r["par_rows/step"]) < 1e-9
               for r in rows.values())
    print(f"\n    SURVIVAL 1.000, executable: PAR answers/step == PAR "
          f"rows/step in every cell above (one supervised token per "
          f"row, and\n    the aligned lane never severs one), against "
          f"the draw expectation B x par_frac = {B} x 0.75 = "
          f"{B * 0.75:.1f}; the +-{spread:.2f} spread across\n    cells "
          f"is binomial draw noise at {NBATCH} steps, not a lane "
          f"effect. Stage-invariance: the k-window changes WHICH k is "
          f"drawn,\n    never how many episodes or supervised tokens, "
          f"so the curriculum is density-neutral by construction and "
          f"measured to be so.")
    print(f"\n    Exposure the schedule buys (the calibration number "
          f"the FF wave's stage re-cut turned on): warm "
          f"{PAR_WARM_END} steps ~ "
          f"{PAR_WARM_END * base / 1000:.0f}k supervised answers; ramp "
          f"{PAR_RAMP_END - PAR_WARM_END} steps ~ "
          f"{(PAR_RAMP_END - PAR_WARM_END) * base / 1000:.0f}k;\n    "
          f"frozen law {CAP - PAR_RAMP_END} steps ~ "
          f"{(CAP - PAR_RAMP_END) * base / 1000:.0f}k. FLAGGED FOR THE "
          f"AMENDMENT: {PAR_WARM_END * base / 1000:.0f}k warm answers is "
          f"WELL BELOW the ~286k first-movement\n    precedent that "
          f"re-cut ffcur's S1 (umix gate_u_latest 0.054 @ 19k x 15.04 "
          f"answers/step, task_designs Amendment 2), and even the "
          f"design's\n    own pre-stated warm-doubling branch reaches "
          f"only {2 * PAR_WARM_END * base / 1000:.0f}k. The warm length "
          f"is the design's admitted guess; this is the measured "
          f"exchange\n    rate the coordinator needs to price it "
          f"against, and it is why the {{3,4}} diagnostic pair (the "
          f"end-of-warm read) is logged.\n")


# --------------------------------------------------------------- PART E

def pool_sha(eps):
    h = hashlib.sha256()
    for e in eps:
        h.update(repr([e["ctx"], e["probe"], e["answer"], e["k"],
                       e["last_mark_pos"], e["ep_len"]]).encode())
    return h.hexdigest()


def part_e():
    print("PART E - frozen PAR eval-pool byte identity (Amendment-2 "
          "procedure)\n")
    print(f"    sha256 over (ctx, probe, answer, k, last_mark_pos, "
          f"ep_len), n={GATE_N} per cell, seed = 777 + "
          f"{PAR_SEED_OFF} + k")
    gate = set(par_gate_ks(K_HI))
    for unary in (False, True):
        print(f"      --- unary_ref={unary}")
        for k in CELLS:
            seed = 777 + PAR_SEED_OFF + k
            mark = "  [gate cell]" if (k in gate and not unary) else ""
            print(f"      {seed} k={k:<2d} "
                  f"{pool_sha(par_eval_episodes(seed, k, GATE_N, unary_ref=unary))}"
                  f"{mark}")
    print("\n    Pinned as a regression in "
          "p7/test_tasks.py::test_par_eval_pool_bytes (PAR_POOL_SHAS / "
          "PAR_UNARY_POOL_SHAS).\n    Both vg3 PAR arms are TRAIN-lane "
          "changes: make_par_episode's k_lo reaches the draw path only "
          "(the eval path passes\n    k explicitly) and the running law "
          "is a separate generator on its own seed, so gate_par stays "
          "directly comparable\n    to vg1/vg2. Stream goldens (also "
          "pinned in test_tasks.py): the DEFAULT PAR stream is "
          "bit-exact through both arms.\n")


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
    part_d()
    part_e()
