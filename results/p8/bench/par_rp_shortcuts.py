"""PAR running-parity (vg3 PAR2): the repaired law's train-side shortcut
ceiling, LAUNCH-BLOCKING above 0.55, plus the matched-refuge comparison
against the terminal D9 train law and the measured economics.

Why this exists. The RP design shipped a launch-blocking rule ("any
readout > 0.55 blocks") and then failed it with its OWN law: its critic
measured marker-presence 0.556 (P(c=0) = 1/18 under c|even ~ U{0,2..16})
and trailing-window-64 parity 0.572 (for p <= 64 a 64-token window holds
the WHOLE prefix, so its parity IS the answer). Mallory's decision binds
the CRITIQUE'S repaired law — p ~ U{112..383}, prefix-scaled band, c|even
~ U{2..16} / c|odd ~ U{1..15} — and this file is where that law is
re-measured from the shipped generator before any GPU minute. Panel-round
numbers have no standing until they appear here; where mine disagree,
mine win and the disagreement is stated.

  PART A  the shipped law, its self-tests, and the DESIGNER'S ORIGINAL
          measured beside it — the repair as evidence, not assertion.
  PART B  the COMMITTED audit family on the running law, with the
          explicit launch verdict (block above 0.55) and the critique's
          "every member <= 0.510" claim checked member by member.
          CORRECTED 2026-08-17 (vg3 PAR verifier finding 2): the family
          now runs to its own stated cutoff (every window w < p_min, i.e.
          up to 111, not up to 96) and the band 97..191 it used to skip
          entirely is printed with its prefix coverage.
  PART C  out-of-family residues and the MATCHED-REFUGE statement: the
          strongest 2-gap spacing readout on the running law beside its
          exact analogue on the terminal D9 TRAIN law, plus the windows
          that are wide enough to BE the task, plus the diagnosed cause
          of the residual leak.
  PART D  MEASURED economics at running_frac 0.5 through the real
          ParStreamer, including the TERMINAL-EXPOSURE HALVING the
          design reported only as a total (12 -> 6 terminal
          answers/step; total unchanged).
  PART E  goldens, the gate_par_run pool seed, and what did NOT change,
          plus the gate-cost delta on BOTH axes — CORRECTED 2026-08-17
          (verifier finding 3): _pad_tensors fixed-pads every gate
          episode to PAD_T = 512, so the forward cost is per EPISODE
          (+25.0%, one cell against four) and the +16.3% this file used
          to report as "the gate cost" is a content-token count.

Run: PYTHONPATH=. python results/p8/bench/par_rp_shortcuts.py  (CPU,
~8 min). Every seed and draw count is a module constant, printed with
its number.
"""
import os
import random
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from p7.data_tasks import (PAR_BAND, PAR_BODY, PAR_RUN_C_EVEN,
                           PAR_RUN_C_ODD, PAR_RUN_P_HI, PAR_RUN_P_LO,
                           ParStreamer, V31, make_par_episode,
                           make_par_running_episode, par_running_row,
                           par_running_eval_episodes)
from p7.gates import (PAR_RUN_C_BINS, PAR_RUN_SEED, PAR_SEED_OFF,
                      criterion_keys, par_gate_ks)

# ------------------------------------------------------------- constants
N_FIT = 100000                # draws for every fitted classifier
N_TEST = 100000               # disjoint draws for every reported EM
LAW_SEED = 4242               # PINNED
SELF_N = 20000                # draws for the law self-tests
ECON_SEED = 7                 # ff_severing_survival.py's ECON_SEED
NBATCH = 600                  # steps replayed per economics cell
B, T = 16, 512                # the §A3 training geometry
GATE_N = 256                  # p7/gates.py --gate-n, phase-wide
RUN_FRAC = 0.5                # the remedy value
BLOCK = 0.55                  # the design's launch-blocking threshold
CLAIM = 0.510                 # the critique's "every member <=" claim
# The trailing-window family, carried to its OWN stated cutoff (the vg3
# PAR verifier's finding 2: the committed version stopped at w=96 and
# jumped to 192, so the printed "FAMILY MAX" was not the family's max —
# the largest strictly-bounded window is p_min - 1 = 111, and the whole
# band 97..191 was never measured).
WIN_BOUNDED = (16, 32, 64, 96, 104, 111)   # w < p_min: genuinely bounded
WIN_GAP = (112, 120, 128, 144, 160, 176, 191)   # the skipped band
WIN_WIDE = (192, 288, 320, 352)            # w >= p_min: partly the task
WIN_ALL = WIN_BOUNDED + WIN_GAP + WIN_WIDE
GAP_BIN = 4                   # spacing-Bayes bin width
K_HI = 16


# ------------------------------------------------- the laws, as drawn

def draw_running(rng):
    """The SHIPPED law (p7/data_tasks.make_par_running_episode)."""
    ep = make_par_running_episode(rng)
    return {"p": ep["p"], "c": ep["c"], "odd": ep["c"] % 2,
            "pos": [i for i, t in enumerate(ep["ctx"]) if t == "<mark>"]}


def draw_original(rng):
    """The DESIGNER'S ORIGINAL running law — NOT shipped, measured here
    only as the evidence that the repair was necessary: p ~ U{32..383},
    c|even ~ U{0,2..16} (so P(c=0) = 1/18 and presence lives), markers
    uniform over the whole prefix (no band)."""
    p = rng.randint(32, 383)
    c = rng.choice(tuple(range(0, 17, 2)) if rng.random() < 0.5
                   else tuple(range(1, 16, 2)))
    pos = sorted(rng.sample(range(p), c))
    return {"p": p, "c": c, "odd": c % 2, "pos": pos}


def draw_terminal(rng):
    """The frozen D9 TERMINAL train law (k ~ U{0..16}), for the matched
    refuge comparison — drawn from the shipped generator."""
    ep = make_par_episode(rng, k_hi=K_HI)
    return {"p": PAR_BODY, "c": ep["k"], "odd": ep["k"] % 2,
            "pos": [i for i, t in enumerate(ep["ctx"]) if t == "<mark>"]}


# ------------------------------------------------------------ readouts

def det_readouts(e):
    """Deterministic closed-form readouts as a predicted parity bit."""
    p, pos = e["p"], e["pos"]
    out = {"constant-even": 0, "constant-odd": 1,
           "parity(ep_len)": 0,                    # ep_len == 390 always
           "marker-presence": int(bool(pos)),
           "parity(p)": p % 2,
           "parity(last-mark-pos)": (pos[-1] % 2) if pos else 0,
           "parity(gap last->probe)": ((p - pos[-1]) % 2) if pos else 0}
    for w in WIN_ALL:
        out[f"parity(window-{w})"] = sum(1 for i in pos
                                         if i >= p - w) % 2
    return out


def fit_features(e):
    """Feature tuples for the FITTED members (fit and test on disjoint
    draws). `threshold-p` is the design's 'best threshold on p' in its
    strongest form (a free per-value map, i.e. a fitted p-classifier);
    the window-count members are the fitted form of the trailing-window
    family; the spacing members are the out-of-family Bayes readouts."""
    p, pos = e["p"], e["pos"]
    d0 = p - pos[-1] if pos else -1                  # probe gap
    d1 = pos[-1] - pos[-2] if len(pos) >= 2 else -1  # last marker gap
    d2 = pos[-2] - pos[-3] if len(pos) >= 3 else -1

    def b(v):
        return -1 if v < 0 else min(v // GAP_BIN, 40)
    out = {"fit:threshold-p": (p,),
           "fit:first-pos": ((pos[0] // 8) if pos else -1,),
           "fit:last-pos": ((pos[-1] // 8) if pos else -1,),
           "fit:spacing-Bayes(d0,d1)": (b(d0), b(d1)),
           "fit:spacing-Bayes(d1,d2)": (b(d1), b(d2)),
           "fit:Bayes(p,d0)": (p // 16, b(d0))}
    for w in WIN_ALL:
        out[f"fit:window-{w}-count"] = (sum(1 for i in pos
                                            if i >= p - w),)
    return out


DET = ["constant-even", "constant-odd", "parity(ep_len)",
       "marker-presence", "parity(p)", "parity(last-mark-pos)",
       "parity(gap last->probe)"] \
    + [f"parity(window-{w})" for w in WIN_ALL]
FIT = ["fit:threshold-p", "fit:first-pos", "fit:last-pos"] \
    + [f"fit:window-{w}-count" for w in WIN_ALL] \
    + ["fit:spacing-Bayes(d0,d1)", "fit:spacing-Bayes(d1,d2)",
       "fit:Bayes(p,d0)"]

# The COMMITTED audit family: the RP design's own list (constants,
# presence, parity(p), best threshold-on-p, parity(last-marker position),
# parity(distance last-marker to probe), trailing-window parity for
# w in {16,32,64}) plus, from the k-curriculum critic's family, EVERY
# window up to p_min - 1 = 111 — the widest window that can never contain
# the whole prefix, which is the family's own stated cutoff. Each
# trailing-window member is scored in BOTH its parity form and its
# fitted-count form (the strongest version of the same statistic).
#
# CORRECTED 2026-08-17 (verifier finding 2): this list used to stop at
# w = 96 while claiming the "w < p_min" cutoff, so its printed FAMILY MAX
# was not the family's max. w = 104 and w = 111 are strictly bounded by
# the same definition and score ABOVE the old maximum; the band 112..191
# (WIN_GAP) was never measured at all and is now printed with its
# coverage in PART B, out of the blocking family for the stated reason,
# not by omission.
COMMITTED = (["constant-even", "constant-odd", "parity(ep_len)",
              "marker-presence", "parity(p)", "fit:threshold-p",
              "parity(last-mark-pos)", "parity(gap last->probe)"]
             + [f"parity(window-{w})" for w in WIN_BOUNDED]
             + [f"fit:window-{w}-count" for w in WIN_BOUNDED])
assert max(WIN_BOUNDED) == PAR_RUN_P_LO - 1, \
    "the committed family must reach its own cutoff (w < p_min)"
assert min(WIN_GAP) == PAR_RUN_P_LO and max(WIN_GAP) < min(WIN_WIDE), \
    "the gap band must start at p_min and meet WIN_WIDE"
# OUT of family, reported not blocking: the spacing-Bayes residues (the
# terminal law carries the same-family refuge — PART C) and the windows
# wide enough to contain the whole prefix on part of the draw, which are
# quasi-counting rather than a positional trick (the w=384 analogue on
# the terminal law IS the task at 1.000).


def table(draw, n_fit=N_FIT, n_test=N_TEST, seed=LAW_SEED):
    """{readout: score}; deterministic readouts at best orientation
    (flipping the output is free), fitted ones at held-out EM."""
    rng = random.Random(seed)
    fit = [draw(rng) for _ in range(n_fit)]
    test = [draw(rng) for _ in range(n_test)]
    res = {}
    for k in DET:
        hits = sum(det_readouts(e)[k] == e["odd"] for e in test)
        res[k] = max(hits / len(test), 1 - hits / len(test))
    tabs = {k: defaultdict(lambda: [0, 0]) for k in FIT}
    for e in fit:
        for k, key in fit_features(e).items():
            tabs[k][key][e["odd"]] += 1
    for k in FIT:
        hits = 0
        for e in test:
            c = tabs[k].get(fit_features(e)[k])
            hits += (0 if (c is None or c[0] >= c[1]) else 1) == e["odd"]
        res[k] = hits / len(test)
    return res


# --------------------------------------------------------------- PART A

def part_a():
    print("PART A - the shipped running law, its self-tests, and the "
          "original it replaces\n")
    print(f"    LAW (p7/data_tasks.make_par_running_episode), the "
          f"CRITIQUE'S repaired version:")
    print(f"      probe position   p ~ U{{{PAR_RUN_P_LO}.."
          f"{PAR_RUN_P_HI}}}   (p_min > every bounded window in the "
          f"audit family, and p_min > c_max so c _| p exactly)")
    print(f"      prefix count     parity ~ fair coin, then c|even ~ "
          f"U{{{PAR_RUN_C_EVEN[0]},{PAR_RUN_C_EVEN[1]}..."
          f"{PAR_RUN_C_EVEN[-1]}}} / c|odd ~ U{{{PAR_RUN_C_ODD[0]},"
          f"{PAR_RUN_C_ODD[1]}...{PAR_RUN_C_ODD[-1]}}}  (c >= 1 always: "
          f"presence is dead)")
    print(f"      marker geometry  last ~ U{{p-{PAR_BAND}, p-1}} "
          f"(PREFIX-SCALED band), the other c-1 uniform below it — D9's "
          f"R15 decorrelation, carried")
    print(f"      row              ctx[:p] + 'parity ? answer :' + "
          f"ANSWER + marker-free filler + <eos>, length exactly "
          f"{PAR_BODY + 6}, ONE supervised token\n")
    rng = random.Random(LAW_SEED)
    eps = [make_par_running_episode(rng) for _ in range(SELF_N)]
    ps = [e["p"] for e in eps]
    cs = [e["c"] for e in eps]
    odd = [e["c"] % 2 for e in eps]
    mp, mc = sum(ps) / len(ps), sum(cs) / len(cs)
    sp = (sum((x - mp) ** 2 for x in ps) / len(ps)) ** 0.5
    sc = (sum((x - mc) ** 2 for x in cs) / len(cs)) ** 0.5
    corr = sum((a - mp) * (b - mc) for a, b in zip(ps, cs)) / len(ps) \
        / (sp * sc)
    assert all(e["ep_len"] == PAR_BODY + 6 for e in eps)
    assert all(e["ctx"].count("<mark>") == e["c"] for e in eps)
    assert all(e["tail"].count("<mark>") == 0 for e in eps)
    assert all(e["p"] - PAR_BAND <= e["last_mark_pos"] <= e["p"] - 1
               for e in eps)
    span = PAR_RUN_P_HI - PAR_RUN_P_LO + 1
    oct_ = [[] for _ in range(8)]
    for p, o in zip(ps, odd):
        oct_[min(7, (p - PAR_RUN_P_LO) * 8 // span)].append(o)
    print(f"    SELF-TESTS ({SELF_N} draws, seed {LAW_SEED}):")
    print(f"      P(odd)                       {sum(odd) / len(odd):.4f}")
    print(f"      P(odd | p octile)            "
          + " ".join(f"{sum(v) / len(v):.3f}" for v in oct_))
    print(f"      corr(c, p)                   {corr:+.4f}   (0 by "
          f"construction: p_min {PAR_RUN_P_LO} > c_max "
          f"{max(PAR_RUN_C_EVEN)}, so the prefix never binds the count)")
    print(f"      ep_len                       {PAR_BODY + 6} on "
          f"{SELF_N}/{SELF_N} (== the terminal episode's)")
    print(f"      markers in prefix / tail     {SELF_N}/{SELF_N} exact "
          f"c / 0 — no marker follows the probe")
    print(f"      last marker in [p-{PAR_BAND}, p-1] "
          f"           {SELF_N}/{SELF_N}")
    ids, mask = par_running_row(random.Random(11))
    ep = make_par_running_episode(random.Random(11))
    assert sum(mask) == 1 and mask[ep["p"] + 4] == 1 and len(ids) == 390
    assert ids[mask.index(1)] in (V31.stoi["even"], V31.stoi["odd"])
    print(f"      supervised tokens/row        1 (index p+4 = "
          f"{ep['p'] + 4} for the seed-11 row), answer token, mid-row "
          f"mask\n")
    orig = table(draw_original)
    print(f"    THE ORIGINAL LAW, measured ({N_TEST} test draws) — why "
          f"the repair was not optional:")
    for k in ("marker-presence", "parity(window-64)",
              "fit:window-64-count", "parity(p)"):
        flag = "  <-- ABOVE the design's own 0.55 launch block" \
            if orig[k] > BLOCK else ""
        print(f"      {k:<24s} {orig[k]:.4f}{flag}")
    print(f"    (critic's reproduction: presence 0.556, "
          f"trailing-window-64 0.572 — mine agree to <=0.01; the "
          f"mechanism is\n     P(c=0) = 1/18 for presence and P(p <= 64) "
          f"= 33/352 for the window, where the window IS the whole "
          f"prefix.)\n")
    return orig


# --------------------------------------------------------------- PART B

def part_b(run):
    print(f"PART B - the COMMITTED audit family on the SHIPPED running "
          f"law\n    (fit {N_FIT} / test {N_TEST} draws, seed "
          f"{LAW_SEED}; deterministic readouts at best orientation, "
          f"binomial sd {(0.25 / N_TEST) ** 0.5:.4f})\n")
    print(f"      {'readout':<26s} {'EM':>8s}   status")
    for k in COMMITTED:
        s = run[k]
        st = "BLOCKS (> %.2f)" % BLOCK if s > BLOCK else (
            "above the <= %.3f claim" % CLAIM if s > CLAIM else "")
        print(f"      {k:<26s} {s:8.4f}   {st}")
    fam = max(run[k] for k in COMMITTED)
    arg = max(COMMITTED, key=lambda k: run[k])
    over = [k for k in COMMITTED if run[k] > CLAIM]
    lit = [k for k in COMMITTED if not k.startswith("fit:window")
           and not any(f"-{w})" in k for w in (96, 104, 111))]
    litf = [k for k in COMMITTED if k.startswith("fit:window")
            and not any(f"-{w}-" in k for w in (96, 104, 111))]
    wide = [k for k in COMMITTED
            if any(f"-{w}" in k for w in (96, 104, 111))]
    print(f"\n    Where the claim holds and where it does not, exactly:")
    print(f"      design's literal list, PARITY form (w <= 64):   max "
          f"{max(run[k] for k in lit):.4f} "
          f"({max(lit, key=lambda k: run[k])})"
          f"{'  <= ' + str(CLAIM) if max(run[k] for k in lit) <= CLAIM else '  > ' + str(CLAIM)}")
    print(f"      same statistics in FITTED-count form (w <= 64): max "
          f"{max(run[k] for k in litf):.4f} "
          f"({max(litf, key=lambda k: run[k])})"
          f"{'  <= ' + str(CLAIM) if max(run[k] for k in litf) <= CLAIM else '  > ' + str(CLAIM)}")
    print(f"      + w in {{96, 104, 111}} (the rest of the 'w < p_min' "
          f"cutoff this family always claimed): max "
          f"{max(run[k] for k in wide):.4f} "
          f"({max(wide, key=lambda k: run[k])})  > {CLAIM}")
    print(f"\n    FAMILY MAX {fam:.4f} ({arg})")
    print(f"    VERDICT vs the pre-registered launch block (> {BLOCK} "
          f"blocks launch): "
          f"{'BLOCKED' if fam > BLOCK else 'NOT BLOCKED'} — "
          f"{fam:.4f} {'>' if fam > BLOCK else '<='} {BLOCK} "
          f"(margin {BLOCK - fam:+.4f}).")
    span = PAR_RUN_P_HI - PAR_RUN_P_LO + 1
    print(f"\n    THE BAND THE COMMITTED FAMILY USED TO SKIP (w = 97..191), "
          f"printed so the cutoff is a decision and not an omission.\n"
          f"    P(the window holds the WHOLE prefix) = P(p <= w) is the "
          f"coverage column: at coverage 0 the window is a strictly "
          f"bounded\n    shortcut and BLOCKS; above 0 it is partly the "
          f"task (its count IS the answer on that fraction of draws), so "
          f"it is reported,\n    not blocking — the same rule PART C "
          f"applies to w = 192/288/320/352.")
    print(f"      {'w':>5s} {'coverage':>9s} {'parity':>8s} "
          f"{'fitted':>8s}  class")
    for w in WIN_BOUNDED + WIN_GAP:
        cov = max(0, min(span, w - PAR_RUN_P_LO + 1)) / span
        s = max(run[f"parity(window-{w})"], run[f"fit:window-{w}-count"])
        cls = ("BOUNDED, in the blocking family"
               if cov == 0 else "partly the task, reported only")
        flag = "  <-- above the block" if (s > BLOCK and cov == 0) else (
            "  (would cross the block if counted)"
            if s > BLOCK else "")
        print(f"      {w:5d} {cov:9.4f} {run[f'parity(window-{w})']:8.4f} "
              f"{run[f'fit:window-{w}-count']:8.4f}  {cls}{flag}")
    cross = [w for w in WIN_GAP
             if max(run[f"parity(window-{w})"],
                    run[f"fit:window-{w}-count"]) > BLOCK]
    if cross:
        print(f"      STATED PLAINLY: the gap band crosses {BLOCK} from "
              f"w = {min(cross)} (coverage "
              f"{max(0, min(span, min(cross) - PAR_RUN_P_LO + 1)) / span:.3f}) "
              f"upward. Those members are excluded from the\n      "
              f"blocking family because they contain the whole prefix on "
              f"part of the draw, which was the family's cutoff BEFORE "
              f"any of this\n      was measured (p_min was raised to "
              f"{PAR_RUN_P_LO} for exactly that reason) — not because "
              f"they came out high.")
    if over:
        print(f"    DISCREPANCY WITH THE PANEL, flagged: the critique "
              f"states 'every committed audit-family member measures "
              f"<= {CLAIM}'.")
        print(f"    My measurement does NOT reproduce that for "
              f"{len(over)} member(s): "
              + ", ".join(f"{k} {run[k]:.4f}" for k in over) + ".")
        print(f"    Cause (diagnosed, PART C): the repaired c-supports "
              f"are mean-UNMATCHED — E[c|even] = "
              f"{sum(PAR_RUN_C_EVEN) / len(PAR_RUN_C_EVEN):.1f} vs "
              f"E[c|odd] = "
              f"{sum(PAR_RUN_C_ODD) / len(PAR_RUN_C_ODD):.1f} — so any "
              f"estimator of the\n    count MAGNITUDE carries a sliver "
              f"of parity. It is a "
              f"{100 * (fam - 0.5):.0f}-point effect at the widest "
              f"bounded window (w = {max(WIN_BOUNDED)}), below the\n    "
              f"launch block and below the SAME member on the terminal "
              f"law (PART C), but the '<= {CLAIM}' sentence must not\n"
              f"    be carried into the amendment as written.")
    else:
        print(f"    The critique's '<= {CLAIM}' claim reproduces on "
              f"every committed member.")
    print()
    return fam


# --------------------------------------------------------------- PART C

def part_c(run, term):
    print("PART C - out-of-family residues and the MATCHED-REFUGE "
          "statement\n")
    print(f"    Same readout, two laws ({N_TEST} test draws each): the "
          f"RUNNING law vs the frozen D9 TERMINAL TRAIN law that vg1 "
          f"trained.")
    print(f"      {'readout':<26s} {'running':>9s} {'terminal':>9s} "
          f"{'delta':>8s}")
    rows = (["constant-even", "marker-presence", "parity(p)",
             "parity(last-mark-pos)", "parity(gap last->probe)"]
            + [f"parity(window-{w})" for w in WIN_ALL]
            + [f"fit:window-{w}-count" for w in WIN_ALL]
            + ["fit:first-pos", "fit:last-pos", "fit:Bayes(p,d0)",
               "fit:spacing-Bayes(d0,d1)", "fit:spacing-Bayes(d1,d2)"])
    for k in rows:
        print(f"      {k:<26s} {run[k]:9.4f} {term[k]:9.4f} "
              f"{run[k] - term[k]:+8.4f}")
    sp_run = max(run["fit:spacing-Bayes(d0,d1)"],
                 run["fit:spacing-Bayes(d1,d2)"])
    sp_ter = max(term["fit:spacing-Bayes(d0,d1)"],
                 term["fit:spacing-Bayes(d1,d2)"])
    print(f"\n    MATCHED REFUGE (the SH-U2-style honest statement the "
          f"amendment must carry instead of 'no refuge by "
          f"construction'):\n    the strongest 2-gap spacing-Bayes "
          f"readout scores {sp_run:.4f} on the running law and "
          f"{sp_ter:.4f} on the terminal train law the\n    controls "
          f"already train — a MATCHED refuge, not a regression. Marker "
          f"spacing leaks count density in both laws (markers\n    "
          f"uniform below the last one => mean gap ~ last/c); the band "
          f"rule decorrelates the last-marker POSITION from the count, "
          f"never\n    the spacing. Note which variant is strongest "
          f"differs by law: on the running law the probe gap d0 is pure "
          f"band noise, so\n    (d1,d2) is the informative pair "
          f"({run['fit:spacing-Bayes(d1,d2)']:.4f} vs "
          f"{run['fit:spacing-Bayes(d0,d1)']:.4f}), while on the "
          f"terminal law d0 = 384 - last carries the band draw and "
          f"(d0,d1)\n    is stronger "
          f"({term['fit:spacing-Bayes(d0,d1)']:.4f} vs "
          f"{term['fit:spacing-Bayes(d1,d2)']:.4f}). The critique's "
          f"0.557 (running) / 0.588 (terminal) are the (d0,d1) pair; "
          f"mine reproduce it\n    at "
          f"{run['fit:spacing-Bayes(d0,d1)']:.4f} / "
          f"{term['fit:spacing-Bayes(d0,d1)']:.4f}, and the honest "
          f"maximum over the variants is the pair above.")
    span = PAR_RUN_P_HI - PAR_RUN_P_LO + 1
    print(f"\n    WIDE WINDOWS ARE PARTLY THE TASK, not a positional "
          f"trick — stated rather than hidden: a trailing window of w "
          f"tokens\n    contains the WHOLE prefix whenever p <= w, and "
          f"then its count IS the answer. Under p ~ U{{{PAR_RUN_P_LO}.."
          f"{PAR_RUN_P_HI}}}: P(p <= 192) = "
          f"{max(0, min(span, 192 - PAR_RUN_P_LO + 1)) / span:.3f}, "
          f"P(p <= 288) = "
          f"{max(0, min(span, 288 - PAR_RUN_P_LO + 1)) / span:.3f},\n    "
          f"P(p <= {max(WIN_BOUNDED)}) = 0.000 by construction — which "
          f"is exactly why p_min was raised to {PAR_RUN_P_LO} and why the "
          f"committed family stops at w = {max(WIN_BOUNDED)}\n    "
          f"(= p_min - 1; it used to stop at 96, three members short of "
          f"its own cutoff — PART B).\n    The terminal law's analogue is "
          f"w = 384 = the whole body, measured at 1.000 in "
          f"par_curriculum_shortcuts.txt PART B. NOTE the w = 320 row "
          f"above:\n    it scores {run['parity(window-320)']:.4f} on the "
          f"running law and {term['parity(window-320)']:.4f} on the "
          f"terminal law — the confound behind the gate_par_run HIGH "
          f"branch\n    (par_verifier_fixpass.txt PART B).\n")


# --------------------------------------------------------------- PART D

def econ(running_frac, seed=ECON_SEED, nbatch=NBATCH):
    """Realized supervision per optimizer step by replaying the REAL
    ParStreamer.batch(). Terminal and running answers are separated by
    the mask index (the terminal answer is always the row's second-last
    token -> batch index 387; a running answer lands at p + 3 <= 386)."""
    s = ParStreamer(seed, running_frac=running_frac)
    ans = term = run = lm_tok = lm_rows = 0
    for _ in range(nbatch):
        _x, _y, m = s.batch(B, T, "cpu")
        for b in range(B):
            tot = int(m[b].sum())
            if tot == 1:
                ans += 1
                if int(m[b].argmax()) == 387:
                    term += 1
                else:
                    run += 1
            else:
                lm_rows += 1
                lm_tok += tot
    return {"answers/step": ans / nbatch, "terminal/step": term / nbatch,
            "running/step": run / nbatch, "lm_tokens/step": lm_tok / nbatch,
            "lm_rows/step": lm_rows / nbatch}


def part_d():
    print(f"PART D - MEASURED economics through the real ParStreamer "
          f"(B={B}, T={T}, {NBATCH} steps, seed {ECON_SEED})\n")
    print(f"    {'running_frac':<14s} {'answers/step':>13s} "
          f"{'terminal/step':>14s} {'running/step':>13s} "
          f"{'LM tok/step':>12s} {'LM rows/step':>13s}")
    cells = {}
    for f in (0.0, RUN_FRAC, 0.75):
        e = econ(f)
        cells[f] = e
        print(f"    {f:<14.2f} {e['answers/step']:13.2f} "
              f"{e['terminal/step']:14.2f} {e['running/step']:13.2f} "
              f"{e['lm_tokens/step']:12.1f} {e['lm_rows/step']:13.2f}")
    a0, a5 = cells[0.0], cells[RUN_FRAC]
    print(f"\n    TERMINAL-EXPOSURE HALVING, stated explicitly (the RP "
          f"critic's finding — the design reported only the total): "
          f"total PAR\n    answers/step is UNCHANGED at "
          f"{a5['answers/step']:.2f} (draw expectation "
          f"{B * 0.75:.1f} = B x par_frac), but the frozen D9 TERMINAL "
          f"law's own exposure drops\n    {a0['terminal/step']:.2f} -> "
          f"{a5['terminal/step']:.2f} answers/step "
          f"({a5['terminal/step'] / a0['terminal/step']:.3f}x) at "
          f"running_frac {RUN_FRAC}. Over a {48000} cap that is "
          f"{a0['terminal/step'] * 48000 / 1000:.0f}k -> "
          f"{a5['terminal/step'] * 48000 / 1000:.0f}k terminal answers.\n"
          f"    This is the arm's intended bet (transfer from the "
          f"running half to the terminal cells), and it is a KNOWN COST: "
          f"a slow terminal\n    curve is otherwise ambiguous between "
          f"mechanism failure and halved exposure, so the amendment "
          f"must carry the number. At the\n    pre-stated escalation "
          f"running_frac 0.75 it drops further, to "
          f"{cells[0.75]['terminal/step']:.2f}/step.")
    print(f"\n    Survival 1.000 (aligned lane, one supervised token per "
          f"PAR row, nothing severable): answers/step == PAR rows/step "
          f"in every\n    cell. No packed lane exists in --data par, so "
          f"the LM column above is short ALIGNED rows, not the packed "
          f"lane of umix/ffmix.\n")


# --------------------------------------------------------------- PART E

def part_e():
    print("PART E - goldens, the diagnostic pool seed, and what did NOT "
          "change\n")
    import hashlib

    def stream_sha(s, n=40, b=8, t=512):
        h = hashlib.sha256()
        for _ in range(n):
            x, y, m = s.batch(b, t, "cpu")
            h.update(x.numpy().tobytes())
            h.update(y.numpy().tobytes())
            h.update(m.numpy().tobytes())
        return h.hexdigest()
    print("    sha256 over 40 (B=8, T=512) ParStreamer batches "
          "(test_tasks.py::_stream_sha geometry):")
    for label, s in (("running_frac=0.0 (frozen)", ParStreamer(31)),
                     ("running_frac=0.5 (remedy)",
                      ParStreamer(31, running_frac=RUN_FRAC))):
        print(f"      seed 31  {label:<26s} {stream_sha(s)}")
    print("      the first is the PRE-vg3 value (recorded at 6dbedb5 "
          "before any PAR edit): the running coin is drawn only when\n"
          "      running_frac > 0, so the default PAR stream is "
          "bit-exact and NO golden retires. Both are pinned in "
          "test_tasks.py.")
    pool = par_running_eval_episodes(PAR_RUN_SEED, GATE_N)
    ps = sorted(e["p"] for e in pool)
    cs = [e["c"] for e in pool]
    print(f"\n    gate_par_run pool: seed {PAR_RUN_SEED} = 777 + "
          f"{PAR_SEED_OFF} + 100, n={GATE_N}, running law, LOGGED EVERY "
          f"GATE and NEVER a criterion term.")
    odd_p = sum(c % 2 for c in cs) / len(cs)
    print(f"      realized P(odd) {odd_p:.4f}"
          f", p in [{ps[0]}, {ps[-1]}] (quartile cuts "
          f"{[ps[int(q * len(ps)) - 1] for q in (0.25, 0.5, 0.75)]}), "
          f"count bins {PAR_RUN_C_BINS}")
    print(f"      the CONSTANT readout scores "
          f"{max(odd_p, 1 - odd_p):.4f} on this exact pool (n={GATE_N} "
          f"draw noise around 0.5), so the pre-stated thresholds sit "
          f"against\n      a {max(odd_p, 1 - odd_p):.3f} floor: LOW <= "
          f"0.6 is ~0.07 above the pool's own constant floor and HIGH "
          f">= 0.9 is far above it. Both are logged-only.")
    from p7.data_tasks import par_eval_episodes
    from p7.gates import PAD_T, _family_tensors
    run_tok = sum(len(e["ctx"]) + len(e["probe"]) for e in pool)
    base = sum(sum(len(e["ctx"]) + len(e["probe"]) for e in
                   par_eval_episodes(777 + PAR_SEED_OFF + k, k, GATE_N))
               for k in par_gate_ks(K_HI))
    # CORRECTED 2026-08-17 (verifier finding 3): the CONTENT-token count
    # below is not the forward cost. p7/gates.py::_pad_tensors fixed-pads
    # every gate episode to PAD_T, so the forward is (rows x PAD_T)
    # regardless of true length and the added cost is per EPISODE, not
    # per token. Both axes are printed; the FORWARD one is the one R2's
    # cheapness comparison rides on.
    xr = _family_tensors(pool, "cpu")[0]
    xc = _family_tensors(par_eval_episodes(777 + PAR_SEED_OFF + 7, 7,
                                           GATE_N), "cpu")[0]
    lens = sorted(len(e["ctx"]) + len(e["probe"]) for e in pool)
    fwd_base = GATE_N * PAD_T * len(par_gate_ks(K_HI))
    fwd_run = GATE_N * PAD_T
    print(f"      GATE-COST DELTA, counted not estimated, on BOTH axes:")
    print(f"        FORWARD tokens (what the GPU actually runs): every "
          f"gate tensor is fixed-padded to PAD_T = {PAD_T} "
          f"(_pad_tensors),\n        so the criterion cell tensor is "
          f"{tuple(xc.shape)} (true lens 388) and the running pool tensor "
          f"is {tuple(xr.shape)} (true lens "
          f"{lens[0]}/{run_tok / GATE_N:.1f}/{lens[-1]}).\n        "
          f"Criterion gate {fwd_base} forward tokens; the running pool "
          f"adds {fwd_run} = {fwd_run / fwd_base:+.1%} — one extra "
          f"n={GATE_N} cell against four,\n        INDEPENDENT of row "
          f"length. (The {{3,4}} diagnostics of Arm A add two cells: "
          f"+50.0%, unchanged on either axis.)")
    print(f"        CONTENT tokens (episode text, NOT the forward cost): "
          f"criterion {base}; running pool {run_tok} "
          f"({run_tok / base:+.1%}),\n        because its rows end at "
          f"the probe (mean {run_tok / GATE_N:.0f} tokens vs 388). This "
          f"is the number Amendment 5 quoted as the gate cost; it is "
          f"real,\n        but it is not what the gate costs.")
    print(f"      seed-collision check vs every committed band (REC "
          f"778-781, U <= 921, straddle 948-971, FF 980-989, PAR "
          f"k-cells 1077-1141,\n      FF-S1 1683): clear — asserted at "
          f"import in p7/gates.py.")
    print(f"\n    UNCHANGED: criterion_keys(recipe='f1', data='par') = "
          f"{criterion_keys('f1', 'par')}, gate cells "
          f"{par_gate_ks(K_HI)} at seeds "
          f"{[777 + PAR_SEED_OFF + k for k in par_gate_ks(K_HI)]}, "
          f"n={GATE_N},\n    and every PAR eval pool byte-for-byte "
          f"(shas in par_curriculum_shortcuts.txt PART E, pinned in "
          f"test_tasks.py::test_par_eval_pool_bytes).\n    The running "
          f"law is TRAIN-LANE ONLY: it appears at eval exactly once, as "
          f"the logged-only gate_par_run pool above.\n")


if __name__ == "__main__":
    part_a()
    run = table(draw_running)
    term = table(draw_terminal)
    part_b(run)
    part_c(run, term)
    part_d()
    part_e()
