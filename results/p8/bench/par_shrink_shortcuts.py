"""R3 shrink-the-task pre-launch audit: the {3,4,7,8} shortcut ceilings
under the SHRUNK law k_hi = 8.

Why this exists. R4(i)'s continuation (§A5.7, un-superseded, quoted in
Amendment 9 §A9.1) invokes "the shrink-the-task axis of R3" — k_hi 16 -> 8
with cells {3,4,7,8}. R3 (§A5C2.3 / task_designs.md:2978) makes that an
"eval-pool-changing redesign: pool and golden retirement stated up front,
FRESH SH AUDIT ON THE NEW CELLS, its own amendment, and the row tag whose
m78 triggered it named in that amendment."

This file is that fresh SH audit, and it is launch-blocking.

The committed audit (par_curriculum_shortcuts.py PART C) measures the
per-pair ceilings under the SHIPPED law k_hi = 16 and puts {7,8} at
0.5117. That number does NOT transfer to the shrink, because the fitted
readouts in the family are fit on the final-law TRAIN distribution
U{0..k_hi}: at k_hi = 8 the pair {7,8} stops being mid-range and BECOMES
the top of the trained range, which is exactly the position {15,16}
occupies today. A fitted position/window classifier can be materially
stronger on the top pair. The deterministic readouts are closed-form on
the episode and are k_hi-invariant; they are recomputed anyway so the
table is one family, not two.

Reuses the committed module's family, seeds, draw counts, orientation
rule and pools unchanged — only K_HI moves. Nothing here is a new
readout: a new family member would have to be filed as an amendment, not
introduced by an audit.

Run: PYTHONPATH=. python results/p8/bench/par_shrink_shortcuts.py
(CPU, ~2 min).
"""
import os
import random
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

import importlib.util

_SPEC = importlib.util.spec_from_file_location(
    "par_curriculum_shortcuts",
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "par_curriculum_shortcuts.py"))
SH = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(SH)          # __main__ guard: imports, runs nothing

from p7.data_tasks import PAR_DIAG_KS, make_par_episode, par_eval_episodes

SHRUNK_K_HI = 8                       # the R3 axis
SHIPPED_K_HI = SH.K_HI                # 16, for the side-by-side


def ceilings(k_hi, pairs):
    """The committed family's pair-min ceiling per pair, with the fitted
    rows refit on the final-law train distribution U{0..k_hi}."""
    rng = random.Random(SH.STAGE_SEED)
    fit = [make_par_episode(rng, k_hi=k_hi) for _ in range(SH.N_FIT)]
    tables = {k: defaultdict(lambda: [0, 0]) for k in SH.fit_features(fit[0])}
    for e in fit:
        for k, key in SH.fit_features(e).items():
            tables[k][key][e["k"] % 2] += 1

    ks = sorted({k for p in pairs for k in p})
    pools = {k: par_eval_episodes(777 + SH.PAR_SEED_OFF + k, k, SH.GATE_N)
             for k in ks}

    out = {}
    for pair in pairs:
        best = (None, 0.0)
        for r in SH.ORDER:
            if r in SH.TASK_READOUTS:
                continue
            ems = []
            for k in pair:
                if r.startswith("fit:"):
                    hits = 0
                    for e in pools[k]:
                        c = tables[r].get(SH.fit_features(e)[r])
                        hits += (0 if (c is None or c[0] >= c[1])
                                 else 1) == e["k"] % 2
                    ems.append(hits / SH.GATE_N)
                else:
                    hits = sum(SH.det_readouts(e)[r] == e["k"] % 2
                               for e in pools[k])
                    ems.append(hits / SH.GATE_N)
            if not r.startswith("fit:"):
                # a constant-orientation flip is free (committed rule)
                if min(1 - x for x in ems) > min(ems):
                    ems = [1 - x for x in ems]
            g = min(ems)
            if g > best[1]:
                best = (r, g)
        out[pair] = best
    return out


def main():
    pairs = (PAR_DIAG_KS, (7, 8), (15, 16))
    print(__doc__.split("Run:")[0].rstrip())
    print(f"\n    GATE_N={SH.GATE_N}  N_FIT={SH.N_FIT}  "
          f"STAGE_SEED={SH.STAGE_SEED}  (all inherited, unchanged)\n")

    shipped = ceilings(SHIPPED_K_HI, pairs)
    shrunk = ceilings(SHRUNK_K_HI, pairs)

    print(f"    {'pair':<10s} {'k_hi=16 (shipped)':<34s} "
          f"{'k_hi=8 (shrunk)':<34s} {'delta':>8s}")
    print("    " + "-" * 88)
    for p in pairs:
        rs, gs = shipped[p]
        rk, gk = shrunk[p]
        flag = ""
        if p == (7, 8):
            flag = "   <-- BECOMES the top load under the shrink"
        print(f"    {str(p):<10s} {gs:.4f}  ({rs})".ljust(4 + 10 + 35)
              + f"{gk:.4f}  ({rk})".ljust(34)
              + f"{gk - gs:+8.4f}{flag}")

    top = shrunk[(7, 8)][1]
    diag = shrunk[PAR_DIAG_KS][1]
    fam = max(top, diag)
    print(f"\n    Shrink-cell family max over {{3,4}} u {{7,8}}: "
          f"{fam:.4f} vs the 0.9 criterion bar.")
    print("    LAUNCH GATE (R3 pool-change branch): the audit is "
          "launch-blocking above 0.55, mirroring the RP arm's\n"
          "    par_rp_shortcuts.txt rule (§A5C's pre-launch obligations).")
    verdict = "PASS - below 0.55" if fam <= 0.55 else "BLOCK - at or above 0.55"
    print(f"    VERDICT: {verdict}  (family max {fam:.4f})")
    print("\n    NOTE: this audit bounds what a SHORTCUT scores on the new "
          "top cells. It does not speak to what the\n    control scores "
          "there; that is the criterion-side evidence R3 asks for "
          "separately, and it is measured\n    in "
          "results/p8/par_shrink_trigger.md.")


if __name__ == "__main__":
    main()
