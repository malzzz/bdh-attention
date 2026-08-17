"""vg3 U verifier fix pass — the committed source of truth for every
number in task_designs.md Amendment 3 correction (§A3C).

The correction closes 10 verifier findings against Amendment 3. Three of
them are numeric and this script is where their numbers come from
(program law: measured, from a committed script, with seeds and draw
counts printed beside the number — never estimated, never quoted from a
review round).

  PART A  finding 4 — the multiprobe row's price is TWO-SIDED. The filed
          §A3.5 headline ("2.09x total keyed decisions at 1.00x
          eval-matched supervision") is a COUNT statement; because the
          loss is the MEAN over supervised tokens in the batch, the same
          change moves the per-answer gradient coefficient the other
          way. Measured through MixedStreamer.batch() — the call
          train.py makes — not through a replay of _refill.
  PART B  finding 6 — §A3.9's "~29% longer in supervised tokens"
          reproduces nothing. Paired draws (same rng seed per pair) give
          the row-length and supervised-token inflations separately, and
          the aligned lane's fixed T=512 padding makes the compute
          consequence of the second one exactly zero.
  PART C  finding 2 — the load-sweep licensing bars of §A3C.2, derived
          from the frozen generators and printed as the table the
          correction pins. Also the two structural facts the
          classification rests on: facts/episode = K + R, and the
          query-blind saturation of the latest/decor splits that leaves
          `retain` as the only discriminating split at load.

Run: PYTHONPATH=. python results/p8/bench/u_verifier_fixpass.py  (CPU,
~3 min). Output committed next to this script.
"""
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from p7.data_tasks import MixedStreamer, U_ROW_MAX, u_train_row
from p8diag.u_loadsweep import (KEY_BLIND, LOAD_SWEEP, MARGIN, PINNED,
                                PRIMARY, cell_envelope)

NBATCH, B, T = 300, 16, 512      # PART A replay geometry
ECON_SEED = 31                   # the umix stream golden's seed
N_PAIR = 20000                   # PART B paired draws
PAIR_SEED0 = 909000              # pair i uses random.Random(PAIR_SEED0+i)


def part_a():
    print("PART A - supervision WEIGHT, not only count (finding 4)\n")
    print(f"  MixedStreamer.batch(B={B}, T={T}), {NBATCH} steps, "
          f"seed {ECON_SEED}, recipe umix")
    out = {}
    for mp in (False, True):
        s = MixedStreamer(ECON_SEED, mixture="umix", u_multiprobe=mp)
        al = sup = 0
        for _ in range(NBATCH):
            aligned = len(s.align_queue) >= B
            _, _, m = s.batch(B, T, "cpu")
            if aligned:
                al += 1
                sup += float(m.sum())
        out["multiprobe" if mp else "baseline"] = (al, sup / max(al, 1))
    print(f"  {'config':<12s} {'aligned steps':>13s} "
          f"{'supervised tok / aligned batch':>31s} {'coefficient':>12s}")
    for k, (al, sp) in out.items():
        print(f"  {k:<12s} {al:>6d}/{NBATCH:<6d} {sp:>31.2f} "
              f"{'1/' + format(sp, '.2f'):>12s}")
    b, m = out["baseline"][1], out["multiprobe"][1]
    print(f"\n  loss = (ce * mb.view(-1)).sum() / mb.sum().clamp_min(1) "
          "-- the MEAN over supervised tokens")
    print(f"  eval-matched first-probe slots per aligned batch: {B} in "
          f"BOTH configs (one per row), so their COUNT is 1.00x")
    print(f"  ...and their gradient coefficient is {b / m:.3f}x "
          f"({b:.2f} -> {m:.2f} supervised tokens sharing the mean).")
    print(f"  Corrected price of the economics rung: total keyed "
          f"decisions {m / b:.3f}x (the committed 100k-draw record is "
          "2.09x), eval-matched\n  count 1.00x, eval-matched gradient "
          f"weight {b / m:.3f}x per step.\n")


def part_b():
    print("PART B - row-length vs supervised-token inflation "
          "(finding 6)\n")
    print(f"  {N_PAIR} PAIRED draws of u_train_row (same rng seed per "
          f"pair, seeds {PAIR_SEED0}+i), all knobs otherwise default")
    acc = {False: [0, 0, 0], True: [0, 0, 0]}
    for i in range(N_PAIR):
        for mp in (False, True):
            ids, mask = u_train_row(random.Random(PAIR_SEED0 + i),
                                    multiprobe=mp)
            a = acc[mp]
            a[0] += len(ids)
            a[1] += sum(mask)
            a[2] = max(a[2], len(ids))
    rb, sb, xb = acc[False]
    rm, sm, xm = acc[True]
    print(f"  {'quantity':<28s} {'baseline':>10s} {'multiprobe':>11s} "
          f"{'delta':>9s}")
    print(f"  {'mean row length (tokens)':<28s} {rb / N_PAIR:>10.1f} "
          f"{rm / N_PAIR:>11.1f} {(rm / rb - 1) * 100:>8.1f}%")
    print(f"  {'max row length (tokens)':<28s} {xb:>10d} {xm:>11d} "
          f"{'':>9s}   (derived bound U_ROW_MAX = {U_ROW_MAX})")
    print(f"  {'supervised tokens / row':<28s} {sb / N_PAIR:>10.3f} "
          f"{sm / N_PAIR:>11.3f} {(sm / sb - 1) * 100:>8.1f}%")
    print(f"\n  Neither is ~29%. Every aligned row is right-padded to "
          f"T={T} regardless of length, so the multiprobe row's "
          "forward/backward\n  SHAPE is identical to baseline: its VRAM "
          "and it/s are unchanged by construction and only the loss "
          "mask differs.\n")


def part_c():
    print("PART C - the load-sweep licensing bars (finding 2, §A3C.2)\n")
    print("  Re-derived from the frozen generators at n=256 and asserted "
          "against the committed u_plateau_readouts.txt table inside\n"
          "  p8diag/u_loadsweep.py::cell_envelope (a generator drift "
          "fails loudly rather than re-baselining the licensing step).\n")
    print(f"  {'cell':>10s} {'facts':>5s} {'n lat/ret/dec':>15s} "
          f"{'KB(ret)':>7s} {'w3(ret)':>7s} | {'L1 bar':>7s} "
          f"{'L2 bar':>7s} | {'KB(lat)':>7s} {'KB(dec)':>7s}")
    for K, R in [PRIMARY] + LOAD_SWEEP:
        counts, env, w3, facts = cell_envelope(K, R)
        seed = 777 + 100 + 10 * K + R
        tag = "  (primary: w3-degenerate, never classifies)" \
            if (K, R) == PRIMARY else ""
        print(f"  {seed:>5d} K{K}R{R} {facts[0]:>5d} "
              f"{'/'.join(str(c) for c in counts):>15s} "
              f"{env[1]:>7.3f} {w3[1]:>7.3f} | {env[1] + MARGIN:>7.3f} "
              f"{w3[1] + MARGIN:>7.3f} | {env[0]:>7.3f} {env[2]:>7.3f}"
              f"{tag}")
    print(f"\n  KB = max over the query-blind family "
          f"({', '.join(KEY_BLIND)});")
    print("  w3 = keyed-lookback-w3; margin m = "
          f"{MARGIN} (>= 2 binomial SE at every cell's retain n).")
    print("  facts/episode = K + R on every plain cell, so the primary "
          "cell's 3 facts make keyed-lookback-w3 its complete Bayes\n"
          "  solution (w3 == keyed-oracle == 1.000 on all three splits) "
          "-- that is why a primary-cell pass licenses nothing until\n"
          "  the load sweep is scored. KB(lat) and KB(dec) are 1.000 on "
          "EVERY load-sweep cell (chain-latest), so `retain` is the\n"
          "  only split that can discriminate a keyed circuit from a "
          "shortcut at load; the other two are reported, never classified.")
    bad = [(K, R) for K, R in LOAD_SWEEP
           if PINNED[(K, R)][1] + MARGIN >= PINNED[(K, R)][2] + MARGIN]
    assert not bad, bad
    print(f"\n  L0 / L1 / L2 bands are ordered and disjoint on all "
          f"{len(LOAD_SWEEP)} load-sweep cells.\n")


if __name__ == "__main__":
    print("# vg3 U verifier fix pass measurements "
          "(task_designs.md Amendment 3 correction §A3C)")
    print("# CPU, deterministic; every seed and draw count is printed "
          "beside its number.\n")
    part_a()
    part_b()
    part_c()
