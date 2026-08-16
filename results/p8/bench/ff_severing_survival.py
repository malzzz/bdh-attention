"""O2 severing survival by task family, and the packed-vs-aligned lane
counterfactual (evidence for the task_designs.md Amendment 2 lane change).

Why this exists: the 9/9 censored task-validity gates (results/p8/fleet/,
commit d8cac64) failed in three mechanistically different ways. U reached
gate_u_latest 0.40 and was still climbing at the 48k cap; FF sat at exactly
0.3086 -- the constant-<unset> floor -- for the whole run; PAR adopted a
constant-even readout. U and FF have the SAME episode-draw share (~3% of
supervised tokens), so draw-level dilution cannot explain the difference.
This measures what does: U rode the episode-ALIGNED lane (one episode per
row, pos0=0), where its answer can never be severed, while FF rode the
PACKED lane, where the O2 severing mask (loss_mask.md) zeroes any
supervised token whose episode start falls outside its 512-token window.

Severing is CORRECT -- those tokens are genuinely unanswerable in-window.
The finding is about lane assignment, not the mask: an episode of length L
whose supervised token is TERMINAL survives packing with probability about
(T - L) / T, so a ~300-token FF episode in a T=512 window is structurally
unanswerable more often than not.

  Part A  the wiring as it currently stands, so this file keeps reporting
          the truth after a lane change lands.
  Part B  the durable evidence: every family forced into the packed lane
          and measured there, independent of today's wiring, so the
          pre-change numbers stay reproducible.
  Part C  the length bias -- the part that reaches the eval cells.
          Episode length is driven by the probe-side gap draw, i.e. the
          R2/R13 command->probe distance axis the eval cells split on, so
          packing trains hardest on the instances it severs most.

Run: PYTHONPATH=. python results/p8/bench/ff_severing_survival.py  (CPU)
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

from p7.data import lm_episode, recall_episode_packed_f3
from p7.data_tasks import (MIX_FRACS, MixedStreamer, ff_train_row,
                           u_train_row)

B, T, NBATCH = 16, 512, 60
FAMILIES = ("rec", "u", "ff", "lm")


def sever(buf_mask, buf_dist, kinds, lens, stats, by_len, track):
    """The batch() severing rule, verbatim: the target at buffer position
    s+1+j is answerable iff its episode start lies inside the window, i.e.
    dist <= j+1. Accumulates drawn/kept per provenance kind."""
    for b in range(B):
        base = b * T
        for j in range(T):
            p = base + 1 + j
            if p >= len(buf_mask) or not buf_mask[p]:
                continue
            k = kinds[p]
            kept = int(buf_dist[p] <= j + 1)
            stats[k] = [stats.get(k, [0, 0])[0] + 1,
                        stats.get(k, [0, 0])[1] + kept]
            if k == track:
                e = by_len.setdefault(lens[p], [0, 0])
                e[0] += 1
                e[1] += kept


def replay(draw, seed, nbatch=NBATCH, track=None):
    """Pack episodes exactly as Streamer._refill does, then apply the
    window/severing math. `draw(rng)` -> (kind, ids, mask)."""
    rng = random.Random(seed)
    ids_b, mask_b, dist_b, kinds, lens = [], [], [], [], []
    stats, by_len = {}, {}
    for _ in range(nbatch):
        while len(ids_b) < B * (T + 1) + 1:
            kind, ids, mask = draw(rng)
            ids_b.extend(ids)
            mask_b.extend(mask)
            dist_b.extend(range(len(ids)))
            kinds.extend([kind] * len(ids))
            lens.extend([len(ids)] * len(ids))
        sever(mask_b, dist_b, kinds, lens, stats, by_len, track)
        n = B * T
        del ids_b[:n], mask_b[:n], dist_b[:n], kinds[:n], lens[:n]
    return stats, by_len


def show(stats, aligned=None, nbatch=NBATCH):
    for k in FAMILIES:
        if k in stats:
            d, kept = stats[k]
            print(f"    {k:3s} PACKED   {d:6d} drawn, {kept:6d} survive "
                  f"= {kept / d:.3f}  ({d / nbatch:6.1f} drawn/step, "
                  f"{kept / nbatch:6.1f} effective/step)")
        if aligned and k in aligned:
            v = aligned[k]
            print(f"    {k:3s} ALIGNED  {v:6d} drawn, {v:6d} survive "
                  f"= 1.000  ({v / nbatch:6.1f} drawn/step, "
                  f"{v / nbatch:6.1f} effective/step)")


def part_a():
    print("PART A - current wiring (MixedStreamer's own lane assignment)\n")
    qname = "align_queue" if hasattr(MixedStreamer(0), "align_queue") \
        else "u_queue"
    for mixture in MIX_FRACS:
        s = MixedStreamer(7, mixture=mixture)
        q = getattr(s, qname)
        kinds, lens, stats, aligned = [], [], {}, {}
        orig, tags = s._draw_episode, []

        def wrapped():
            pre = dict(s.counts)
            out = orig()
            kind = next(k for k in s.counts if s.counts[k] != pre.get(k))
            if out is None:
                tags.append(kind)          # queued for the aligned lane
            else:
                kinds.extend([kind] * len(out[0]))
                lens.extend([len(out[0])] * len(out[0]))
            return out
        s._draw_episode = wrapped
        for _ in range(NBATCH):
            s._refill(B * (T + 1) + 1)
            if len(q) >= B:
                for k in tags[:B]:
                    aligned[k] = aligned.get(k, 0) + 1
                del q[:B], tags[:B]
                continue
            sever(s.buf_mask, s.buf_dist, kinds, lens, stats, {}, None)
            n = B * T
            del s.buf_ids[:n], s.buf_mask[:n], s.buf_dist[:n]
            del kinds[:n], lens[:n]
        print(f"  --- {mixture}")
        show(stats, aligned)
        print()


def part_b():
    print("PART B - counterfactual: every family forced into the packed "
          "lane\n")

    def draw_for(fracs):
        f_rec, f_u, f_ff, _ = fracs

        def g(rng):
            r = rng.random()
            if r < f_rec:
                return ("rec",) + recall_episode_packed_f3(rng, 8, True)
            if r < f_rec + f_u:
                return ("u",) + u_train_row(rng)
            if r < f_rec + f_u + f_ff:
                return ("ff",) + ff_train_row(rng)
            return ("lm",) + lm_episode(rng)
        return g

    for mixture, fracs in MIX_FRACS.items():
        stats, _ = replay(draw_for(fracs), seed=7)
        print(f"  --- {mixture} (all families packed)")
        show(stats)
        print()


def part_c():
    print("PART C - survival vs episode length (the eval-relevant bias)\n")
    for label, gen in (("ff", ff_train_row), ("u", u_train_row)):
        def g(rng, _g=gen, _l=label):
            if rng.random() < 0.75:
                return (_l,) + _g(rng)
            return ("lm",) + lm_episode(rng)
        stats, by_len = replay(g, seed=11, nbatch=120, track=label)
        d, kept = stats[label]
        print(f"  --- {label} packed, overall {kept}/{d} = {kept / d:.3f}")
        for lo, hi in ((0, 290), (290, 305), (305, 325), (325, 370),
                       (370, 430), (430, 10 ** 9)):
            sel = [(L, e) for L, e in by_len.items() if lo <= L < hi]
            n = sum(e[0] for _, e in sel)
            k = sum(e[1] for _, e in sel)
            if n:
                mean_L = sum(L * e[0] for L, e in sel) / n
                print(f"      len [{lo:4d},{min(hi, 999):4d})  n={n:5d}  "
                      f"survival {k / n:.3f}   theory (T-L)/T at mean "
                      f"L={mean_L:5.1f}: {max(0.0, (T - mean_L) / T):.3f}")
        print()


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
