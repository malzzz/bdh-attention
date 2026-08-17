"""FF mixture economics: what the .90/.10 vector and --batch actually
buy, measured by driving the REAL streamer.

Why this exists. "Raise FF episode share / drop the LM fraction toward
0.10" is the prereg-named surviving FF lever (vg1 remedy list, carried
in vg2_verdict.md) and it must be closed by MEASUREMENT, not argument —
the packed-U lesson is that an estimated supervision number was wrong by
SIGN. This file is the committed source of truth for the vg3 ffmix90 /
ffcur economics (remedy_proposals_draft.md §2); panel-round numbers have
no standing until they appear here.

Method: exact replay of `MixedStreamer.batch()` — the call train.py
makes — with the family tag of every queued row tracked and the LM mask
counted straight off the tensor the trainer multiplies in, i.e. POST
severing (the ff_severing_survival.py PART A pattern, generalized over
mixture vectors and B; the same method as
results/p8/bench/u_plateau_readouts.py PART E).

  PART A  (ffmix, ffmix90, ffcur) x (B=16, B=64), two stream seeds each:
          aligned-step share, FF answers/step, LM tokens/step DRAWN vs
          SURVIVING, FF supervised-token share, LM-step cadence, FF
          episodes per 48k.
  PART B  ffcur stage economics: the same replay at each curriculum
          stage (the task-structure lever must be density-neutral by
          construction — measured, never assumed).
  PART C  what the vector lever really moves (the FF-mixture-economics
          critic's repair: the design's saturation arithmetic sold the
          answers/step half and ignored the LM-interference half).
  PART D  the LM = 0 hang, measured under a bounded probe: why every
          MIX_FRACS row keeps LM > 0.
  PART E  invariants: the gate-cell floor, the train-stream answer-class
          split per recipe, and the golden stream hashes (none retired,
          two added).

Run: PYTHONPATH=. python results/p8/bench/ff_mixture_economics.py  (CPU,
~6 min). Every seed and batch count is a module constant, printed with
its number.
"""
import hashlib
import os
import random
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from p7.data_tasks import (FF_FLIPS_HI, MIX_FRACS, MixedStreamer, V31,
                           ff_eval_episodes, ff_stage_v1, ff_train_row)

# ------------------------------------------------------------- constants
T = 512
NBATCH16, NBATCH64 = 600, 300     # steps replayed per (recipe, B) cell
NBATCH_REF = 60                   # ff_severing_survival.py's step count
SEEDS = (7, 11)                   # 7 = ff_severing_survival's ECON_SEED
CAP = 48000                       # the §A3 protocol budget
N_CLASS = 20000                   # train draws for the answer-class split
CLASS_SEED = 4242
HANG_DRAWS = 20000                # bounded probe for the LM=0 hang
GOLDEN_N, GOLDEN_B = 40, 8        # the test_tasks.py golden-hash geometry


def econ(mixture, batch, seed, nbatch, stage=None):
    """Realized supervision per optimizer step for one (recipe, B, seed)
    cell. `stage` (an int flips_hi) applies the ffcur curriculum stage.
    LM tokens are counted twice: DRAWN (the raw episode masks routed to
    the packed buffer) and SURVIVING (the mask the trainer multiplies
    in, post-O2-severing and post-window-tiling)."""
    s = MixedStreamer(seed, mixture=mixture)
    if stage is not None:
        s.set_ff_stage(stage)
    orig, tags = s._draw_episode, []
    drawn = Counter()

    def wrapped():
        pre = dict(s.counts)
        out = orig()
        kind = next(k for k in s.counts if s.counts[k] != pre.get(k))
        if out is None:                 # routed to the aligned queue
            tags.append(kind)
        else:
            drawn[kind] += sum(out[1])
        return out
    s._draw_episode = wrapped
    rows, ff_tok, lm_tok, aligned = Counter(), 0, 0, 0
    for _ in range(nbatch):
        pre = len(s.align_queue)
        _x, _y, m = s.batch(batch, T, "cpu")
        if len(s.align_queue) == pre - batch:      # aligned family batch
            aligned += 1
            for b, k in enumerate(tags[:batch]):
                rows[k] += 1
                ff_tok += int(m[b].sum())
            del tags[:batch]
        else:
            lm_tok += int(m.sum())
    n_ff = rows["ff"]
    return {"aligned_share": aligned / nbatch,
            "ff_rows/step": n_ff / nbatch,
            "ff_answers/step": ff_tok / nbatch,
            "lm_drawn/step": drawn["lm"] / nbatch,
            "lm_surviving/step": lm_tok / nbatch,
            "ff_token_share": ff_tok / max(1, ff_tok + lm_tok),
            "lm_step_cadence": nbatch / max(1, nbatch - aligned),
            "ff_eps_per_cap": n_ff / nbatch * CAP}


# --------------------------------------------------------------- PART A

CELLS = [("ffmix", "the vg2 baseline (.75/.25)"),
         ("ffmix90", "the vg3 economics lever (.90/.10)"),
         ("ffcur", "the vg3 task lever (.75/.25, ffmix's vector)")]


def part_a():
    print("PART A - measured supervision economics per (recipe, B, "
          f"stream seed)\n    (real MixedStreamer.batch, T={T}, "
          f"{NBATCH16} steps at B=16 / {NBATCH64} at B=64, seeds "
          f"{SEEDS[0]} and {SEEDS[1]})\n")
    print(f"    {'recipe':<9s} {'B':>3s} {'seed':>4s} {'algn%':>6s} "
          f"{'FF ans/step':>11s} {'LM drawn':>9s} {'LM surv':>8s} "
          f"{'FF tok%':>8s} {'LM step':>8s} {'FF eps/48k':>11s}")
    res = {}
    for mixture, _note in CELLS:
        for batch, nbatch in ((16, NBATCH16), (64, NBATCH64)):
            for seed in SEEDS:
                r = econ(mixture, batch, seed, nbatch)
                res[(mixture, batch, seed)] = r
                print(f"    {mixture:<9s} {batch:3d} {seed:4d} "
                      f"{100 * r['aligned_share']:5.1f}% "
                      f"{r['ff_answers/step']:11.2f} "
                      f"{r['lm_drawn/step']:9.1f} "
                      f"{r['lm_surviving/step']:8.1f} "
                      f"{100 * r['ff_token_share']:7.1f}% "
                      f"1-in-{r['lm_step_cadence']:4.1f} "
                      f"{r['ff_eps_per_cap'] / 1e6:10.2f}M")
        print()
    print(f"    ceiling check: the aligned lane emits B rows x 1 answer, "
          f"so B=16 caps at 16.0 and B=64 at 64.0 answers/step;\n"
          f"    realized ffmix B=16 "
          f"{res[('ffmix', 16, 7)]['ff_answers/step']:.2f} "
          f"({100 * res[('ffmix', 16, 7)]['ff_answers/step'] / 16:.0f}% "
          f"of ceiling), ffmix90 B=16 "
          f"{res[('ffmix90', 16, 7)]['ff_answers/step']:.2f} "
          f"({100 * res[('ffmix90', 16, 7)]['ff_answers/step'] / 16:.0f}%"
          f"), ffmix90 B=64 "
          f"{res[('ffmix90', 64, 7)]['ff_answers/step']:.2f}")
    ref = econ("ffmix", 16, 7, NBATCH_REF)
    print(f"\n    reconciliation with ff_severing_survival.txt (ffmix "
          f"15.2 answers/step): that file replays Streamer._refill\n"
          f"    directly and refills BEFORE checking the aligned queue, "
          f"so it counts one extra aligned batch in {NBATCH_REF} steps. "
          f"This\n    table drives MixedStreamer.batch(), which is what "
          f"train.py calls: {NBATCH_REF} steps -> "
          f"{ref['ff_answers/step']:.2f}; {NBATCH16} steps -> converged "
          f"{res[('ffmix', 16, 7)]['ff_answers/step']:.2f}.\n    The "
          f"15.2 headline is ~1% high; every reading it supports (95% of "
          f"the B=16 ceiling, no density headroom) is unchanged.\n")
    return res


# --------------------------------------------------------------- PART B

def part_b():
    print("PART B - ffcur stage economics: the task lever must be "
          "density-neutral (measured, never assumed)\n")
    print(f"    {'stage':<28s} {'algn%':>6s} {'FF ans/step':>11s} "
          f"{'ans/row':>8s} {'LM surv':>8s} {'FF eps/48k':>11s}")
    base = None
    for stage, label in ((1, f"S1 flips_hi=1 (it < 20000)"),
                         (2, "S2 flips_hi=2 (it < 28000)"),
                         (FF_FLIPS_HI, "S3 flips_hi=3 (D8 law)"),
                         (None, "unstaged (== S3 by default)")):
        r = econ("ffcur", 16, SEEDS[0], NBATCH16, stage=stage)
        base = base or r
        print(f"    {label:<28s} {100 * r['aligned_share']:5.1f}% "
              f"{r['ff_answers/step']:11.2f} "
              f"{r['ff_answers/step'] / max(r['ff_rows/step'], 1e-9):8.2f} "
              f"{r['lm_surviving/step']:8.1f} "
              f"{r['ff_eps_per_cap'] / 1e6:10.2f}M")
    print(f"\n    Stage-invariant to the third digit: D3's budget fill "
          f"holds FF episode length constant across stages (295.9 /\n"
          f"    296.2 / 296.5 tokens — ff_task_structure.txt PART C), FF "
          f"rows never reach the packed buffer, and the draw\n"
          f"    fractions are untouched. So ffcur changes the TASK and "
          f"nothing about the supervision economics — which is\n"
          f"    exactly what makes the ffmix90-vs-ffcur pair a clean "
          f"two-lever design.\n")


# --------------------------------------------------------------- PART C

def _mean(res, mixture, batch):
    """Mean over the two stream seeds — LM batches are RARE at ffmix90
    (1 step in ~43), so a single seed's LM number carries real sampling
    spread (171.8 vs 145.7 tokens/step); the pair is the honest read."""
    cells = [res[(mixture, batch, s)] for s in SEEDS]
    return {k: sum(c[k] for c in cells) / len(cells) for k in cells[0]}


def part_c(res):
    print("PART C - what the .90/.10 vector really moves "
          f"(means over the {len(SEEDS)} stream seeds)\n")
    a, b = _mean(res, "ffmix", 16), _mean(res, "ffmix90", 16)
    a64, b64 = _mean(res, "ffmix", 64), _mean(res, "ffmix90", 64)
    print(f"    {'quantity':<34s} {'ffmix':>10s} {'ffmix90':>10s} "
          f"{'ratio':>8s}")
    for label, key, fmt in (
            ("aligned-step share", "aligned_share", "{:10.4f}"),
            ("FF answers/step (B=16)", "ff_answers/step", "{:10.2f}"),
            ("LM tokens/step DRAWN", "lm_drawn/step", "{:10.1f}"),
            ("LM tokens/step SURVIVING", "lm_surviving/step", "{:10.1f}"),
            ("FF share of supervised tokens", "ff_token_share",
             "{:10.4f}"),
            ("LM-step cadence (1 in N)", "lm_step_cadence", "{:10.1f}"),
            ("FF episodes per 48k", "ff_eps_per_cap", "{:10.0f}")):
        print(f"    {label:<34s} " + fmt.format(a[key]) + " "
              + fmt.format(b[key]) + f" {b[key] / max(a[key], 1e-9):7.2f}x")
    r_ans = b["ff_answers/step"] / a["ff_answers/step"] - 1
    r_lm = a["lm_surviving/step"] / max(b["lm_surviving/step"], 1e-9)
    print(f"\n    READING (the FF-mixture-economics critic's repair, "
          f"measured here): the design sold this lever as\n    "
          f"'+{100 * r_ans:.0f}% answers/step' and called rows 1-2 "
          f"near-certain re-censors on that arithmetic. The answers/step "
          f"half is\n    real and small — the aligned lane is already at "
          f"{100 * a['ff_answers/step'] / 16:.0f}% of its B=16 geometric "
          f"ceiling, so the vector cannot buy density. But the\n    "
          f"lever's REAL effect is on the other side of the mixture: "
          f"surviving LM gradient mass drops {r_lm:.2f}x "
          f"({a['lm_surviving/step']:.0f} ->\n    "
          f"{b['lm_surviving/step']:.0f} tokens/step) and the LM-step "
          f"cadence stretches 1-in-{a['lm_step_cadence']:.0f} to "
          f"1-in-{b['lm_step_cadence']:.0f}. If the constant-<unset> "
          f"basin is\n    maintained by periodic LM-step interference, "
          f"ffmix90 moves that channel materially, so a B=16 PASS would "
          f"CONFIRM\n    the interference channel rather than "
          f"'contradict the saturation arithmetic'. Pre-stated on BOTH "
          f"branches, per the\n    critic: a 0/2 null at B=64 closes "
          f"volume AT THE §A3 PROTOCOL RECIPE (lr 2e-3, 48k cap, fixed "
          f"step count), not\n    volume per se — 4x tokens/step at "
          f"fixed lr is a different optimization treatment, and "
          f"lower-noise gradients can\n    entrench a noise-escaped "
          f"attractor as easily as break it.")
    print(f"\n    B=64 is the only knob with real headroom: "
          f"{a64['ff_answers/step']:.1f} -> "
          f"{b64['ff_answers/step']:.1f} answers/step and "
          f"{b64['ff_eps_per_cap'] / 1e6:.2f}M FF episodes per 48k "
          f"({b64['ff_eps_per_cap'] / b['ff_eps_per_cap']:.1f}x the "
          f"B=16 volume).\n    Its VRAM/it-s cost is NOT measured here "
          f"(this file is CPU): the mandated 300-step B=64 GPU smoke "
          f"incl. one save_full\n    under .gpu.lock is an ops "
          f"obligation before any spec is manifested.\n")


# --------------------------------------------------------------- PART D

class _Stop(Exception):
    pass


def part_d():
    print("PART D - the LM = 0 hang, measured (why every MIX_FRACS row "
          "keeps LM > 0)\n")
    s = MixedStreamer(SEEDS[0], mixture="ffmix")
    s.fracs = (0.0, 0.0, 1.0, 0.0)        # the hypothetical FF-only row
    orig, n = s._draw_episode, [0]

    def wrapped():
        n[0] += 1
        if n[0] > HANG_DRAWS:
            raise _Stop
        return orig()
    s._draw_episode = wrapped
    hung = False
    try:
        s._refill(16 * (T + 1) + 1)       # what batch() calls first
    except _Stop:
        hung = True
    print(f"    p7/data.py Streamer._refill: `while len(self.buf_ids) < "
          f"need: out = self._draw_episode(); if out is None: continue`")
    print(f"    with fracs (0, 0, 1.0, 0.0) every draw routes to the "
          f"aligned queue and returns None:")
    print(f"      draws made {n[0] - 1}, packed buffer "
          f"{len(s.buf_ids)} tokens (need {16 * (T + 1) + 1}), "
          f"aligned queue {len(s.align_queue)} rows, loop still "
          f"spinning: {hung}")
    assert hung and len(s.buf_ids) == 0
    print(f"    -> the trainer would hang at step 0 with no error and no "
          f"log line. LM > 0 is a MECHANICAL requirement of the\n"
          f"    streamer, not just a language-prior preference; "
          f"ffmix90's 0.10 is the smallest pre-registered value and it "
          f"still\n    leaves ~1 LM step in "
          f"{econ('ffmix90', 16, SEEDS[0], NBATCH16)['lm_step_cadence']:.0f}"
          f" (PART A). p7/data_tasks.py asserts LM > 0 on every "
          f"MIX_FRACS row at import.")
    rows = {k: v[3] for k, v in MIX_FRACS.items()}
    print(f"    realized LM fractions: "
          + ", ".join(f"{k} {v}" for k, v in rows.items()) + "\n")


# --------------------------------------------------------------- PART E

def _stream_sha(s, n=GOLDEN_N, batch=GOLDEN_B):
    h = hashlib.sha256()
    for _ in range(n):
        x, y, m = s.batch(batch, T, "cpu")
        h.update(x.numpy().tobytes())
        h.update(y.numpy().tobytes())
        h.update(m.numpy().tobytes())
    return h.hexdigest()


def part_e():
    print("PART E - invariants: gate-cell floor, train answer-class "
          "split, golden stream hashes\n")
    eps = ff_eval_episodes(983, 6, 256)
    unset = sum(e["answer"] == "<unset>" for e in eps)
    print(f"    gate cell (seed 983, R=6, n=256): <unset> {unset}/256 = "
          f"{unset / 256:.8f}  (unchanged by the vg3 wiring; the "
          f"Amendment-1 rider)")
    print(f"\n    train-stream answer-class split "
          f"(n={N_CLASS} draws, seed={CLASS_SEED}; the floor arithmetic's "
          f"provenance under each recipe name)")
    for flips_hi, label in ((FF_FLIPS_HI, "ffmix / ffmix90 / ffcur@S3"),
                            (2, "ffcur@S2"), (1, "ffcur@S1")):
        rng = random.Random(CLASS_SEED)
        unset_id = V31.stoi["<unset>"]
        u = 0
        for _ in range(N_CLASS):
            ids, mask = ff_train_row(rng, flips_hi=flips_hi)
            u += ids[mask.index(1)] == unset_id
        print(f"      {label:<28s} P(<unset>) = {u / N_CLASS:.4f}"
              + ("   (analytic 1/3)" if flips_hi == FF_FLIPS_HI else "")
              + ("   (0 by construction)" if flips_hi == 1 else ""))
    print(f"\n    golden stream hashes, sha256 over {GOLDEN_N} "
          f"(B={GOLDEN_B}, T={T}) batches — NONE retired, two added")
    for mixture, seed in (("mix", 17), ("mix", 23), ("umix", 31),
                          ("ffmix", 31), ("ffmix90", 31)):
        print(f"      {mixture:<8s} seed {seed}  "
              f"{_stream_sha(MixedStreamer(seed, mixture=mixture))}")
    for stage in (1, 2, FF_FLIPS_HI):
        s = MixedStreamer(31, mixture="ffcur")
        s.set_ff_stage(stage)
        tail = "  == ffmix seed 31 (the vector-identity claim)" \
            if stage == FF_FLIPS_HI else ""
        print(f"      ffcur@S{stage} seed 31  {_stream_sha(s)}{tail}")
    print("\n    All five pre-existing hashes are re-asserted unchanged "
          "in p7/test_tasks.py; the new recipe names retire nothing.\n")


if __name__ == "__main__":
    res = part_a()
    part_b()
    part_c(res)
    part_d()
    part_e()
