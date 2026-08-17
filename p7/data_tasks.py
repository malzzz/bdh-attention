"""P8 task generators: U (rebind/update), FF (multi-flip-flop), PAR
(marker parity), VocabV3.1, and the mixture / episode-aligned streamers.

Pre-registered designs: P8_DESIGN §4 "Task designs" as driven by
rev_residue R2/R3/R5/R6/R13/R15 and rev_theory T4/T5/T10/T15/T22. What
the prereg fixes, this module implements exactly:
  - U: bind A->B then 1-4 rebinds; ONE probe per episode (R3), uniform
    over {rebound key, distractor key}; distractor untouched in-episode;
    recency-decorrelation eval cells (>=1/3 of eval episodes carry a
    value write AFTER the probed key's final binding — R2); episode
    length held ~constant across rebind counts by budgeted gap fill
    (R13, realized dist/len exposed per episode); held-out discipline
    over EVERY pairing incl. superseded and distractor (R6);
    straddling-distractor variant (T5).
  - FF: >=3 independently SET/RESET registers interleaved (register
    count = load axis, sweepable past n_head — T10), probe uniform over
    registers, randomized command->probe distance (R2), values from the
    nonce pool under the same held-out discipline.
  - PAR: parity of <mark> occurrences; FIXED episode length, k drawn
    independently, last-marker position drawn from a fixed band
    independent of k (R15/T22 decorrelation, self-tested in
    test_tasks.py); train k<=16, eval sweep to 64; unary-reference-
    stream variant (T22's designed rescue) behind `unary_ref=True`.
  - Mixture (frozen numbers, P8_DESIGN §4): recall fraction 0.75 split
    REC:U:FF = 2:1:1 (=> episode-draw fractions REC .375 / U .1875 /
    FF .1875), LM filler .25. PAR is a separate stream family. The
    family-pure validity mixtures umix (U .75 / LM .25) and ffmix
    (FF .75 / LM .25) are the same streamer under a different draw
    table (task_designs.md §3 — the D10 PAR convention applied to U and
    FF; used only by the §8 task-validity gates).
  - Batching: packed windows (with the O2 severing mask) are the
    default for REC/LM; U, FF and PAR train EPISODE-ALIGNED — one
    episode per row, right-padded, pos0=0 — the gate-lane exactness
    precedent (loss_mask.md §4 assigns this half of the O2 remedy
    here). FF MOVED to the aligned lane in task_designs.md Amendment 2
    (pending); the §2 quote of this bullet in task_designs.md is the
    verbatim pre-change text and stays historical, per the SH-U2/D7′
    precedent. Reason, measured in
    results/p8/bench/ff_severing_survival.py: a terminal supervised
    token in a length-L episode survives a T-window with probability
    ~(T-L)/T, so packed FF answers were zeroed 57.5% of the time, with
    the loss concentrated on the long-probe-gap episodes the R2/R13
    eval cells are split on.

VocabV3.1 (R24 discipline): append-only extension of VocabV3 — ids
0..V3.size-1 are IDENTICAL to V3, new tokens appended after, so V3
checkpoint embedding rows are prefix-compatible and REC/LM episodes
encode byte-identically under either vocab. ALL Phase-8 mixture arms
train on V3.1 (model vocab_size = V31.size); no cross-vocab number is
quoted against P7 runs. New tokens (order frozen):
  <set> <reset> <unset> <mark> <ref> parity even odd

Decisions this module binds where the prereg is silent (each flagged
for the T3 prereg package; see also results/p8/prereg/
tasks_t1_decisions.md):
  D1. Rebinds reuse the SAME fact template as the initial bind ("the
      word for K is V .") — no lexical update cue: the erase decision
      in delta arms must be content-based (erasure-by-lookalike), and
      "another fact/rebind" stays surface-symmetric for the R2
      decorrelation cells.
  D2. U probe: rebound key w.p. 1/2, else uniform over distractors
      (== the prereg's {rebound, distractor} coin at K=2). probe_kind
      "latest"/"retain" is the T4 endpoint split.
  D3. Length constancy: fixed token target U_TARGET=300 (=FF_TARGET);
      the probe-side final gap is drawn with the P7 stage-8 rule
      (uniform 0..8 filler sentences, 25% long tail 8..30) IDENTICALLY
      across cells, then interior gaps are budget-filled to the target.
      No length-rejection resampling exists (R13's bias removed by
      construction); long-tail episodes may exceed the target (bounded
      <=460 for U), identically across R up to a few tokens of
      truncation asymmetry.
  D4. U/FF value draws filter each key's candidate nonces by the
      held_out predicate directly (train: non-held-out only, eval: held
      out only) instead of P7's episode-level rejection loop — exact
      exclusion, zero resampling. All values distinct within episode.
  D5. U/FF geometry is FIXED at the hardest stage (gap_hi=8,
      long_tail=True); the F3 curriculum (set_stage) applies to the REC
      component of the mixture only.
  D6. U training draws K ~ F3_K_WEIGHTS {2,3,4}, R ~ uniform{1..4},
      straddle at rate 0.15 (so the straddle structure is
      in-distribution for the T5 eval cell); eval cells fix (K, R)
      explicitly, primary cell K=2 R=1 (R5).
  D7. Straddle: the FIRST distractor's fact appears once before the
      first rebind and is restated (same pairing) after the last
      rebind; at K=2 one forced SAME-PAIRING re-write of the
      non-probed key is appended after the restate (SH-U2 amendment,
      task_designs.md: the K=2 restate insert range is degenerate, so
      without the append the restate is deterministically the
      episode's final fact — emit-latest solves straddle-retain and
      emit-second-latest solves straddle-latest at EM 1.000).
      Straddle retain-probes probe the straddled key; straddle eval
      cells use force_post=None (the restate + forced post-restate
      write decorrelate both probe kinds; realized post_writes >= 1
      on every K=2 straddle episode by construction).
  D8. FF semantics: register's first command is SET k v; later commands
      per register are 50/50 SET-with-fresh-nonce / RESET; commands are
      "<set> k v ." / "<reset> k ."; probe reuses the P7 probe
      templates; answer = current value nonce, or "<unset>" if the last
      command was RESET. Held-out discipline binds every SET pairing
      (RESET carries no pairing). Training draws R ~ uniform{3..6},
      per-register command count ~ uniform{1..3}; eval fixes R (<=12).
  D9. PAR: body length fixed at 384 tokens (192 content + 192 <ref> in
      the unary variant); k ~ uniform{0..k_hi} at train (k=0 counts,
      parity even); last marker at a content position uniform in the
      fixed band [Lc-96, Lc-1] independent of k, remaining k-1 markers
      uniform below it; markers OVERWRITE filler tokens; probe
      "parity ? answer :", answer token "even"/"odd".
  D10. PAR stream mixes PAR rows 0.75 / LM rows 0.25 (phase convention
      applied to the separate family), all episode-aligned.
  D11. Mixture proportions are per-EPISODE-DRAW (the P7 recall_frac
      convention); MixedStreamer.counts exposes realized draws. U rows
      queue up during packed refills and emit as an aligned batch
      whenever B are available, so realized proportions equal the draw
      fractions exactly.

vg3 U DIAGNOSTIC LADDER (remedy_proposals_draft.md §1, merged
U-diagnosis-first + U-lever-first; measurements in
results/p8/bench/u_plateau_readouts.{py,txt}). Three default-OFF knobs
on the U TRAIN lane only — the eval generators, the gate cells and the
frozen `mix` recipe are untouched, and with every knob at its default
the U train stream consumes the identical rng sequence and emits
byte-identical rows (pinned by the umix/ffmix golden hashes and the
eval-pool shas in test_tasks.py):

  U1. staged train geometry (`u_train_row(gap_hi=, long_tail=,
      target=)` + `MixedStreamer.set_u_stage`, table `u_stage_v1`):
      D3's own two clauses (probe-side final gap, interior token
      budget) ramp from (0, False, 120) to the FROZEN endpoint
      (GAP_HI, LONG_TAIL, U_TARGET) by step 24000 and stay there. The
      endpoint IS the current law, so the back half of a curriculum run
      trains the distribution vg1/vg2 trained. D5 is unchanged as an
      ENDPOINT statement; `mix` never calls set_u_stage (asserted).
  U2. eval-law cell (`fixed_cell=(K, R)`): the U train row is drawn
      under the eval cell's own law — (K, R) fixed, straddle off,
      force_post coin at U_EVAL_DECOR — but from pool="train", so the
      R6 held-out discipline is intact. Diagnoses the D6 train/eval
      distribution gap.
  U3. STRICT-SUBSET multiprobe (`multiprobe=True`): probe 1 is the D2
      probe of the episode, verbatim, so the first-probe slot's joint
      distribution (ctx, probe, answer) equals the single-probe train
      law exactly; then K-2 of the remaining K-1 keys are probed in
      random order, so at least ONE key is never probed and the
      query-blind set-difference ("elimination") readout is never
      determined — the rev_residue R3 objection to probing ALL K keys.
      Elimination is not free: its measured closed-form ceiling per
      probe slot is committed in u_plateau_readouts.txt. Training rows
      only; the eval pools stay single-probe.

vg3 FF COMBINED WAVE (remedy_proposals_draft.md §2, FF-mixture-economics
+ FF-task-structure with explicit-erase DEFERRED to iteration 4;
measurements in results/p8/bench/ff_mixture_economics.{py,txt} and
results/p8/bench/ff_task_structure.{py,txt}). Two new recipe NAMES, no
generator law change and no draw-law change on any existing recipe — so
mix/umix/ffmix stay byte-identical and no golden hash retires:

  FF1. `ffmix90` = FF .90 / LM .10 (MIX_FRACS row only). The economics
       lever named by the vg1/vg2 remedy list, run at its own name so
       the vg2 ffmix rows stay reproducible. MEASURED effect (the
       panel's "+4% answers/step" is the small half): the aligned-step
       share moves 0.939 -> 0.978 and FF answers/step 15.03 -> 15.65,
       but the SURVIVING LM gradient mass drops 2.78x (442 -> 159
       tokens/step at B=16, 2-seed mean) and the LM-step cadence
       stretches 1-in-16 to 1-in-46 — the vector lever is an
       LM-interference lever, not a density lever. LM is never 0 in ANY
       row: `Streamer._refill` (p7/data.py) loops
       `while len(buf_ids) < need` and `continue`s
       on a None draw, so a mixture whose every draw routes to the
       aligned queue never fills the packed buffer and hangs forever —
       LM > 0 is mechanically required by the streamer, not just by the
       language prior (measured, ff_mixture_economics.txt PART D).
  FF2. `ffcur` = the flips_hi CURRICULUM recipe: the ffmix vector
       verbatim (FF .75 / LM .25 — density and LM share held fixed so
       the task-structure lever is isolated) plus a train-time staged
       command depth, `ff_stage_v1(it)` + `MixedStreamer.set_ff_stage`.
       S1 (flips_hi=1) makes P(`<unset>`) = 0 BY CONSTRUCTION (the
       first command per register is always SET), so the constant-
       answer basin — the answer marginal's 79/256 = 0.30859 mass point
       on `<unset>`, bit-exact the vg1/vg2 FF plateau — does not exist
       while the key-conditional retrieval circuit forms. S3 IS the
       binding D8 law byte-for-byte. Stage cuts 20000/28000 are the
       CRITIC's calibration, not the designer's 10k/16k: at the
       measured 15.03 answers/step, 20k of S1 buys ~300k supervised
       answers against the umix first-movement precedent of ~286k
       (0.054@19k), where 10k would have bought only ~150k. The stage
       is a PURE FUNCTION of `it` (the F3 REC-ramp mechanism), so
       --resume-full is stage-exact with no new stream state.
       Eval pools, gate cells and the D8 draw laws are UNTOUCHED, so
       gate numbers stay comparable to vg1/vg2 (pool shas in
       test_tasks.py::test_ff_eval_pool_bytes).

  NOT implemented (deferred to iteration 4 by decision, 2026-08-17):
  the explicit-erase (EE) surface `"<reset> k <unset> ."`. EE pools are
  a new distribution and carry their own SH-audit obligation; nothing
  in this module has an explicit_reset knob.

New checkpoints only; V3.1 mixture arms are never scored against P7
numbers (R24)."""

from __future__ import annotations

import random

from p7.data import (V, VocabV3, Streamer, held_out, fact_tokens,
                     probe_tokens, lm_episode, recall_episode_packed_f3,
                     _tok, _filler, F3_K_WEIGHTS, MAX_EP_TOKENS)
from n2.data import KEY_NOUNS, FILLER

# ---------------------------------------------------------------- vocab

P8_TOKENS = ["<set>", "<reset>", "<unset>", "<mark>", "<ref>",
             "parity", "even", "odd"]


class VocabV31(VocabV3):
    """V3.1 = V3 + P8_TOKENS appended (append-only ids: rows
    0..V3.size-1 of any V3 embedding line up under V3.1 — R24)."""

    def __init__(self):
        super().__init__()
        for w in P8_TOKENS:
            assert w not in self.stoi, f"V3.1 token collides with V3: {w}"
            self.stoi[w] = self.size
            self.itos[self.size] = w
            self.size += 1


V31 = VocabV31()

# ------------------------------------------------------------- helpers

U_TARGET = 300          # D3: fixed token target for U episode rows
FF_TARGET = 300
GAP_HI, LONG_TAIL = 8, True   # D5: hardest-stage geometry, fixed
U_EVAL_DECOR = 0.5      # R2 decorrelation coin on the U eval cells

# vg3 U1: v1 staged train geometry (default OFF; --u-curriculum v1).
# Stage 0 runs to 6000 and the ramp closes at 24000 onto the FROZEN
# endpoint, so the back half of a 48k row trains today's distribution.
# Pacing rationale (U-lever-first §2.1): umix delivers 15.04 aligned
# answers/step at B=16 (MEASURED through MixedStreamer.batch in
# results/p8/bench/u_plateau_readouts.txt PART E; ff_severing_survival's
# 15.2 is ~1% high — see that file's reconciliation note), so 6000
# stage-0 steps buy ~90k supervised answers and the post-ramp 24k steps
# buy ~361k.
U_STAGE0_END, U_RAMP_END = 6000, 24000
U_STAGE0_GEOM = (0, False, 120)     # (gap_hi, long_tail, target)


def u_stage_v1(it: int) -> tuple[int, bool, int]:
    """The frozen v1 staged-geometry table as a PURE FUNCTION of the
    step index — the F3 REC-ramp mechanism (train.py's stage block), so
    --resume-full needs no new stream state: the stage is recomputed
    from `it` every loop iteration and an exact continuation lands on
    the same stage by construction. long_tail is F3 convention: tail
    only at the final stage. Endpoint == (GAP_HI, LONG_TAIL, U_TARGET),
    i.e. the binding D3/D5 law."""
    g0, lt0, t0 = U_STAGE0_GEOM
    if it < U_STAGE0_END:
        return g0, lt0, t0
    if it < U_RAMP_END:
        f = (it - U_STAGE0_END) / (U_RAMP_END - U_STAGE0_END)
        return (round(g0 + (GAP_HI - g0) * f), lt0,
                t0 + round((U_TARGET - t0) * f))
    return GAP_HI, LONG_TAIL, U_TARGET


# vg3 FF2: the flips_hi curriculum (default OFF — only --recipe ffcur
# drives it). FF_FLIPS_HI is the BINDING D8 law (per-register command
# count ~ U{1..flips_hi}); S1/S2 are strictly easier train-time laws and
# the schedule ENDS on the binding law with 20k steps left at it.
# Cut provenance (the FF-task-structure critic's repair, measured):
# ffcur delivers 15.03 aligned answers/step at B=16 (2-seed mean)
# (results/p8/bench/ff_mixture_economics.txt PART A), so S1-end at
# 20000 buys ~300k supervised answers — above the umix first-movement
# precedent (~286k = 19k x 15.04, gate_u_latest 0.054@19k, Amendment 2);
# the designer's 10k/16k would have bought ~150k, i.e. an S1-end read
# taken before the only comparable trajectory had moved at all.
FF_FLIPS_HI = 3
FF_S1_END, FF_S2_END = 20000, 28000


def ff_stage_v1(it: int) -> int:
    """The frozen v1 FF command-depth schedule as a PURE FUNCTION of the
    step index — the F3 REC-ramp mechanism (train.py's stage block), so
    --resume-full needs no new stream state: the stage is recomputed
    from `it` every loop iteration and an exact continuation lands on
    the same stage by construction. Endpoint == FF_FLIPS_HI, i.e. the
    binding D8 law; monotone; idempotent."""
    if it < FF_S1_END:
        return 1
    if it < FF_S2_END:
        return 2
    return FF_FLIPS_HI


# vg3 U3: derived row-length bound for STRICT-SUBSET multiprobe rows.
# A multiprobe row is one make_u_episode row (asserted <= MAX_EP_TOKENS
# by the generator) plus at most K-2 extra (probe, answer) pairs, each
# at most U_PROBE_TOKENS_MAX + 1 tokens. Derived, not empirical (the
# U-lever-first critic's repair): with max K = 4 the bound is
# 460 + 2 * 10 = 480 <= 511, so `_aligned_batch`'s n - 1 <= T = 512
# assert can never be reached. Measured max over 100k draws is in
# results/p8/bench/u_plateau_readouts.txt.
U_PROBE_TOKENS_MAX = 9        # "what is the word for K ? answer :"
U_ROW_MAX = MAX_EP_TOKENS + (max(F3_K_WEIGHTS) - 2) * (
    U_PROBE_TOKENS_MAX + 1)


def _draw_val(rng: random.Random, key: str, pool: str,
              used: list[str]) -> str:
    """One value nonce for `key` under the held-out discipline (D4):
    train -> non-held-out candidates only, heldout -> held-out only,
    any -> all; always distinct from `used` (appended in place)."""
    if pool == "train":
        cand = [v for v in V31.nonces if not held_out(key, v)
                and v not in used]
    elif pool == "heldout":
        cand = [v for v in V31.nonces if held_out(key, v)
                and v not in used]
    else:
        cand = [v for v in V31.nonces if v not in used]
    v = rng.choice(cand)
    used.append(v)
    return v


def _final_gap(rng: random.Random, gap_hi: int, long_tail: bool):
    """The probe-side gap, P7 stage rule, identical across cells (D3)."""
    n = rng.randint(0, gap_hi)
    if long_tail and rng.random() < 0.25:
        n = rng.randint(gap_hi, 30)
    return _filler(rng, n)


def _interior_fill(rng: random.Random, n_slots: int, budget: int):
    """Distribute filler sentences over n_slots interior gaps until the
    token budget is exhausted (D3: no rejection, length ~ target)."""
    slots: list[list[str]] = [[] for _ in range(n_slots)]
    used = 0
    while True:
        s = _tok(rng.choice(FILLER))
        if used + len(s) > budget:
            break
        slots[rng.randrange(n_slots)].extend(s)
        used += len(s)
    return slots


# ------------------------------------------------------------------- U

def make_u_episode(rng: random.Random, K: int = 2, R: int = 1,
                   pool: str = "train", gap_hi: int = GAP_HI,
                   long_tail: bool = LONG_TAIL, straddle: bool = False,
                   force_post: bool | None = None,
                   target: int = U_TARGET):
    """One U episode: key A bound then rebound R times, K-1 distractors
    bound once (untouched in-episode), ONE probe (R3). See module
    docstring D1-D7. force_post: True -> >=1 value write after the
    probed key's final binding (R2 decorrelation cell), False -> none,
    None -> natural interleave; realized count is metadata
    `post_writes` either way. Constraints: straddle requires
    force_post=None (D7). `target` is D3's interior token budget and is
    used ONLY in the budget line; it is a vg3 U1 TRAIN-lane knob
    (default = U_TARGET = the frozen law), and every eval caller leaves
    it at the default, so eval pools are byte-identical."""
    assert K >= 2 and 1 <= R <= 4
    assert not (straddle and force_post is not None), \
        "straddle cells use force_post=None (D7)"
    keys = rng.sample(KEY_NOUNS, K)
    a_key, d_keys = keys[0], keys[1:]
    used: list[str] = []
    a_vals = [_draw_val(rng, a_key, pool, used) for _ in range(R + 1)]
    d_vals = [_draw_val(rng, dk, pool, used) for dk in d_keys]

    # probe key first (placement constraints depend on it) — D2
    if rng.random() < 0.5:
        p_key, p_kind = a_key, "latest"
        d_star = None
    else:
        p_kind = "retain"
        d_star = d_keys[0] if straddle else rng.choice(d_keys)
        p_key = d_star

    # events: (key, val); chain order preserved by construction
    events: list[tuple[str, str]] = [(a_key, v) for v in a_vals]

    def chain_idx(i):   # current index of chain event i (all a_key)
        return [j for j, e in enumerate(events) if e[0] == a_key][i]

    d_order = list(zip(d_keys, d_vals))
    rng.shuffle(d_order)
    deferred = None
    for dk, dv in d_order:
        if straddle and dk == d_keys[0]:
            # first evidence before the first rebind (T5)
            events.insert(rng.randint(0, chain_idx(1)), (dk, dv))
        elif force_post is True and (
                (p_kind == "latest" and deferred is None and
                 dk == d_order[-1][0]) or dk == d_star):
            deferred = (dk, dv)     # placed under a post/anti constraint
        elif force_post is False and p_kind == "latest":
            events.insert(rng.randint(0, chain_idx(R)), (dk, dv))
        elif force_post is False and dk == d_star:
            deferred = (dk, dv)     # goes last
        else:
            events.insert(rng.randint(0, len(events)), (dk, dv))
    if deferred is not None:
        dk, dv = deferred
        if force_post is True and p_kind == "latest":
            events.insert(rng.randint(chain_idx(R) + 1, len(events)),
                          (dk, dv))
        elif force_post is True:                   # probe = d*, not last
            events.insert(rng.randint(0, len(events) - 1), (dk, dv))
        else:                                      # False, probe = d*
            events.append((dk, dv))
    if straddle:
        # restate after the last rebind (T5: evidence straddles)
        events.insert(rng.randint(chain_idx(R) + 1, len(events)),
                      (d_keys[0], d_vals[0]))
        if K == 2:
            # forced post-restate same-pairing write of the non-probed
            # key (SH-U2/D7 amended): at K=2 the restate insert range
            # is degenerate (nothing can follow it), so without this
            # the restate is deterministically the final fact and both
            # probe kinds collapse to a 2-fact window read.
            events.append((a_key, a_vals[-1]) if p_kind == "retain"
                          else (d_keys[0], d_vals[0]))

    probe = probe_tokens(rng, p_key)
    answer = a_vals[-1] if p_kind == "latest" else dict(
        zip(d_keys, d_vals))[p_key]

    n_fact = 7 * len(events)
    fin = _final_gap(rng, gap_hi, long_tail)
    budget = target - n_fact - len(fin) - len(probe) - 2
    slots = _interior_fill(rng, len(events), max(budget, 0))

    toks: list[str] = []
    fact_val_pos: list[int] = []
    for i, (k, v2) in enumerate(events):
        toks.extend(slots[i])
        ft = fact_tokens(k, v2)
        fact_val_pos.append(len(toks) + ft.index(v2))
        toks.extend(ft)
    toks.extend(fin)

    idx_final = max(i for i, e in enumerate(events) if e[0] == p_key)
    post_writes = len(events) - 1 - idx_final
    if force_post is True:
        assert post_writes >= 1
    if force_post is False:
        assert post_writes == 0
    ep_len = len(toks) + len(probe) + 2
    assert ep_len <= MAX_EP_TOKENS, f"U episode too long: {ep_len}"
    return {
        "ctx": toks, "probe": probe, "answer": answer,
        "keys": keys, "a_key": a_key, "a_vals": a_vals,
        "d_pairs": list(zip(d_keys, d_vals)),
        "probe_key": p_key, "probe_kind": p_kind,
        "events": events, "fact_val_pos": fact_val_pos,
        "post_writes": post_writes, "straddle": straddle,
        "dist": len(toks) + len(probe) - fact_val_pos[idx_final],
        "ep_len": ep_len, "K": K, "R": R,
    }


def u_eval_episodes(seed: int, K: int, R: int, n: int,
                    decor_frac: float = U_EVAL_DECOR,
                    straddle: bool = False,
                    pool: str = "heldout"):
    """Eval cell (K, R): every pairing held out (R6). decor_frac of
    episodes force a post-final-binding write (R2, >=1/3 required;
    default 1/2); the rest interleave naturally. Split cells on the
    per-episode `post_writes` metadata."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        fp = None
        if not straddle and rng.random() < decor_frac:
            fp = True
        out.append(make_u_episode(rng, K, R, pool=pool,
                                  straddle=straddle, force_post=fp))
    return out


def u_train_row(rng: random.Random, straddle_frac: float = 0.15,
                gap_hi: int = GAP_HI, long_tail: bool = LONG_TAIL,
                target: int = U_TARGET,
                fixed_cell: tuple[int, int] | None = None,
                multiprobe: bool = False):
    """Training U episode as an aligned (ids, mask) row (D6).

    All keyword knobs are the vg3 U-ladder levers and every default is
    the frozen law, so the default call consumes the identical rng
    sequence and returns the identical row as the pre-vg3 code:

      gap_hi/long_tail/target  U1 staged geometry (set_u_stage)
      fixed_cell=(K, R)        U2 eval-law cell: the eval draw law
                               (fixed K/R, no straddle, force_post coin
                               at U_EVAL_DECOR) on pool="train"
      multiprobe               U3 strict-subset multiprobe: probe 1 is
                               the episode's own D2 probe (so the first
                               slot matches eval exactly), then K-2 of
                               the other K-1 keys in random order — one
                               key is ALWAYS left unprobed, so the
                               query-blind elimination readout is never
                               determined.
    """
    if fixed_cell is None:
        K = rng.choice(F3_K_WEIGHTS)
        R = rng.randint(1, 4)
        straddle = rng.random() < straddle_frac
        force_post = None
    else:                              # U2: the eval cell's own law
        K, R = fixed_cell
        straddle = False
        force_post = True if rng.random() < U_EVAL_DECOR else None
    ep = make_u_episode(rng, K, R, pool="train", gap_hi=gap_hi,
                        long_tail=long_tail, straddle=straddle,
                        force_post=force_post, target=target)
    toks = ep["ctx"] + ep["probe"] + [ep["answer"]]
    sup = [len(toks) - 1]              # supervised answer positions
    if multiprobe:
        answers = dict(ep["d_pairs"])
        answers[ep["a_key"]] = ep["a_vals"][-1]
        rest = [k for k in ep["keys"] if k != ep["probe_key"]]
        rng.shuffle(rest)
        for k in rest[:K - 2]:         # strict subset: >=1 key unprobed
            toks.extend(probe_tokens(rng, k))
            toks.append(answers[k])
            sup.append(len(toks) - 1)
    toks.append("<eos>")
    ids = V31.enc(toks)
    assert len(ids) <= U_ROW_MAX, f"U row too long: {len(ids)}"
    mask = [0] * len(ids)
    for i in sup:
        mask[i] = 1                    # one supervised token per probe
    return ids, mask


# ------------------------------------------------------------------ FF

def make_ff_episode(rng: random.Random, R: int = 3, pool: str = "train",
                    gap_hi: int = GAP_HI, long_tail: bool = LONG_TAIL,
                    flips_hi: int = FF_FLIPS_HI):
    """One multi-flip-flop episode: R registers, interleaved
    "<set> k v ." / "<reset> k ." commands (first per register is SET),
    ONE probe uniform over registers; answer = current value or
    "<unset>" (D8). Command->probe distance randomized by interleaving
    + gap draws (R2)."""
    assert 3 <= R <= 12 and flips_hi >= 1
    keys = rng.sample(KEY_NOUNS, R)
    used: list[str] = []
    scripts = []
    for k in keys:
        cmds = [("set", k, _draw_val(rng, k, pool, used))]
        for _ in range(rng.randint(1, flips_hi) - 1):
            if rng.random() < 0.5:
                cmds.append(("set", k, _draw_val(rng, k, pool, used)))
            else:
                cmds.append(("reset", k))
        scripts.append(cmds)
    events = []                        # weighted merge, per-reg order
    rem = [list(c) for c in scripts]
    while any(rem):
        i = rng.choices(range(R), weights=[len(c) for c in rem])[0]
        events.append(rem[i].pop(0))
    probe_key = keys[rng.randrange(R)]

    state: dict[str, str] = {}
    for cmd in events:
        state[cmd[1]] = cmd[2] if cmd[0] == "set" else "<unset>"
    answer = state[probe_key]

    probe = probe_tokens(rng, probe_key)
    n_cmd = sum(4 if c[0] == "set" else 3 for c in events)
    fin = _final_gap(rng, gap_hi, long_tail)
    budget = FF_TARGET - n_cmd - len(fin) - len(probe) - 2
    slots = _interior_fill(rng, len(events), max(budget, 0))

    toks: list[str] = []
    cmd_pos: list[int] = []
    for i, cmd in enumerate(events):
        toks.extend(slots[i])
        cmd_pos.append(len(toks))
        if cmd[0] == "set":
            toks.extend(["<set>", cmd[1], cmd[2], "."])
        else:
            toks.extend(["<reset>", cmd[1], "."])
    toks.extend(fin)
    last_i = max(i for i, c in enumerate(events) if c[1] == probe_key)
    ep_len = len(toks) + len(probe) + 2
    assert ep_len <= 512, f"FF episode too long: {ep_len}"
    return {
        "ctx": toks, "probe": probe, "answer": answer,
        "keys": keys, "events": events, "cmd_pos": cmd_pos,
        "probe_key": probe_key, "state": state,
        "set_pairs": [(c[1], c[2]) for c in events if c[0] == "set"],
        "dist": len(toks) + len(probe) - cmd_pos[last_i],
        "ep_len": ep_len, "R": R,
    }


def ff_eval_episodes(seed: int, R: int, n: int, pool: str = "heldout",
                     flips_hi: int = FF_FLIPS_HI):
    """FF eval cell. `flips_hi` defaults to the binding D8 law, so every
    frozen cell (seeds 980-989) is byte-identical — the vg3 knob exists
    only for the ffcur S1-SURFACE DIAGNOSTIC cell (gates.gate_ff_s1),
    which is a NEW pool at its own seed band, logged and never gating:
    on an S1-law pool no answer is `<unset>`, so the constant readout
    scores 0.000 there and 'is retrieval forming?' is read at its own
    1.000 ceiling instead of through the frozen cell, where first-SET
    generalization (0.31641) sits 2 episodes from the floor (0.30859)."""
    rng = random.Random(seed)
    return [make_ff_episode(rng, R, pool=pool, flips_hi=flips_hi)
            for _ in range(n)]


def ff_train_row(rng: random.Random, flips_hi: int = FF_FLIPS_HI):
    """Training FF episode as an aligned (ids, mask) row.

    vg3 FF2: `flips_hi` is the ONE staged parameter of the ffcur
    curriculum (MixedStreamer.set_ff_stage / ff_stage_v1). Its default
    is the binding D8 law, so the default call consumes the identical
    rng sequence and returns the identical row as the pre-vg3 code —
    the R draw below is unchanged at every stage, only command DEPTH
    moves. At flips_hi=1 every register gets exactly one command and it
    is a SET, so P(`<unset>`) = 0 by construction: the constant-answer
    basin does not exist while the retrieval circuit forms.

    LANE CHANGE (task_designs.md Amendment 2, pending): FF trained on the
    PACKED lane through the task-validity gates and its single terminal
    answer survived the O2 severing mask only 42.5% of the time — an
    episode of length L with a terminal supervised token survives a
    T-window with probability ~(T-L)/T, and FF episodes are ~300 tokens
    in a 512 window. That is measured, with the length bias that comes
    with it, in results/p8/bench/ff_severing_survival.py. FF now rides
    the same episode-aligned lane as U and PAR (100% survival, no
    length/distance bias). The generator itself is UNCHANGED — this is a
    batching-lane change only, so every FF eval pool and gate cell is
    byte-identical to the pre-change ones."""
    ep = make_ff_episode(rng, rng.randint(3, 6), pool="train",
                         flips_hi=flips_hi)
    ids = V31.enc(ep["ctx"] + ep["probe"] + [ep["answer"], "<eos>"])
    mask = [0] * len(ids)
    mask[-2] = 1
    return ids, mask


# ----------------------------------------------------------------- PAR

PAR_BODY = 384          # D9: fixed body length, all PAR episodes
PAR_BAND = 96           # last-marker band width (content positions)
PAR_EVAL_K_MAX = 64


def make_par_episode(rng: random.Random, k: int | None = None,
                     k_hi: int = 16, unary_ref: bool = False):
    """One parity episode: exactly k "<mark>" tokens overwrite filler in
    a fixed-length body; answer = parity of k. Geometry (R15/D9): the
    LAST marker's content position ~ uniform over the fixed band
    [Lc-96, Lc-1] independent of k; the other k-1 markers uniform below
    it; body length constant, so k is decorrelated from both length and
    last-marker position by construction (self-tested). unary_ref
    (T22): every content token is followed by a "<ref>" tick (body
    length unchanged, content halved)."""
    Lc = PAR_BODY // 2 if unary_ref else PAR_BODY
    if k is None:
        k = rng.randint(0, k_hi)
    assert 0 <= k <= PAR_EVAL_K_MAX <= Lc - PAR_BAND + 1
    content: list[str] = []
    while len(content) < Lc:
        content.extend(_tok(rng.choice(FILLER)))
    content = content[:Lc]
    last = None
    if k > 0:
        last = rng.randint(Lc - PAR_BAND, Lc - 1)
        pos = rng.sample(range(last), k - 1) + [last]
        for p in pos:
            content[p] = "<mark>"
    if unary_ref:
        body = []
        for c in content:
            body.extend([c, "<ref>"])
        last_body = None if last is None else 2 * last
    else:
        body, last_body = content, last
    probe = ["parity", "?", "answer", ":"]
    answer = "even" if k % 2 == 0 else "odd"
    return {
        "ctx": body, "probe": probe, "answer": answer, "k": k,
        "last_mark_pos": last_body, "unary_ref": unary_ref,
        "ep_len": len(body) + len(probe) + 2,
    }


def par_eval_episodes(seed: int, k: int, n: int,
                      unary_ref: bool = False):
    """Eval cell at exact count k (sweep k<=64; curve criterion M11)."""
    rng = random.Random(seed)
    return [make_par_episode(rng, k=k, unary_ref=unary_ref)
            for _ in range(n)]


def par_row(rng: random.Random, k_hi: int = 16,
            unary_ref: bool = False):
    ep = make_par_episode(rng, k_hi=k_hi, unary_ref=unary_ref)
    ids = V31.enc(ep["ctx"] + ep["probe"] + [ep["answer"], "<eos>"])
    mask = [0] * len(ids)
    mask[-2] = 1
    return ids, mask


# ------------------------------------------------------------ streamers

MIX_REC, MIX_U, MIX_FF, MIX_LM = 0.375, 0.1875, 0.1875, 0.25
assert abs(MIX_REC + MIX_U + MIX_FF + MIX_LM - 1.0) < 1e-12

# Family-pure validity mixtures (task_designs.md §3, bound there): the
# D10 PAR convention applied to U and FF — .75 family / .25 LM, same
# per-episode-draw rule (D11), same D5/D6/D8 draw laws, vocab V3.1.
# Used ONLY by the §8 task-validity gates. The `mix` row's thresholds
# are dyadic and unchanged, so the mix stream stays byte-identical
# through this generalization (golden hashes in test_tasks.py).
# vg3 FF adds two rows and edits none (remedy_proposals_draft.md §2):
#   ffmix90  the mixture-economics lever, FF .90 / LM .10
#   ffcur    the task-structure lever, ffmix's vector VERBATIM (density
#            and LM share held fixed) + the staged flips_hi train law
# Both are new NAMES, so every existing stream — incl. the frozen §4
# `mix` and the vg2 `ffmix` rows — stays byte-identical and no golden
# hash retires.
FAMILY_PURE = 0.75
MIX_FRACS: dict[str, tuple[float, float, float, float]] = {
    "mix":     (MIX_REC, MIX_U, MIX_FF, MIX_LM),
    "umix":    (0.0, FAMILY_PURE, 0.0, 1.0 - FAMILY_PURE),
    "ffmix":   (0.0, 0.0, FAMILY_PURE, 1.0 - FAMILY_PURE),
    "ffmix90": (0.0, 0.0, 0.90, 0.10),
    "ffcur":   (0.0, 0.0, FAMILY_PURE, 1.0 - FAMILY_PURE),
}
assert all(abs(sum(f) - 1.0) < 1e-12 for f in MIX_FRACS.values()), \
    "a MIX_FRACS row does not sum to 1"
# Hang guard (measured, ff_mixture_economics.txt PART D): with LM = 0
# every _draw_episode of a family-pure mixture routes to the aligned
# queue and returns None, and Streamer._refill loops forever waiting
# for a packed buffer that can never fill. LM > 0 is a mechanical
# requirement of the streamer, not a preference — a future row with
# LM = 0 would hang the trainer at step 0 with no error.
assert all(f[3] > 0.0 for f in MIX_FRACS.values()), \
    "a MIX_FRACS row has LM fraction 0: Streamer._refill would hang " \
    "forever (every draw routes to the aligned queue, the packed " \
    "buffer never fills) — see results/p8/bench/ff_mixture_economics.py"


def _aligned_batch(rows, T: int, device: str):
    """Episode-aligned (x, y, m): one episode per row starting at
    position 0, right-padded with <pad> — exact under strict causality
    (the gate-lane precedent; harness right-pad test)."""
    import torch
    B = len(rows)
    x = torch.zeros((B, T), dtype=torch.long)
    y = torch.zeros((B, T), dtype=torch.long)
    m = torch.zeros((B, T), dtype=torch.float32)
    for b, (ids, mask) in enumerate(rows):
        n = len(ids)
        assert n - 1 <= T, f"aligned row too long: {n - 1} > {T}"
        x[b, :n - 1] = torch.tensor(ids[:-1])
        y[b, :n - 1] = torch.tensor(ids[1:])
        m[b, :n - 1] = torch.tensor(mask[1:], dtype=torch.float32)
    return x.to(device), y.to(device), m.to(device)


class MixedStreamer(Streamer):
    """P8 mixture stream, one class per MIX_FRACS configuration:

      mixture="mix"   REC .375 / U .1875 / FF .1875 / LM .25 (§4 frozen
                      numbers — every 8B arm)
      mixture="umix"  U .75 / LM .25   (family-pure, §3/§8 validity)
      mixture="ffmix" FF .75 / LM .25  (family-pure, §3/§8 validity)
      mixture="ffmix90"  FF .90 / LM .10 (vg3 FF1 economics lever)
      mixture="ffcur"    FF .75 / LM .25, ffmix's vector verbatim, +
                      the staged flips_hi train law (vg3 FF2)

    Per-EPISODE draw (D11); REC/LM ride the packed window stream (O2
    severing mask, set_stage curriculum on REC only — D5); U and FF
    episodes queue and emit as episode-aligned batches whenever B are
    available (loss_mask.md §4), so realized proportions equal the draw
    fractions exactly in `counts`. FF joined the aligned lane in
    task_designs.md Amendment 2 (pending) — see ff_train_row. A family
    absent from the configuration is never drawn and its count stays 0.
    Model vocab must be V31.size. --resume-full covers every
    configuration: train.py's stream_state saves align_queue + counts
    alongside the packed buffers.

    vg3 U ladder: the U train lane carries (u_gap_hi, u_long_tail,
    u_target) staged geometry via set_u_stage(), plus the constructor
    knobs u_cell (U2 eval-law cell) and u_multiprobe (U3 strict-subset
    multiprobe). Defaults are the frozen law, so an unconfigured
    streamer is byte-identical to the pre-vg3 one. The stage is NOT
    checkpointed: train.py recomputes it from `it` every iteration
    (u_stage_v1), exactly like the F3 REC ramp, so --resume-full is
    stage-exact for free; u_cell/u_multiprobe are CRITICAL_ARGS and a
    resume that changes them is refused by check_cfg.

    vg3 FF ladder: the FF train lane carries ff_flips_hi via
    set_ff_stage() (ff_stage_v1). Same mechanism, same guarantees — the
    default is the binding D8 law FF_FLIPS_HI, so an unconfigured
    streamer (incl. every ffmix/ffmix90 run) is byte-identical to the
    pre-vg3 one, and the stage is recomputed from `it` rather than
    checkpointed. `recipe` is already in CRITICAL_ARGS, so a resume
    that swaps ffmix <-> ffcur is refused."""

    def __init__(self, seed: int, straddle_frac: float = 0.15,
                 mixture: str = "mix",
                 u_cell: tuple[int, int] | None = None,
                 u_multiprobe: bool = False):
        assert mixture in MIX_FRACS, f"unknown mixture {mixture!r}"
        super().__init__(seed, recipe="f3")
        self.mixture = mixture
        self.fracs = MIX_FRACS[mixture]
        self.straddle_frac = straddle_frac
        # rows for the episode-aligned lane, in draw order (U and FF);
        # named u_queue before Amendment 2, when U was its only user
        self.align_queue: list = []
        self.counts = {"rec": 0, "u": 0, "ff": 0, "lm": 0}
        # vg3 FF-ladder state on the FF TRAIN lane; default = the
        # binding D8 command-depth law (set by train.py for ffcur only)
        self.ff_flips_hi = FF_FLIPS_HI
        # vg3 U-ladder state on the U TRAIN lane; defaults = frozen law
        self.u_gap_hi, self.u_long_tail = GAP_HI, LONG_TAIL
        self.u_target = U_TARGET
        self.u_cell = tuple(u_cell) if u_cell is not None else None
        self.u_multiprobe = bool(u_multiprobe)
        assert mixture != "mix" or (self.u_cell is None
                                    and not self.u_multiprobe), \
            "the frozen `mix` recipe refuses U-lane knobs: changing " \
            "them changes the §4 production stream (golden hashes) " \
            "and needs its own task_designs amendment"

    def set_u_stage(self, gap_hi: int, long_tail: bool,
                    target: int) -> None:
        """vg3 U1 staged train geometry (the U analogue of set_stage's
        REC ramp — D5 remains the ENDPOINT statement). Refused on the
        frozen `mix` recipe: propagating the U curriculum into the
        production mixture retires the mix golden hashes and is its own
        amendment (remedy_proposals_draft.md §1)."""
        assert self.mixture != "mix", \
            "set_u_stage on the frozen `mix` recipe: propagation into " \
            "the production mixture is a separate amendment (it " \
            "retires the mix golden hashes)"
        self.u_gap_hi, self.u_long_tail, self.u_target = (
            gap_hi, long_tail, target)

    def set_ff_stage(self, flips_hi: int) -> None:
        """vg3 FF2 staged command depth (the FF analogue of set_stage's
        REC ramp and of set_u_stage — D8 remains the ENDPOINT
        statement). Idempotent; train.py calls it every iteration with
        ff_stage_v1(it), so --resume-full is stage-exact with no new
        stream state. Refused on the frozen `mix` recipe: propagating
        the FF curriculum into the production mixture retires the mix
        golden hashes and is its own amendment
        (remedy_proposals_draft.md §2)."""
        assert self.mixture != "mix", \
            "set_ff_stage on the frozen `mix` recipe: propagation into " \
            "the production mixture is a separate amendment (it " \
            "retires the mix golden hashes)"
        assert flips_hi >= 1, f"flips_hi must be >= 1 (got {flips_hi})"
        self.ff_flips_hi = flips_hi

    def _draw_episode(self):
        f_rec, f_u, f_ff, _ = self.fracs
        r = self.rng.random()
        if r < f_rec:
            self.counts["rec"] += 1
            return recall_episode_packed_f3(self.rng, self.gap_hi,
                                            self.long_tail)
        if r < f_rec + f_u:
            self.counts["u"] += 1
            self.align_queue.append(u_train_row(
                self.rng, self.straddle_frac, gap_hi=self.u_gap_hi,
                long_tail=self.u_long_tail, target=self.u_target,
                fixed_cell=self.u_cell, multiprobe=self.u_multiprobe))
            return None
        if r < f_rec + f_u + f_ff:
            self.counts["ff"] += 1
            self.align_queue.append(
                ff_train_row(self.rng, flips_hi=self.ff_flips_hi))
            return None
        self.counts["lm"] += 1
        return lm_episode(self.rng)

    def batch(self, B: int, T: int, device: str):
        if len(self.align_queue) >= B:
            rows = self.align_queue[:B]
            del self.align_queue[:B]
            return _aligned_batch(rows, T, device)
        return super().batch(B, T, device)


class ParStreamer:
    """PAR run family (separate stream, P8_DESIGN §4): episode-aligned
    rows only — PAR .75 / LM .25 (D10). No curriculum (set_stage is a
    trainer-compat no-op). Model vocab must be V31.size."""

    def __init__(self, seed: int, k_hi: int = 16,
                 unary_ref: bool = False, par_frac: float = 0.75):
        self.rng = random.Random(seed)
        self.k_hi = k_hi
        self.unary_ref = unary_ref
        self.par_frac = par_frac

    def set_stage(self, gap_hi: int, long_tail: bool) -> None:
        pass

    def batch(self, B: int, T: int, device: str):
        rows = []
        for _ in range(B):
            if self.rng.random() < self.par_frac:
                rows.append(par_row(self.rng, self.k_hi,
                                    self.unary_ref))
            else:
                rows.append(lm_episode(self.rng))
        return _aligned_batch(rows, T, device)
