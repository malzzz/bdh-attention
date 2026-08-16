# P8 pre-registration: loss-mask / window-severing fix (rev_ops O2)

**Date**: 2026-08-16 · **Code**: `p7/data.py` (`Streamer`), branch
`fable-phase8` · **Status**: landed before any P8 training run.

## Defect

`Streamer` packs episodes into one contiguous token stream and cuts fixed
non-overlapping `T=512` windows with no episode alignment; training is
stateless per window (`need_state=False`, `pos0=0`). A supervised token whose
episode START precedes its window start has its context amputated — the
answer is unanswerable from anything the model can see — yet P7 trained on
it (rev_ops O2; for PAR at k=64 this rises to ~80% mislabeled episodes and
makes the row unfalsifiable, hence "episode-aligned batching / loss-mask fix
mandatory first" in P8_DESIGN §4).

## Fix (as implemented)

`Streamer` now tracks `buf_dist[i]` = distance of token `i` from its episode
start, extended in `_refill` (`range(len(ids))` per episode, both recall and
LM episodes) and consumed in `batch()` in parallel with `buf_ids`/`buf_mask`
— the encoding is invariant under buffer front-deletion. For the window
starting at buffer index `s`, the target at `p = s+1+j` is answerable iff its
episode start `p - dist[p] >= s`, i.e. `dist[p] <= j+1`; otherwise its mask
is zeroed. The rule applies to every supervised token (recall answers and LM
filler alike). The `--trunc` arm's data-level truncation semantics are
unchanged: the rule is evaluated against the full window start (trunc is that
arm's design, not a packing artifact).

## Measurement (CPU-only, pre-registered here)

Script: tagged-generator audit over the production `Streamer` (recipe `f3`,
stage-8 geometry `gap_hi=8`/`long_tail=True`, seed 1, `B=16`, `T=512`),
**2048 windows**, comparing the raw packed masks against the emitted masks.
Run 2026-08-16 on the fixed code:

| quantity | value |
|---|---|
| supervised tokens (raw stream) | 138,274 (4,206 answer; 134,068 LM) |
| **before** — severed answer tokens trained on | **1,745 / 4,206 = 41.49%** |
| before — severed LM tokens trained on | 14,851 / 134,068 = 11.08% |
| before — severed overall | 16,596 / 138,274 = 12.00% |
| **after** — severed supervised tokens remaining | **0** (asserted per token) |
| after — supervision retained | 121,678 / 138,274 = 88.00% |

The 41.49% answer-token figure reproduces rev_ops O2's independently sampled
41.5% (REC row, F3 lengths). Note: a ~23% figure circulated in planning notes
for this fix; the measured value is 41.5% and the O2 table agrees — the
measured number governs.

## Pre-registered consequences

1. **Training-distribution change vs P7.** B0 under this fix is not
   distribution-identical to the P7 runs; per P8_DESIGN §2 (B0 row, M5) the
   P7 runs are already demoted to a labeled pure-REC reference row and never
   enter a cross-arm test. All P8 arms train under the fix.
2. Effective supervision per window drops ~12% overall (answer supervision
   ~41.5%); throughput per step is unchanged (masking only). Any
   loss-trajectory comparison against P7 jsonls must account for the
   denominator change (`mb.sum()` shrinks; severed-noise gradient removed).
3. Harness coverage: `p7/test_harness.py::test_loss_mask_severing` asserts,
   on a generated F3 stream (240 windows), that no supervised token in any
   emitted window has its episode start outside that window, that exactly
   the severed ones are zeroed, and that severing actually occurs in the raw
   stream (non-vacuity).
4. This fix is the packing half of the O2 remedy; episode-aligned batching
   for PAR/U (the "better for PAR" option) is owned by the task-generator
   package and is not superseded by this change.

---
**Amendment (2026-08-16, referee fix pass, append-only).** The
§Measurement audit now ships as a committed script + output:
`results/p8/bench/audit_loss_mask.py` / `audit_loss_mask.txt` (the
original run used a session-scratchpad script — the number was right, the
artifact was missing). The committed form is EOS-ground-truth: episode
starts derived from `<eos>` delimiters plus an explicit buffer-head flag,
fully independent of the `buf_dist` bookkeeping under test, and asserts
`emitted mask == raw mask AND answerable` per token. It reproduces the
table above exactly (severed answer 1,745/4,206 = 41.49%; LM
14,851/134,068 = 11.08%; overall 16,596/138,274 = 12.00%; retained
121,678 = 88.00%). `test_loss_mask_severing` (§3 above) gained the same
independence: it now asserts the `buf_dist` chain against `<eos>` ground
truth (dist==0 iff the previous token is `<eos>`, else previous+1), so a
dist-misalignment bug can no longer corrupt both sides of the check.
