# N2 results — stage-0 calibration: positive at K=1, calibrated negative at K=2

Date: 2026-08-15. Design: N2_DESIGN.md; adversarial context: ADVERSARIAL3.md.

## Stage 0 ladder (GPT ~10M, answer-only loss, 64-nonce vocab)

| stage | config | gate (held-out pairings) | verdict |
|---|---|---|---|
| L1 | K=1, no filler | 0 → **1.0** by step 3000 | PASS — calibration lever works (cf. N1's 0.0) |
| L2 | K=2, deranged, no filler | 0.0625 @ 6k steps | FAIL |
| L2 escalation (pre-declared, steps ×2) | +6k steps | 0.0625 (flat) | FAIL — not undertraining |

## Adversarial decomposition of the L2 failure

Diagnostic on the L2b checkpoint (same-format probes, train pool):
**in-order EM 0.042 vs deranged EM 0.042.** Order is irrelevant; the model
simply does not acquire two simultaneous arbitrary bindings at this
scale/recipe, while one binding is mastered to 1.0.

- **Mechanism**: ruled out as the blocker — full attention can in
  principle route two bindings; the failure is quantitative.
- **Curriculum step**: partially ruled out — doubling steps is flat;
  derangement is not the sticking point. (An intermediate K=2 in-order
  stage would not help, since in-order fails equally.)
- **Capacity/data**: the remaining explanation. A 10M-parameter
  full-attention transformer with ~70M tokens and target-is-loss still
  hits a K=1→K=2 cliff. BDH-CQ's demonstrated positives sit at 150M with
  vastly more task data; the original BDH language floor is 10M. Our
  control calibrates at the very bottom of that regime for one binding
  and not two.

## What this means for the program

1. The N1 insight generalizes: **the prerequisite is the experiment**.
   With the corrected recipe it passes for K=1 in 3k steps — the lever
   (target-is-loss + small vocab) is real and cheap.
2. The sharp four-way BDH table is still one calibrated control away.
   The control now needs either more capacity (~25M, the original BDH
   floor) or more data (×4 tokens at 10M) to hold K≥2 bindings — both
   are 4090-feasible (~0.5–2 h) but were outside N2's pre-registered
   escalation budget, so they are offered as options, not executed.
3. Independent of BDH: a full-attention transformer that learns one
   arbitrary nonce binding to 1.0 but two to ~0.04 at 10M/70M tokens is
   a clean data point on the ICL-capacity frontier of tiny models
   (worth a figure if this ever gets written up).

## Options for the next step (user decision)

- **A. 25M control recalibration** (D=384/L=12 or D=256/L=24): tests the
  capacity hypothesis directly; if the gate passes, proceed to stage-1
  BDH at matched scale.
- **B. ×4 tokens at 10M** (32k steps, same ladder): cheaper test of the
  data hypothesis.
- **C. Stop here**: the program has delivered its methodological payload
  (three regimes + calibration science); the BDH working-memory claim
  remains untested-but-unfalsified at feasible scale, and BDH-CQ's own
  positives require 150M + proprietary recipe.
- **D. Run BDH at 10M against the K=1-calibrated control**: valid only
  for the K=1 regime (bdh-full vs bdh-reset vs gpt-win at K=1) — a
  narrower but real test of whether native BDH state carries a single
  binding beyond a window the control also fails at. Cheap and
  pre-registered-adjacent; weakest version of the sharp table.

Recommendation: A (capacity is the parsimonious blocker; 5b and BDH-CQ
both point at scale/recipe), with D as a cheap parallel probe.
