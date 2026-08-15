# P7 results

Design: `P7_DESIGN.md` (committed before any run). Status: **in progress**.
All numbers cite files under `results/p7/`.

## R0. Capacity physics at random init (P7-B pilot, pre-registered H6)

Instrument: `p7/capacity.py` (write M facts through the real update; read
back behaviorally and physically per level; ledger identity error 0.0).
File: `results/p7/capacity_random_mult32.json`. n=8 episodes/cell, M probes
each — pilot-sized, flagged per design.

Random-init BDH (mult 32, denom, N=1024/head), gap-0 episodes:

| M | behavioral | read=last-token | read=probe-noun | noun derotated | read=write-key (q=k) | null sparse⁺ (a=565) | null dense-Gauss |
|---|---|---|---|---|---|---|---|
| 1 | 0.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.00 | 1.00 |
| 2 | 0.00 | 0.562 | 0.562 | 0.688 | 0.875 | 1.00 | 1.00 |
| 4 | 0.00 | 0.281 | 0.281 | 0.344 | 0.344 | 1.00 | 1.00 |
| 8 | 0.00 | 0.125 | 0.141 | 0.203 | 0.203 | 1.00 | 1.00 |
| 16 | 0.00 | 0.062 | 0.070 | 0.086 | 0.094 | 1.00 | 1.00 |
| 32 | 0.00 | 0.031 | 0.035 | 0.043 | 0.043 | 0.99 | 1.00 |

Readings (pilot; will be re-measured on trained checkpoints):

1. **At random init the state is not a usable associative memory at any
   M ≥ 2** — retrieval sits at the chance line 1/M for every read key,
   *including the stored key's own write code* (the exact q=k condition).
2. **The matched null retrieves perfectly**, so the failure is not the
   outer-product mechanism per se: it is the geometry of the codes. Two
   drivers, both measured: every fact writes ~7 template tokens (not just
   the key), and dense positive codes (measured density 0.55) have large
   coherent pairwise overlap, so the read returns a positive-weighted
   average of *everything* stored. This is the code-analysis dossier's
   coherent-crosstalk prediction, observed directly.
3. Derotation (killing the RoPE phase mismatch) and reading with the
   noun's code instead of the final token's barely help (0.281 → 0.344 at
   M=4): the crosstalk, not the phase, dominates at init.
4. Consequence for the paper's Claim 7 (Õ(n) facts with "suitably prepared
   keys"): **key preparation is doing all the work in that claim.** The
   architecture's raw state at init provides none of it. The live question
   (H6, trained probes pending): does SGD *construct* prepared keys —
   sparser, decorrelated, template-suppressed — and how far toward the
   null bound does training move the store?

**R0b — n-scaling at init is inert** (`capacity_random_mult128.json`):
mult=128 (N=4096/head) reproduces the mult=32 curve point for point
(write-key read at M=4: 0.34 vs 0.38; chance at M≥8 in both) at matched
~55% density. Capacity at proportional density does not grow with N —
the coherent-crosstalk law, observed. Measured drivers: mean pairwise
cosine among key writes 0.22→0.45 (rising with level — recurrent depth
*correlates* codes at init), template writes at norm parity with key
writes (ratio ≈ 1.0). The paper's n≫d bet therefore rests entirely on
training-induced sparsification/decorrelation — measured in R2 below.

## R1a. F1 head-to-head: the control fails query-blind (H1 not met)

`ropegpt_s0` (24k cap, `results/p7/ropegpt_s0.jsonl`,
`battery_ropegpt_s0.json`): gate K=1 snaps 0→1.0 at ~15k (sudden
acquisition, ~2.5× slower than the fixed-distance task); K=4 plateaus at
0.19 ± 0.05 for the final 8k steps. Battery: EM ≈ 1/K at every K
(0.995 / 0.475 / 0.235 / 0.135 / 0.120 for K=1/2/4/6/8),
**query_blind_rate 1.000, wrong-key stored-value leakage 1.000**,
all4-track 0.000. The control learned *nonce identification* —
locate the in-context nonces, emit one — and never key-conditioning.
The Phase-6 signature (high EM, zero key-sensitivity), reproduced in a
softmax transformer under the shortcut-proof geometry: the shortcut was
never positional encoding per se; **single-probe diluted supervision is
sufficient to keep SGD in a query-blind basin even for the architecture
that "should" find induction easily.** My pre-registered H1 prediction
(rope-gpt passes) was wrong at this recipe. Per the stop rule:
Amendment F2 (multi-probe training episodes, K-weighting, recall 0.75 —
`P7_DESIGN.md` §6b) pre-registered and launched before any
cross-architecture comparison.

**R1a-floor**: the trained-truncation floor failed its own positive
control (EM 0.000 even at dist < 50, `battery_gpttrunc_s0.json`) —
random 64-token crops rarely contain complete fact→probe→answer spans
and the arm sees 8× fewer tokens per step. Its zeros are uninformative
(C5). Substituted instrument, documented here: **eval-time truncation**
of the full-trained F2 control (same weights, fact excised from the
input by construction) as the no-transport floor.

## R1b. F2: storage without selection — the cleanest form of the failure

`ropegpt_f2_s0` (24k, `battery_ropegpt_f2_s0.json`): K=1 acquisition
accelerated to ~8k (the amendment's signal boost was real), K=4 again at
the query-blind ceiling (EM 0.255 ≈ 1/4, flat 8k–24k). The battery makes
it precise: **stored_mass 0.797 at K=4 with query_blind_rate 0.99** —
the model concentrates 80% of its output probability on exactly the four
in-context values and selects among them uniformly, blind to the key.
Storage of the binding *set* is essentially solved; **query-conditioned
selection is the missing primitive** — the old program's conjecture (its
best surviving sentence), now demonstrated as a measured dissociation in
a clean instrument on a softmax transformer.

F2's failure is attributable to a design error owned in `P7_DESIGN.md`
§6c: multi-probe episodes admit an elimination (set-difference) shortcut.
F3 (distance curriculum, single probe, K≥2 only) is the final
capability-recipe attempt this phase.

## R1c. F3 (distance curriculum): the recipe that works — and the
## head-to-head it enables (in progress)

**Control (H1-F3): PASS, both seeds.** `ropegpt_f3_s0`: criterion at
~7.5k, done 9.5k censored=False; battery (`battery_ropegpt_f3_s0.json`):
K=4 EM **0.920** [.874–.950] held-out pairings, **query_blind_rate
0.000**, per-probe key-tracking 0.885, margin +10.6, generalizes beyond
trained K (K=6 0.840, K=8 0.745), distance profile ≈1.0 to ~200 tokens.
Seed 1 (3090): K=4 gate 0.95+ by 10k — replicated. The three-recipe arc
is itself a finding: F1 single-probe → query-blind set-tracking; F2
multi-probe → elimination shortcut, same basin; F3 curriculum → full
binding, acquired *faster than F1 ever learned even K=1* (7.5k vs 15k).
Query-conditioned selection at 10M is **curriculum-bound, not
capacity-bound**, for softmax attention.

**BDH arms (trajectories at this writing):**
- `bdh32d_f3_s0` (denom): K=1 → 1.00 by 16k; K=4 climbing 0.25 → 0.41
  at 19.5k — **above the query-blind ceiling (0.25): genuine partial
  binding**, acquired far slower than the control (which was at 0.92 by
  7k). Extension per §6d armed.
- `bdh32dnorope_f3_s0` (no position signal at all): same shape delayed —
  K=1 0.73, K=4 0.16–0.20 at 19.5k. Retrieval-at-random-distance works
  with *zero* positional information in attention (K=1 well above
  floor); K=4 still at/below the query-blind line.
- `bdh32r_f3_s0` (raw, paper-faithful norm) queued; `bdh128d_f3_s0`
  (n≫d) queued; seed-1 denom on the 3090.
- F1 `bdh32d_s0` (single-probe recipe): K=1 acquired late (~16k, same
  timing as the F1 GPT control), K=4 at the query-blind ceiling as
  expected under F1. Battery on completion answers the K=1-transport
  clause.

**Headline (bdh32d_f3_s0 @ 24k, censored while rising 0.41→0.78 over the
final 4k):** BDH **learns content addressing** under the F3 recipe.
Battery (`battery_bdh32d_f3_s0.json`, n=200, held-out pairings): K=2 EM
0.920, **K=4 EM 0.780** [.718–.832], K=8 0.415; **query_blind_rate
0.01**; per-probe key-tracking 0.78. Character vs the GPT control:
~3× slower acquisition, smaller margins (2.9 vs 10.6 at K=4), leakier
absent-key rejection (0.77 vs 0.27) — and *apparently* better
far-distance retention (0.50–0.62 beyond 300 tokens where control
seed 0 fell to 0). **Correction (R1f): the far-distance advantage does
not survive the control's seed 1** (bin-7 0.75, K=8 0.825) — it was
control-seed noise, a live demonstration of why single-seed contrasts
are banned from claims in this phase.
State isolation (identity-gated 1e-5): **full 0.785 / reset 0.000 /
nofact 0.000** — the binding is carried entirely by S. The
counterfactual-position profile is a broad dome (0.12@0 → 0.76@200 →
0.30@440), not flat and not the old narrow band: the read is
key-conditioned but position-modulated, using rotation as an envelope
over the positions probes occupy in training. Scope note per H7: this
is content addressing *through* a positional envelope, not pure
position-invariant retrieval.

## R1d. No-RoPE: rotation is an acquisition scaffold (H5 falsified)

`bdh32dnorope_f3_s0` @ cap, censored: K=1 0.885 but K=4 **0.235** with
query_blind_rate 0.99 — never left the query-blind basin in the budget
where stock BDH reached 0.78. With zero positional information the
quasi-static channels are sufficient *in principle* (they are exactly
what remains), yet acquisition fails. RoPE-on-codes is therefore not
merely the paper's stale-context patch nor merely Phase-6's shortcut
vector: under a shortcut-proof curriculum it functions as an
**acquisition scaffold** for content addressing. (Single seed, censored;
seed-1 replicate queued.)

## R1e. F1 K=1 transport clause (battery_bdh32d_s0.json)

The F1-recipe BDH (single-probe, no curriculum) acquired K=1
retrieval-at-random-distance late (~16k, same timing as the F1 GPT):
K=1 EM 0.885, query-blind as expected (0.97), K=4 at the ceiling
(0.210). Two structural facts: (i) state-carried (full 0.205 / reset
0.005 / nofact 0.01 at K=4); (ii) its counterfactual-position profile is
**flat** (0.14–0.22 at every read position) — under F1, BDH built a
position-invariant broadband read; under F3 it built the
position-modulated key-conditioned dome (R1c). Same architecture, two
qualitatively different read structures, selected by recipe alone. The
Phase-6 narrow band was therefore one member of a family: fixed
distance → narrowband delay filter; randomized distance → broadband
query-blind read; curriculum → key-conditioned binding under a
positional envelope.

## R2. Trained capacity physics (capacity_bdh32d_f3_s0.json)

Behavioral capacity M* (EM ≥ 0.5) ≈ **8 facts**. Training moved every
physics lever the theory said it must ("prepared keys", Claim 7):
density 0.55 → 0.198 (a = 203), template writes down-weighted to 0.71–
0.79 of key-write norm, level-wise correlation growth flattened
(key-cos 0.21–0.28 vs 0.22–0.45 at init), physical write-key retrieval
at M=16 up 5× vs init (0.46 vs 0.09). Two decisive decompositions:
(i) **derotation quadruples the content read** (noun 0.11 → 0.44 at
M=8): at random distances the phase mismatch is the dominant read cost;
(ii) the store still sits **far below the independent-code null**
(0.25 vs 1.00 at M=32 at matched N, a): the dense-positive-code
crosstalk ceiling binds even after training. Census: x 15–28%, gate
3–5% per level — the paper's "~5% sparsity" matches only the gate
product, and only after training.

## R3. Binding anatomy (surgery_bdh32d_f3_s0.json, n=100, K=2,
## every condition identity-gated ≤1e-2)

- **del_fact: 0.95 → 0.000** (gold logit 9.8 → −15.4); matched filler
  deletion: 0.94. The binding lives in the probed fact's ~7 writes.
- **transplant: 0.98** — those writes alone, added to a fresh
  filler-only state, carry the binding fully. A portable rank-≤7
  object per level: the paper's "synapse-level memory" made causal at
  write-set granularity.
- Channel split: content channels alone 0.36, rotating alone 0.06 —
  the key-specific signal lives in the quasi-static subspace; rotation
  gates/envelopes it (consistent with R1c's dome and R1d).
- Level profile: deletion hurts most at L0 (0.54) and L4–L5
  (0.62/0.57); L1–L3 mild (0.83) — write concentration at input
  encoding and near readout.

## R1f. Replication table (the head-to-head, all completed arms)

| arm | steps→criterion | K2 | K4 EM [n=200] | K8 | blind | wrong-key leak |
|---|---|---|---|---|---|---|
| ropegpt_f3_s0 | **7.5k** (cold) | .970 | .920 | .745 | .00 | .27 |
| ropegpt_f3_s1 | **9.5k** (cold) | .980 | .985 | .825 | .00 | .42 |
| bdh32d_f3_s0(+x) | **36.5k** (24k + 12.5k warm ext.) | .995 | .960 | .825 | .00 | .29 |
| bdh32d_f3_s1 | **17k** (cold) | 1.000 | .905 | .255 | .00 | .56 |
| bdh32r_f3_s0 (raw) | **18.5k** (cold) | 1.000 | .970 | .395 | .00 | .07 |
| bdh32dnorope_f3_s0 | censored @24k | .475 | .235 | — | .99 | .92 |
| bdh32dnorope_f3_s1 | (in flight; 0.31 @19k, ext. armed) | | | | | |
| bdh128d_f3_s0 | (in flight) | | | | | |

Readings: (1) **Content addressing replicates across both BDH seeds and
both norms** — every completed rope-BDH arm reaches K4 ≥ 0.90 with
query-blindness 0.00. (2) **Acquisition cost is the robust
architectural difference**: BDH needs 2–5× the control's steps, with
large seed variance (17k vs 36.5k — the L1-twin stochasticity, now
measured on BDH). (3) **Raw (paper-faithful) acquires fastest of the
BDH arms cold but saturates lowest at high K** (K8 .395 vs denom-ext
.825): normalization trades acquisition speed for interference
tolerance — the direction the crosstalk physics predicts. K8 also
tracks post-criterion consolidation (s1 stopped early: K8 .255).
(4) At K≤4 converged behavior is near-parity between architectures;
no BDH behavioral advantage survives seed-1 controls (see R1c
correction).

## R4. Depth is a fixed-horizon program

Eval L-sweep on bdh32d_f3_s0 (trained L=6): L=4 → 0.00, L=6 → 1.00/0.82
(K1/K4), L=8 → 0.65/0.35, L=12+ → 0.00. Replicated on the raw arm
(L=4 0.26, L=6 1.00, L=8 0.73, L=12 0.00) and the extension (L=3 0.21,
L=6 0.98, L=8 0.61). No iteration flexibility at 10M: weight-shared
depth here is a pipeline, not a loop — the theory-falsifier's predicted
direction for the BDH-CQ "effort dial" question at this scale
(untrained-R caveat: BDH-CQ trains variable R; these models did not).

## R5. Velocity engineering (methods note)

Profiling showed the inherited implementation spent 31% of GPU time on
dtype-cast/copy traffic and ~800 kernel launches/step. The fast path
(`p7/modeling.py::_forward_fast`: autocast-native dtypes, broadcast
values, hoisted rotations, single-chunk attention, stateless training
forward, `torch.compile`; batched right-padded gates) delivers 3.7×
bench / ~5× in production and halves memory — every change equivalence-
gated (fast≡stateful ≤1e-6 fp32 both norms; right-pad exactness;
bf16 grad cosine 0.9998; `p7/test_harness.py`). Eval instruments run
the original code path unchanged. A second lane (RTX 3090,
mallory-dev-1) ran seed-1 and no-RoPE arms; measured 4090:3090 ratio
for this workload ≈ 1.3–1.6× (launch/bandwidth-bound, not FLOPs-bound).
