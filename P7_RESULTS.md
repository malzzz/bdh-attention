# P7 results

Design: `P7_DESIGN.md` (committed before any run). Status: **phase closed** (2026-08-16).
Rendered report: <https://claude.ai/code/artifact/6a8c21ee-d957-47e9-8cc7-372cf3f54bf1>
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

## R1d. No-RoPE: rotation is a strong acquisition accelerant,
## plausibly a scaffold (H5 falsified; R6-corrected phrasing)

Both no-RoPE seeds, plus seed-1's +24k warm extension, ended
query-blind at cap (K=4 0.235 / 0.280, blind 0.99–1.00) in budgets
where every stock rope-BDH run that acquired did so by 16.5k–34.5k.
Scope per the review: "no positional information" overstates —
`rope=False` removes the positional *encoding*, but causal write order
and denominator-occupancy gradients remain as weak order cues; and
censored ≠ cannot (a longer budget was not run). The defensible
statement: under the F3 curriculum at 10M, rotation is a **strong
accelerant** of content-addressing acquisition, and no run without it
left the query-blind basin within 24–48k steps. Whether it is strictly
necessary (a scaffold) is open pending longer budgets.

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

Behavioral capacity by the pre-stated EM ≥ 0.5 rule: **M* = 4**
(M=8: 0.484, 31/64 — n=64 probes, single seed, pilot; the earlier
"M* ≈ 8" rounded past its own rule). Training moved every physics
lever the theory said it must ("prepared keys", Claim 7): density
0.55 → 0.198 (a = 203), template writes down-weighted to 0.71–0.79 of
key-write norm, level-wise correlation growth flattened (key-cos
0.21–0.28 vs 0.22–0.45 at init), physical write-key retrieval at M=16
up 5× vs init (0.46 vs 0.09). Two decisive decompositions:
(i) **derotation quadruples the content read** (noun 0.11 → 0.44 at
M=8): at random distances the phase mismatch is the dominant read cost;
(ii) **[R6-corrected, sign reversed]** the original "far below the
independent-code null" comparison was unfair: that null grants one
write per fact with the value bound to the read key — a storage
problem structurally easier than the architecture ever faces. Against
a **burden-matched null** (7 writes per fact incl. shared template
writes, measured key→value route, independent codes), which retrieves
~0.11 at M=32, trained BDH's 0.25 sits **above** the fair baseline:
training beats independent random codes under the real write burden.
Likewise R0b's "coherent-crosstalk law, observed" over-attributed: the
template-burden null with *independent* codes reproduces the init
curves at both N, so the inertness attributes to write structure, not
code coherence alone. Census: x 15–28%, gate 3–5% per level — the
paper's "~5% sparsity" matches only the gate product, and only after
training.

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
  **[R6 scope]** s0-specific: on the extended s0x checkpoint,
  static-only carries 1.00 — with more training the read becomes fully
  content-channel-supported. (n=100, per-checkpoint.)
- Level profile: deletion hurts most at L0 (0.54) and L4–L5
  (0.62/0.57); L1–L3 mild (0.83) — write concentration at input
  encoding and near readout.
- **[R6 addition]** Donor-only control (filler state, no transplant):
  EM 0.000 — the transplant number measures the binding, not a donor
  prior. Surgery replicated on s0x with fresh seeds; SURVIVES was the
  review's verdict for this section.

## R1f. Replication table (post-review revision; original readings 1–3
## corrected by the R6 adversarial pass)

Steps under a single convention (criterion-met step, per the trainer's
own logs; consolidation +2k excluded everywhere):

| arm | steps→criterion | K2 | K4 EM [n=200] | K8 | blind | wrong-key leak |
|---|---|---|---|---|---|---|
| ropegpt_f3_s0 | **7.5k** (cold) | .970 | .920 | .745 | .00 | .27 |
| ropegpt_f3_s1 | **9.5k** (cold) | .980 | .985 | .825 | .00 | .42 |
| bdh32d_f3_s0(+x) | **34.5k** (24k censored + 10.5k warm) | .995 | .960 | .825 | .00 | .29 |
| bdh32d_f3_s1 (3090 run) | **15k** (cold) | 1.000 | .905 | .255 | .00 | .56 |
| bdh32d_f3_s1 (4090 twin) | **censored @24k**, gate_k4 ≤ .36 | — | — | — | — | — |
| bdh32r_f3_s0 (raw) | **16.5k** (cold) | 1.000 | .970 | .395 | .00 | .07 |
| bdh32r_f3_s1 (raw) | **14.5k** (cold) | .985 | .935 | .805 | .00 | .46 |
| bdh32d_f3_s2(+x) | **40.5k** (24k censored + 16.5k warm) | .995 | .980 | .740 | .00 | .29 |
| bdh32dnorope_f3_s0 | censored @24k | .475 | .235 | — | .99 | .92 |
| bdh32dnorope_f3_s1(+x) | censored @24k, +24k warm ext. | .505 | .280 | .145 | 1.00 | .99 |
| bdh128d_f3_s0 | see R7 | | | | | |

**Disclosure (found by the R6 review, 3 referees concurring).** Two
identically-configured seed-1 denom runs exist under one tag: the 3090
run (jsonl + battery committed; criterion 15k) and a 4090 twin —
accidentally spawned by an in-place edit of a running queue script —
which ran 24k without acquiring (gate_k4 ≤ 0.36) and **overwrote
`ckpt_bdh32d_f3_s1.pt`**, so the published s1 battery is genuine but no
longer reproducible from artifacts. The twin is a valid additional
attempt and is counted below. A fresh cold denom seed (s2) is running
as the review's #1 remedy; see R7.

Corrected readings, final after the s2 remedy run: (1) **Content
addressing replicated in 5 of 6 completed rope-BDH training runs**
(both norms, 3 seeds; K4 ≥ 0.905, blindness 0.00; state isolation
reproduced on s2x at 0.96/0.00/0.00), the exception being the
never-extended s1-4090 twin. Cold-within-24k acquisition: raw 2/2,
denom 1/4; **warm extensions rescued 2 of 2** censored denom arms to
criterion (+10.5k, +16.5k). The capability replicates; cold
acquisition at fixed budget is a lottery for denom. (2) **Acquisition cost: ~1.5–4.6× the control's
steps** (seed-paired range under the single convention). (3) **No
norm-level speed or capacity ordering is supported at n=2 seeds**:
criterion steps overlap (denom 15k/34.5k vs raw 14.5k/16.5k) and K8
spans .255–.825 uncorrelated with post-criterion training (raw s1,
least-trained, scores .805). The earlier "raw fastest / K8 tracks
consolidation" readings are withdrawn. (4) At K≤4 converged behavior
is near-parity between architectures; no BDH behavioral advantage
survives seed-1 controls (see R1c correction). (5) The norope-s1x
extension technically violated §6d eligibility (final-gate 0.281 <
0.3; the launch used max-of-last-4 = 0.3125) — its result (query-blind
at +24k) only reinforces the no-RoPE negative and is retained with
this flag.

## R4. Depth is a fixed-horizon program

**[R6-corrected]** Eval-time depth is a **dome peaked at the trained
L=6** with no gross iteration flexibility: L ≤ 3 and L ≥ 12 collapse to
~0 in every probed arm, while the near-depth boundaries vary widely by
arm (L=4 spans 0.00–0.51, L=8 spans 0.35–0.97 — the s1 checkpoint was
markedly more depth-robust). "Pipeline, not a loop" stands for large
deviations; the sharp cliff-at-±2 wording from the first draft does
not. (Untrained-R caveat: BDH-CQ trains variable R; these models did
not.)

## R7. The n≫d arm (H3): storage scales, selection doesn't follow

`bdh128d_f3_s0` (25.5M, N=4096/head — the paper's 25M-class geometry,
first trained in this lineage; third launch after two power-loss
restarts, crash logs preserved): **behaviorally censored at the
query-blind ceiling** (K1 1.000, K4 0.245, blind 0.98 at cap; final
gate ≤ 0.3 ⇒ no §6d extension). At one seed this is indistinguishable
from the denom-32 acquisition lottery (1-of-3 cold), so H3's
behavioral clause is **indeterminate**. The physics clause is not
(`capacity_bdh128d_f3_s0.json` vs `capacity_bdh32d_f3_s0.json`,
matched instrument):

| M | write-key read, N=4096 | N=1024 |
|---|---|---|
| 4 | 0.94 | 0.72 |
| 8 | **0.94** | 0.50 |
| 16 | **0.91** | 0.46 |
| 32 | **0.81** | 0.25 |

Trained code density falls with n: 0.55 (init) → 0.198 (N=1024) →
**0.142** (N=4096; census per level 0.10–0.20) — the paper's
sparsity-with-scale direction, now with a capacity payoff measured
through the real update rule. **H3 physics: confirmed in the paper's
direction** — the n≫d store holds several-fold more retrievable
content at matched write burden. The dissociation is the finding:
scaling n improves what the state *can hold* without, at this budget,
improving what SGD *learns to read from it* — consistent with the
phase's central claim that selection is the curriculum-bound
bottleneck. (Single seed; behavioral clause needs seeds; physics
probe n=8 episodes × M probes, eval-only, pilot-flagged.)

## R6. Adversarial self-review (C9 discipline)

Method: 5 hostile CPU auditors (leakage, arithmetic, no-RoPE, capacity-
null, scoping) + 3 sequential GPU re-measurers with fresh eval seeds
(binding battery, surgery incl. new donor-only control, depth sweep) +
a synthesis critic. Full outputs: `results/p7/review/`. Outcome ledger:
binding and surgery **survive** (fresh-seed reproduction within CI);
arithmetic survives (every EM/CI reproduces from committed files);
leakage survives substantively (0 held-out violations in 25k
regenerated training episodes; the "answer never in context" *wording*
corrected — the answer appears exactly once, inside the probed fact,
as a recall task requires; never in the probe, never after it). Six
claims were weakened or refuted and the corrections are applied in
place above, marked [R6]: the replication overstatement + undisclosed
censored twin + overwritten s1 checkpoint (R1f), the step-accounting
convention and 2–5×→1.5–4.6× (R1f), the raw/K8 norm stories
(withdrawn), the capacity-null sign reversal (R2 — now pro-thesis),
the M*=4-not-8 rounding (R2), the scaffold→accelerant scoping (R1d),
the depth-cliff→dome correction (R4), and the channel-split scope
(R3). **H7 adjudication**: the pre-registered wrong-key-leak bar
(≤0.10) is failed by 3 of 4 BDH arms *and both GPT controls* (0.27–
0.77); the bar was mis-calibrated for this task family, so arms are
marked non-compliant on that clause rather than the clause silently
dropped — leak is a graded property on which BDH-raw-s0 (0.07) is
best-in-table. The review's verdict on the central answer: **stands,
restated** — "the Hebbian state is a learnable content-addressable
memory (causally verified), the blocker was the loss landscape;
demonstrated-and-partially-replicated (3 of 4 completed rope-BDH runs;
cold acquisition a lottery for denom), not replicated-across-all-seeds."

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
