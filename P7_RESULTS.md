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

*(R2 capacity+census and R3 anatomy run on each BDH checkpoint as it
lands; R4 depth sweep likewise.)*
