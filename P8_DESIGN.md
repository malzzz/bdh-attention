# P8_DESIGN — Phase 8 pre-registration: from existence to engineering

**Status: v1 draft, committed BEFORE adversarial review** (the review ledger in §R
and the compute strategy in §9 are added in v2; the v1→v2 diff is part of the
record). Branch `fable-third-pass`. 2026-08-16.

Lineage: Phase 7 closed with the existence result (P7_RESULTS R0–R7 + R6 review:
the Hebbian state is a learnable content-addressable working memory; the blocker
was the loss landscape; F3 distance curriculum + warm-extension is a reliable
acquisition recipe, 5/6 rope-BDH replications). In parallel, an independent
theory pass (`/data/repos/bdh-investigation`, "the minimal computational machine
hiding inside BDH") characterized the machine constructively: a two-speed
machine (bag-of-directions memory across tokens; bounded-round conjunctive
forward chaining per token), placed **below abelian** in the state-transition
taxonomy, with the missing capabilities named as automata-theoretic primes and
each prime mapped to a one-line architectural mutation. Its five falsifiable
predictions (P1–P5) and five designed experiments (E1–E5) intersect our own
Phase-8 candidate list from the opposite direction.

---

## 0. Central question and framing

Phase 7 answered *whether* there is a machine. Phase 8 asks:

> **Which architectural primes and training recipes convert the demonstrated
> machine into a competent one?**

The theory's coda states the decision cleanly. The released BDH state transition
is input-independent (ρ ← ρU + write): input acts by translation only, so the
machine lacks reset-on-command (the flip-flop), content-modular counting, and
non-commutative tracking. There are exactly three routes by which a competent
BDH-family model could get the missing prime:

- **Route 1 — add it to the state**: an input-dependent transition (delta-rule
  erase, input-gated decay). Tested by sub-phase 8B.
- **Route 2 — outsource it to depth**: test-time iteration (BDH-CQ's R knob).
  Tested by sub-phase 8C.
- **Route 3 — outsource it to emission**: the model edits its own context
  autoregressively (restate-then-answer; the mechanism production LLMs use).
  Tested by sub-phase 8D (stretch arm).

Sub-phase 8A first cashes the theory's free predictions against the trained
Phase-7 artifacts, before we spend training compute on its guidance.

**The methodological synthesis** (new in this phase): the bdh-investigation
construction harness (hand-set weights on a mirror validated to 6e-8 against the
official forward pass) becomes our **positive-control generator**. Phase 1–7's
central lesson is that weight-expressible ≠ training-reachable. Therefore every
"mutation M unlocks capability C" claim in 8B is bracketed by:

1. an **expressibility certificate**: a hand-constructed weight setting in the
   mutated architecture that exhibits C (built on the mirror, before training);
2. on unlock failure, a **reachability dissection**: warm-start training from
   the certificate. If the solution holds under continued training, the basin
   exists and SGD failed to find it (reachability failure). If it degrades, the
   landscape actively repels it (a stronger, different claim).

Without this bracket, an ablation ladder cannot distinguish "class placement
wrong" from "acquisition failed" — the exact confound Phases 1–6 fell into.

---

## 1. What we take from the theory pass (and what we don't)

Adopted as design inputs (each verified constructively in their `constructions/`):

- **T-A1** The state class placement (below abelian; missing primes: flip-flop /
  input-dependent erase; content-modular counting; non-commutative composition).
- **T-A2** The ledger theorem: payloads exactly cancelable by anti-writes, the
  address spine monotone; overwrite without erase is a **mass war** with
  crossover at mass parity (their C4/T4) — graceful, never sharp.
- **T-A3** The free previous-token mechanism: Q=K forces recency-monotone
  self-kernels; the strict causal mask puts the max at Δ=1. (Design-relevant:
  untying Q/K should *remove* an acquisition accelerant.)
- **T-A4** Two-phase recall (retrieve-then-speak): novel-symbol recall needs ≥2
  levels; depth = correlation order; ≤ L−1 chained novel recalls per token.
- **T-A5** The spectral axis: frequency placement of code mass = per-concept
  forgetting rate; consolidation moves content to the coherent band.

Held at arm's length:

- **T-C1** The impossibility results are asymptotic and readout-relative (parity
  margins decay ~1/k). At our context lengths (≤460 tokens) small-k instances of
  "forbidden" operations may be behaviorally fine. All batteries sweep load;
  none test a single point.
- **T-C2** Their E1 predictions are architectural; ours must be architectural ×
  reachability (hence the certificate bracket above).
- **T-C3** Their E2 (anti-write probe) is uninformative on Phase-7 checkpoints —
  models never trained on updates can't have learned anti-writes. The probe
  moves to 8B's update-trained arms, where it becomes the mechanism question:
  *when a trained model updates a binding, does it out-mass the old one or
  anti-write it?*

---

## 2. Standing methodological commitments (all sub-phases)

Carried from Phase 7, now standard equipment:

1. **Acquisition protocol**: F3 distance curriculum (gap 0 for t<2k, linear
   ramp 0→8 over 2k–10k, long tail after), denom norm default, ≥3 seeds per
   claim-bearing arm, §6d warm-extension protocol (eligibility: final gate_k4 >
   0.3 and rising; fresh cosine from checkpoint), single step-accounting
   convention (criterion-met step), censoring reported per-arm.
2. **Nulls**: capacity claims only against burden-matched nulls (template-write
   burden included; measured key→value route). No naked "vs random" baselines.
3. **Evaluation**: co-primary endpoints as in P7 (clean EM on held-out pairings
   under crc32%10 discipline, query-blindness, wrong-key leakage, state
   isolation full/reset/nofact). Bars stated per-test below; a claim with no
   pre-stated bar is not a claim.
4. **Ops** (memorialized lessons): unique checkpoint path per tag; never edit a
   live queue script (kill by PID, rewrite, relaunch); VRAM-gated queues.
   **New this phase**: the trainer gains periodic full-resume checkpoints
   (model + optimizer + scheduler + streamer stage), motivated by the two
   power-loss crash generations — cheap insurance everywhere and a hard
   requirement on preemptible cloud instances.
5. **Hardware**: local training on the 4090 only until the house power is
   mapped (standing constraint). Cloud instances are exempt. If mallory-dev-1's
   3090 is ever borrowed again: stop llama-swap, restore it after.
6. **Genealogy**: this phase lives on its own branch with a DO-NOT-MERGE PR;
   all measurement files committed; adversarial self-review before phase close
   (this document itself gets one before any run launches — §R).

---

## 3. Sub-phase 8A — the theory scorecard (eval-only, existing checkpoints)

Purpose: the theory hands us five free predictions. Test them on Phase-7
artifacts with instruments we already have (`battery.py`, `ledger.py`,
`capacity.py`, `surgery.py`, `n_layer_override`) before its guidance shapes
training spend. Also the adversarially right order: the theory's constructions
are hand-built; trained models may do something else.

**8A.1 The mass-war update eval** (from T-A2; their C4/T4, quantitative).
Eval episodes on trained F3 checkpoints: bind A→B with w template writes, then
A→C with w′ writes, ratio r = w′/w ∈ {¼, ½, 1, 2, 4}; positional control (C
block later than B block, matched gaps); probe A.
*Prediction*: P(answer=C) is monotone in r, crosses 0.5 at r ≈ 1 (modulo a
recency tilt from fast-band code mass, measured not assumed), and is graceful:
EM_C(r=2) − EM_C(r=1) < 0.5.
*Confirmed bar*: crossover in r ∈ [0.5, 2] AND monotone AND EM_C(r=1) ∈
(0.2, 0.8). A sharp latest-wins switch at r=1 falsifies T-A2 for trained models.

**8A.2 Self-match dilution** (from their P2, adapted to VocabV3).
True A→A binding is not constructible (keys are nouns, values are nonces), so
we test the mechanism's in-vocab shadow: insert m extra bare mentions of key A
(outside binding templates) between the binding and the probe, vs m matched
non-key filler mentions.
*Prediction*: EM degrades with key-mentions faster than with matched filler
(each bare A-write shares the probe's address and dilutes the read).
*Confirmed bar*: EM(m=8 key mentions) < EM(m=8 filler) − 0.10, monotone trend.

**8A.3 Level-role decomposition** (from T-A4).
On F3 checkpoints: (i) level-resolved state ablation — zero σ contributions
written at level ℓ only, all ℓ; (ii) probe for the predicted prev-token
transcription stage: decode marker/adjacency information from post-level-1
residuals at value positions; (iii) cross-reference with the R4 depth dome.
*Prediction*: an identifiable early transcription stage and a late say stage
(retrieve-then-speak), not a uniform smear.
*Confirmed bar*: some level ℓ* ≤ 3 whose state ablation drops K4 EM by ≥ 0.5
while a matched late-level ablation produces a qualitatively different failure
(blindness vs silence), asymmetry ≥ 0.3.

**8A.4 Ghost-lag scan** (from their P1, aliasing).
Compute the trained code kernel K(Δ) for matched key codes over Δ ≤ 460 and
compare against a phase-shuffled null.
*Prediction*: local maxima at RoPE periods present in-band.
*Confirmed bar*: ≥1 ghost peak at a predicted period with prominence exceeding
the null's 95th percentile.

**8A.5 Spectral placement vs retention** (from T-A5, extending the s0x
static-channel result).
Per key: band allocation of code mass vs empirical retention horizon (EM as a
function of bind→probe distance).
*Confirmed bar*: Spearman ρ > 0.5 across keys between slow-band mass share and
retention horizon, in ≥2 of 3 checkpoints tested.

**Scoring**: the theory earns "design-guide" status at ≥3/5 confirmed. 8B runs
regardless (its unlock matrix is jointly ours), but the interpretation weight we
put on off-matrix outcomes shifts with this score. Every 8A test commits its
measurement JSON to `results/p8/`.

---

## 4. Sub-phase 8B — the missing-primes ladder (Route 1: add the prime to the state)

The core training block. All arms: mult 32, denom norm, F3 curriculum + the
task mixtures below, 3 seeds, warm-extension standard, 24k cap (as P7).

### Arms

| Arm | Mutation | Fast-path implication |
|---|---|---|
| B0 | none (baseline; ≥1 fresh seed to control code drift, P7 runs reused where convention-identical) | none |
| B1a | delta-rule erase: S ← S + β_t (v_t − S k_t) k_tᵀ, β_t = σ(w·x_t) ∈ (0,1), per head | breaks the single-chunk linear-attention identity; needs a chunked WY/DeltaNet-style scan (reference implementations exist, e.g. fla) |
| B1b | as B1a with β_t ∈ (0,2) (negative-eigenvalue regime) | same |
| B2 | untied Q/K: separate E_k (param count rises ~n·d; report both raw and param-matched-B0 comparisons) | none (fast path intact) |
| B3 | input-gated decay: S ← γ_t S + write, γ_t = σ(u·x_t) scalar per head | foldable as a causal decay mask via log-space cumsum (GLA-style); moderate |
| B4 | none (recipe mutation: **F4 adaptive curriculum** — gap ramp advances on gate_k4 ≥ 0.5 at current stage rather than on a step schedule) | none |
| B5 (optional) | full DeltaNet control at matched params (drops Q=K, positivity, gating entirely) — tests whether the BDH-isms earn their keep on this task family at all | standard DeltaNet kernels |

### Task batteries (trained; each with its own curriculum clause)

- **REC** — the F3 recall suite unchanged (K2/K4/K8 EM, blindness, leakage,
  isolation, capacity M-sweep, surgery where the arch permits).
- **U (update)** — episodes bind A→B, later rebind A→C (1–4 rebinds), probe A;
  correct = latest. Distractor-retention clause: an untouched D→E binding in the
  same episode must survive the updates. Trained jointly with REC (update is a
  recall variant; joint mixture, fixed proportions, pre-registered).
- **FF (flip-flop)** — explicit SET/RESET command tokens; probe returns current
  value; trained as a U variant.
- **PAR (parity)** — parity of occurrences of a marker token, trained at counts
  ≤ 16, evaluated swept to k = 64. Separate runs (different task family),
  2 seeds per arm.

### The pre-registered unlock matrix

Predictions per arm (deviation from any row falsifies the corresponding piece
of the class placement; "pass" bars: U-sharp = EM_latest ≥ 0.9 with distractor
retention ≥ 0.9; FF pass = EM ≥ 0.9; PAR pass = EM ≥ 0.9 at k=64):

| Arm | U (sharp update) | FF | PAR @ k=64 | Acquisition (REC) |
|---|---|---|---|---|
| B0 | **fail** (graceful mass-war only; EM_latest ≤ ~0.6 at equal mass, degrades with rebind count) | fail | fail (→0.5 by k≈32) | P7 replication |
| B1a | **pass**, distractors retained | pass | fail (β<1 cannot flip sign) | ≤ B0 steps (erase manages interference) |
| B1b | pass | pass | **pass** (negative eigenvalues) | ~B1a |
| B2 | fail | fail | fail | **≥1.5× B0 median steps-to-criterion** (loses the free prev-token mechanism — our addition, T-A3) |
| B3 | pass but **collateral forgetting**: distractor retention < B1a by ≥ 0.2 (scalar decay flushes bystanders) | pass (leaky) | fail | ~B0 |
| B4 | as B0 | as B0 | as B0 | **cold-acquisition success rate ↑** (de-lottery; ≥3/4 cold vs P7's 1/4) |

Secondary B2 diagnostic (asymmetric pointers): a reverse-read probe (bind A→B,
probe with B). B0's symmetric kernel predicts above-chance reverse leakage; B2
can learn to suppress it. *Prediction*: reverse-leakage(B2) < reverse-leakage(B0).

### Certificates and dissection

Before training: hand-construct U and FF solutions in B1a and B3 architectures
on the extended mirror (collaboration point with bdh-investigation — their
harness, our mutations). Any failed unlock triggers the reachability dissection
of §0. The **anti-write probe** (T-C3) runs on every U-trained checkpoint: does
the trained update mechanism out-mass, anti-write, or (B1/B3) erase? This is the
single most mechanistically interesting readout of the sub-phase — three
different physics for the same behavior.

---

## 5. Sub-phase 8C — Route 2: depth as a trainable knob (the BDH-CQ axis)

**8C.1 Variable-R training.** Train B0-architecture on F3 with L sampled
uniformly from {4..10} per batch (weight-shared, so free). 3 seeds.
*Question*: does the R4 depth dome (collapse at L≤3/L≥12, dome peaked at
trained L=6) flatten into a plateau — i.e., does depth become an inference knob
rather than a fixed pipeline?
*Bar*: plateau = K4 EM ≥ 0.9 at every L in the trained range on ≥2 seeds.

**8C.2 Multi-hop recall with test-time depth.** Requires VocabV4 (nonces usable
as keys, so A→B, B→C chains are grammatical). Train 2-hop recall at fixed L=8
vs variable-L; evaluate 3-hop (untrained depth demand) at L up to 14.
*Question*: does trained variable-R buy test-time-compute scaling — hops
increasing with eval L (the bounded-round prediction: chained novel recalls ≤
L−1 per token, T-A4)?
*Bar*: variable-L arm shows monotone 3-hop EM in L with max ≥ 0.5 while
fixed-L arm stays ≤ 0.2 off its trained depth. Any 3-hop success at L too small
for the round-count arithmetic falsifies T-A4's accounting.

8C interleaves with 8B in the run queue (independent axes).

---

## 6. Sub-phase 8D — Route 3 and the scale gate

**8D.1 Restate-then-answer (stretch).** A U-task curriculum variant where the
model is trained to emit a restatement of the current binding before answering
(supervised intermediate tokens). Emission is the one input-dependent state
edit the released architecture *does* have — writing to your own context is a
self-directed write. *Question*: does route 3 substitute behaviorally for route
1 (B0+restate ≈ B1a on U-sharp), and at what token cost?

**8D.2 The scale gate (decision point, not a pre-committed run).** Only after
the 8B verdict: an LM-scale transfer run (30–50M params, TinyStories-class
corpus with a small fraction of curriculum episodes mixed in), winning variant
vs B0, measuring in-context capability emergence (induction, binding, update)
against pure-LM controls. The mult-128 behavioral seeds question (R7's open
clause) folds in here: width choices at scale should be made jointly with what
8B says about selection acquisition. This is the block where cloud compute
genuinely changes the calculus (§9).

---

## 7. Capstone — the state API demo

Because S is linear in writes, Phase 7's surgery achieved *exact* deletion,
transplant, and channel-split of individual bindings. No softmax-attention
model has cleanly editable working memory; this family does. As a phase
capstone (cheap, high demonstration value): a live demo on a trained checkpoint
exposing write/read/delete/transplant of in-context facts during generation —
the "working memory as an auditable ledger" pitch, which is this architecture's
most distinctive systems-level answer to "why build BDH at all."

---

## 8. What we deliberately do not do

- Re-litigate RoPE necessity (censored ≠ cannot; low information per GPU-hour).
- The parity impossibility theorem (their E5) — paper-math, no compute, lives
  naturally in bdh-investigation.
- Log-depth hand constructions (their E3) — same division of labor:
  constructions there; if they land one, its trained-reachability test slots
  into a future 8C extension here.

---

## 9. Run budget and compute strategy

Measured velocity (Phase-7 logs, post-velocity-engineering, RTX 4090):

| Run type | it/s | wall-clock (24k cap) |
|---|---|---|
| BDH mult-32 F3 | 16.5–19.5 | ~20–25 min |
| Transformer control | ~8.8 | ~45 min |
| BDH mult-128 F3 | ~3.9 | ~103 min |
| (pre-velocity baseline) | ~2.0 | (~200 min) |

Estimated totals (v1; refined in v2 with pricing):

- **8A**: eval-only; < 1 GPU-day total.
- **8B**: ~30–36 training runs (arms × seeds × task families), dominated by
  mult-32-class runs; B1's chunked-scan path will be slower (assume 2–4× until
  benchmarked). Serial local estimate: ~15–25 GPU-hours.
- **8C**: ~8 runs at L≤10 and ~1.5× per-step cost: ~6 GPU-hours.
- **8D.1**: ~4 runs: ~3 GPU-hours. **8D.2**: the expensive block — per-run
  days locally; the cloud decision point.

v2 adds: current cloud pricing, the parallelization plan, and the recommended
strategy for fastest wall-clock to a training-based result.

---

## 10. Stop rules and decision gates

- **Gate G1 (after 8A)**: theory scorecard < 3/5 → 8B's unlock matrix is
  demoted from "test of the class placement" to "exploratory ablation"; arms
  unchanged, claims language pre-committed to weaken.
- **Gate G2 (within 8B)**: if B1a fails REC acquisition on all 3 seeds + warm
  extensions (erase breaks binding), stop the B1b arm (no point extending a
  broken mechanism) and run the certificate dissection instead.
- **Gate G3 (after 8B)**: no arm separates from B0 on any battery → the
  three-routes frame is wrong or the tasks are miscalibrated; halt 8D.2 and
  re-design before scale.
- **Gate G4 (before 8D.2)**: requires an 8B winner AND power-mapping done or
  cloud budget approved. LM-scale never launches on the current local power
  situation alone.
- Universal: pre-registered bars only; amendments append-only; adversarial
  self-review before phase close; every number ships with its measurement file.

---

## §R Adversarial review ledger (v2)

*Reserved for the pre-launch adversarial review of this design: referee
reports in `results/p8/design_review/`, accepted corrections applied to the
sections above with change markers, rejected findings recorded with reasons.*
