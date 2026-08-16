# P8_DESIGN — Phase 8 pre-registration: from existence to engineering

**Status: v2 — post-adversarial-review.** v1 (commit `37d6833`) was reviewed by
five hostile referees before any run launched: methodology/statistics, theory
fidelity, ops/implementation, residue fidelity, and premise. Full reports in
`results/p8/design_review/rev_{methods,theory,ops,residue,premise}.md` (102
findings; the ops referee benchmarked the delta kernel and measured trained key
norms rather than reasoning about them). The disposition ledger is §R; the v1→v2
diff is part of the genealogical record. Branch `fable-third-pass`. 2026-08-16.

Lineage: Phase 7 (P7_RESEARCH → P7_DESIGN → P7_RESULTS R0–R7+R6) established
the existence result. The parallel theory pass (`/data/repos/bdh-investigation`)
characterized the machine constructively and named its missing primes. Scope
tags carried precisely (rev_residue R19): content addressing replicated in
**5/6 completed rope-BDH runs at mult-32, both norms, 3 seeds; cold acquisition
1/4 for denom (raw 2/2), warm extension 2/2 among eligible arms; the mult-128
F3 run did not acquire and was ineligible for extension.**

---

## 0. Central question, competence, and the routes

> **Which architectural primes and training recipes convert the demonstrated
> machine into a competent one?**

**Competence, operationalized now** (v1 never defined its own dependent
variable — rev_premise P4). A competent BDH-family model at this program's
scale is one that, at matched parameters and tokens against a transformer
control:

- **C-i** is within 10% bits/byte on held-out natural text (bar provisional,
  recalibrated once against the 8Z pilot and then frozen);
- **C-ii** exceeds the control on ≥1 of {in-context recall under natural
  distractors, in-context fact update, state editability};
- **C-iii** acquires its capabilities reliably across seeds (≥80%) without a
  per-capability hand-designed curriculum.

Every track below must connect to C-i/ii/iii or is explicitly labeled
theory-confirmation and moved off the decision path.

**The routes to the missing prime** (v1's "exactly three" was false —
rev_premise P1, rev_theory T15):

- **Route 0 — compile it into the readout (the null hypothesis).** The read
  layer is a universal approximator over the scale-free sketch; a mass-ratio
  threshold produces behavioral latest-wins with no state edit, passing
  bounded-load tasks while the class placement stays fully correct. Route 0 is
  what every positive result must be discriminated against. Its signature:
  graceful degradation with load and a history-dependent crossover. Hence the
  design rule adopted phase-wide: **load is the primary axis of every cell;
  every result is reported as a slope, not a point** (U: rebind count; FF:
  concurrent registers; PAR: k; REC: M).
- **Route 1 — add the prime to the state** (input-dependent transition:
  delta-erase, gated decay). Track 8B.
- **Route 2 — outsource to depth** (variable-R iteration). Track 8C.
- **Route 3 — outsource to emission.** Corrected characterization (rev_theory
  T14): emission is NOT a state edit — it appends writes and never erases; its
  power is converting depth-bounded into serial computation. A restate strategy
  must *win the mass war*, predicting (a) restate-benefit decays with rebind
  count and (b) increases with restate→probe proximity. Both pre-registered in
  8C.3.
- **Route 4 — hybridize** (interleave softmax-attention levels — the route by
  which deployed linear-attention systems actually reach competence). One arm
  (B6) in 8B.
- **Deferred with reasons** (named, not silent): readout enrichment / per-layer
  σ_ℓ (flagged open in the theory's §7; deferred: it changes the cascade
  argument and deserves its own phase); graph-BDH's trainable G_s and
  per-synapse decay (the paper's own unreplicated expressivity claim; deferred:
  no GPU-form implementation exists and the engineer-cost dominates this
  phase); the full BDH-isms factorial (partially covered by B5/B2; full
  decomposition is Phase-9-shaped unless B5 separates — §4).

**The certificate/dissection bracket** (unchanged in spirit, extended in
scope): every "mutation M unlocks capability C" claim is bracketed by an
expressibility certificate (hand-set weights) and, on failure, a reachability
dissection (warm-start from the certificate). Two review-driven extensions:
(1) **the bracket now applies to B0 first** (rev_theory T8): the theory permits
learned anti-writes and ratio thresholds in the unmutated architecture, so a
B0 pass on U falsifies nothing — the B0 anti-write certificate is built before
8B launches, and B0's cells are read against it; (2) certificates are built on
the bdh-investigation mirror **only after a pre-registered equivalence gate**
against `p7/modeling.py` (both norms, RoPE on, stated tolerance, output
committed) — v1 skipped the gate the program applies to every other instrument
(rev_residue R14).

---

## 1. Theory inputs, as corrected by review

Adopted (T-A1..A5 as in v1) with these review-forced corrections:

- **T-A2 is a claim about the state, not behavior** (rev_theory T1). Sharp
  behavioral switches are in-class (anti-writes; ratio-threshold readouts).
  All mass-war/update primaries move to **state-space quantities** (read-mixture
  projection onto dir(old) vs dir(new), via `ledger.py`); EM is secondary and
  its sharpness is not diagnostic. The falsifiers are: non-monotone read
  mixture in r; crossover invariant to prior-history size; or anti-writes
  found (which kills "no retraction learned", a weaker claim).
- **Delta-erase eigenvalues require normalized erase directions** (rev_theory
  T2 = rev_ops O1, found independently). Measured on trained checkpoints:
  median ‖k‖² ≈ 690–790 per level, p90 to 3.6k — the v1 β ranges were 2–3
  orders of magnitude outside stability. Adopted fix (O1 option 1 ≡ T2 fix):
  erase along the **normalized** direction, `S ← (I − s_t k̂_t k̂_tᵀ)S + k_t h_tᵀ`,
  `k̂ = k/‖k‖`, `s_t = σ(w·x_t)` (B1a) or `2σ(w·x_t)` (B1b). Write term keeps
  raw k (the mass-war/ledger semantics survive). Runtime invariant asserted
  per chunk; ‖k‖ distribution logged per arm.
- **RoPE × delta interact** (rev_theory T3): erase efficacy is K(Δ)/K(0) and
  can be *negative* (anti-erase) at fast-band lags; B1b's parity mechanism
  survives only on the coherent band. Pre-registered as a *conditional*
  prediction plus the *parameter-free instrument*: measured erase efficacy vs
  bind→update distance must track the measured self-kernel K(Δ)/K(0). This is
  the strongest available mechanism test and costs no new task.
- **Retention contrasts are governed by measured code overlap** (rev_theory
  T5): scalar decay produces ~zero collateral forgetting under LN when the
  distractor's evidence predates the gate (LN(γa)=LN(a)); delta-erase produces
  collateral *erasure* ∝ ⟨q_A,q_D⟩ in the positive cone. U therefore splits
  into U_latest and U_retain endpoints, includes a straddling-distractor
  variant, and both arms' retention predictions are stated as functions of the
  measured overlap.
- **T-A3's B2 prediction is two-sided** (rev_theory T12): untying degrades but
  does not remove the recency accelerant, and the recall task's asymmetry cuts
  the other way. The T-A3 test proper is the measured kernel shape (does B2
  lose the Δ=1 peak at init and after training?), not the step count.
- Dropped: v1's 8A theory scorecard and gate G1 (decoration — rev_premise P9,
  rev_theory T16). Theory-confirmation experiments (ghost lags, spectral
  placement, self-match dilution) move to the optional appendix track (§7),
  redesigned per rev_theory T6/T17 where kept.

---

## 2. Standing commitments (all tracks)

1. **Positive controls (C5 discipline, restored — rev_methods M1, rev_residue
   R1, rev_premise P7).** Every new task family (U, FF, PAR, 2-hop) gets a
   `ropegpt` transformer gate arm, run FIRST, in the P7 H1 form: if the control
   does not clear the family's pass bar within cap, the family is declared
   uncalibrated and **no BDH arm on it is interpreted**. Exception, pre-stated:
   on PAR@high-k the fixed-depth transformer is a negative control; PAR's
   positive control is the CoT/restate arm (parity is trivial for any
   autoregressive model emitting a running bit), which doubles as Route 3's
   known-positive.
2. **Norm default: raw** for all 8B/8C training arms (raw acquired 2/2 cold vs
   denom 1/4; no recorded justification existed for defaulting to the
   lottery-prone norm — rev_residue R11). Denom is a secondary spot-check on
   B0 and the selected arm (2 seeds each). All capacity bars re-piloted on raw
   checkpoints before use (M* provenance is denom).
3. **Acquisition statistics** (rev_methods M2–M6, M16–M18): the operative
   per-seed prior is the measured rate per norm, not the 5/6 headline. Speed
   claims use **time-to-criterion survival analysis (log-rank / RMST) with
   right-censoring at a single 48k cosine cap — no warm extension on
   speed-claim runs** (extension is outcome-selected and biases medians;
   M4). Warm extension (§6d, carried verbatim incl. "no second extension" and
   censored-at-cap clauses — rev_residue R25) is reserved for obtaining
   capability checkpoints, which are excluded from speed statistics. Paired
   analyses exploit the shared data stream across arms at matched seed.
   Criterion gate n raised to 256 (M16). Seed counts are derived per-claim in
   §9, not a global constant.
4. **Aggregation and falsification rules** (M6): cell verdict = median of
   seeds, with seeds that failed REC acquisition excluded from capability cells
   and the exclusion count reported; a bar is met only if the Wilson/bootstrap
   95% CI excludes it; load-bearing cells are designated in §4 and only those
   can falsify; any falsifying deviation must replicate on 3 fresh seeds before
   entering a conclusion. Matrix cells are typed **A** (architectural — theory
   is on the hook) or **R** (reachability/recipe — theory agnostic; rev_theory
   T9); the falsification language attaches to A cells only.
5. **Bars**: every endpoint carries n and an inferential form; bars with no
   calibrating precedent are marked provisional, pilot-calibrated on one
   existing checkpoint, then frozen (the H7 lesson — M12). Co-primary endpoints
   as P7 (clean EM, query-blindness, leakage-vs-control, isolation) plus the
   counterfactual-position sweep restored to the standing battery (rev_residue
   R21); leakage is scored relative to the family's control arm, not an
   absolute bar (R20).
6. **Held-out discipline extended** (R6): every pairing appearing in an eval
   episode — current, superseded, distractor, every chain link — satisfies
   `held_out`; training excludes episodes containing any held-out pairing.
   VocabV4 (8C.2 only) redefines the predicate over the enlarged key pool, is
   built as a superset preserving V3 token ids, and carries a compatibility
   matrix: no cross-vocab number is quoted without a re-measured V4 baseline
   (R24, rev_ops O11).
7. **Ops** (rev_ops O8/O9/O12/O14, all pre-launch): trainer gains
   `--resume-full` (model+optimizer+scheduler+streamer RNG state+buffers+
   criterion state+cumulative elapsed) distinct and mutually exclusive from
   `--resume-warm` (§6d semantics, which — now documented — replays the
   curriculum ramp from stage 0; its interaction with F4 is pre-registered:
   adaptive runs restore their achieved stage); cfg-match assertion on any
   resume with `--allow-cfg-change` escape (the silent mismatched-load hazard
   is verified real); atomic checkpoint saves (`.tmp` + `os.replace`, rolling
   last-2, `--ckpt-every 1000` decoupled from the gate branch); per-instance
   jsonl naming `{tag}.{host}.{uuid}.jsonl` with a committed dedup/merge
   utility (one P7 file is already interleaved: 51 rows / 49 unique its);
   per-run declared VRAM gating replacing hard-coded queue constants;
   `--require-compile` fatal on delta/gated arms (eager fallback doubles their
   footprint). Cloud workers execute a **committed immutable run-manifest with
   static assignment** (worker i takes idx % N) — no live queue edits, the
   phantom-twin failure mode removed by construction.
8. **Stopping rules see every task in the mixture** (rev_ops O3): `gate_u`,
   `gate_ff`, `gate_par` added alongside `gate_k1/k4`; criterion and extension
   eligibility are pre-registered conjunctions over the families present in
   the run's mixture; all gates logged regardless. B4's adaptive gate is
   graded **at the current curriculum stage** (requires plumbing `gap_hi`
   through `clean_gate` — as specified in v1 it could never fire; O17), with
   2-crossing hysteresis, and drives stage advance from a **validation split
   of training pairings**, never the held-out pool (M7). B4 carries a
   success-rate claim only, no speed claim.
9. **Hardware**: local training on the 4090 only until the house power is
   mapped; cloud exempt. If dev-1's 3090 is borrowed: stop llama-swap, restore
   after.
10. **Genealogy**: own branch, DO-NOT-MERGE PR, committed measurement files,
    adversarial review before close. Mixture proportions are numbers, stated
    before launch (§4), not adjectives.

---

## 3. Track 8Z — the natural-text calibration run (launch first)

*The single highest-information experiment the v1 design lacked (rev_premise
P5 and its §"highest-information" argument, accepted in full).* Byte-level
BDH mult-32 (B0, unmutated, raw norm) + matched `ropegpt`, ~30M params,
TinyStories-class corpus, **no curriculum**, 3 seeds each. The lineage already
has byte-level streaming (n1) and `--model {bdh,gptrope}`; this is a
data-loader swap, not new modeling.

Endpoints: bits/byte at matched tokens (calibrates C-i); in-context-learning
score (loss at token ~500 minus ~50) as induction-emergence readout; an
in-context recall probe over natural distractors; cross-seed trajectory
variance (the acquisition-lottery check on natural text).

Why first: every branch is decisive. Induction/binding emerging without a
curriculum ⇒ P7's curriculum finding is a synthetic-episode property and the
recipe half of the phase changes shape. The lottery reproducing on text ⇒
optimization is confirmed as *the* problem and Track 8D outranks 8B. BDH
uncompetitive on bits/byte ⇒ no unlock matters; pivot to Route 4. None of
these outcomes requires arms to separate — it is a calibration of the
program's coordinate system, not a comparison.

Cost: ~6 runs × single-digit GPU-hours; cloud-parallel from day one (§9).

---

## 4. Track 8B — the compatibility-and-cost ladder (Route 1 + Route 4 + the isms bound)

Reframed per rev_premise P11: most unlock cells restate published results
(DeltaNet/Grazzi/GLA); the *novel* content is whether each prime is
**compatible with the BDH-isms and what it costs them**. Headline question:
"is the prime compatible, and what does it cost" — with the genuinely-open
BDH-specific sub-question front and center: can a delta rule function at all
when its keys live in a positive cone with disjoint antipodal supports, under
Q=K and scale-erasing LN (erasure-by-lookalike)?

**Arms** (all: mult 32, raw norm, F3-based mixture below, VocabV3):

| Arm | Mutation | Notes forced by review |
|---|---|---|
| B0 | none | 10 fresh seeds on the P8 mixture (P7 runs demoted to a labeled pure-REC reference row, never inside a cross-arm test; the s1 tag excluded as irreproducible — M5). B0 anti-write certificate built first (T8). |
| B1a | delta-erase, normalized direction, s∈(0,1) | β reparameterization per §1; per-level under weight sharing, shared w, per-level erase logged (T21); denom-arm z handling pre-registered as un-erased (T19); dual implementation + split-read equivalence tests (O6); ledger/surgery invalid — replaced by the erase-mass probe `s_t(S_{t-1}ᵀk̂_t)` logged as a first-class quantity (O7) |
| B1b | as B1a, s∈(0,2) | negative-eigenvalue regime, now actually reachable (T2/O1); coherent-band conditionality pre-registered (T3); runs regardless of B1a's outcome (v1's G2 inverted — M10: B1b ⊃ B1a, so B1a failure cannot justify cutting B1b) |
| B2 | untied Q/K | +31.8% params measured (O13); paired arm **B2m** = B0 at mult 42 (param-matched; M* comparisons use raw B0, speed comparisons use B2m); acquisition prediction two-sided with the kernel-shape measurement as the T-A3 test (T12); reverse-read probe kept as phenomenon measurement, causal attribution dropped (T11) |
| B3 | input-gated **per-address diagonal** decay γ_t = σ(Ux_t) ∈ R^N (GLA form) | promoted from scalar per rev_theory T10 (scalar buys only n_head=8 registers and is indistinguishable from B1a on these tasks; diagonal is what Sarrof requires and is content-selective forgetting); optional scalar variant B3s if budget; fp32 cumsum + per-chunk rebase, equivalence-tested against fp64 sequential at γ≈0.9/0.7 (O10); U gate parameter shared across levels |
| B4 | recipe: F4 adaptive curriculum | REC-only (its U/FF/PAR rows were 5 runs confirming a null — O4); 10 seeds vs the 10 fresh B0 (3 seeds could not decide its own predicted effect — M2/O4); success-rate endpoint, exact test, α/power stated |
| B5 | matched-param DeltaNet control | promoted from optional (rev_premise P6): bounds the whole isms question from above at 3 seeds. If B5 ≫ all BDH arms on the battery at matched params, the per-ism factorial is Phase 9's first item; if not, the isms collectively survive. Full factorial deferred with that trigger stated. |
| B6 | hybrid: softmax-attention level replacing every 3rd BDH level | Route 4 (rev_premise P1); same battery; if B6 ≈ B1a on U/FF at no acquisition penalty, the phase's honest headline is "hybridize, don't mutate" |

**Mixture** (pre-registered numbers, provisional until the task-validity gates
run, frozen before 8B): recall-task fraction 0.75 as P7, split REC:U:FF =
2:1:1 within it; LM filler 0.25. PAR is a separate run family. FF is a U
variant *within the same mixture run* (one joint run per arm per seed —
"Reading A"; O4's ambiguity resolved).

**Task designs** (all shortcut-audited; rev_residue R2/R3/R15):

- **U**: bind A→B, 1–4 rebinds A→C; **single probe per episode** (multi-probe
  is the F2 shortcut — R3); distractor retention measured from state snapshots
  or separate episodes, never a second probe; **recency-decorrelation cells**:
  ≥1/3 of eval episodes write another fact/rebind after the probed key's final
  binding, reported separately at the same bar (kills "emit latest value" —
  R2); episode length held ~constant across rebind counts by trimming gap
  draws, realized-distance distribution reported per cell (R13); capacity-
  matched primary cell K=2, R=1 (inside the measured M*=4; the prime claim
  rests on the low-load cell, load-sweep secondary — R5); one mult-128 B0 U
  arm as capacity control; `capacity.py` load curve at the U write burden
  committed before training. Endpoints: **U_latest and U_retain separately**
  (T4), primary = read-space projection ratio (T1), EM secondary; slope vs
  rebind count is the Route-0 discriminator (predicted: negative slope B0/B3?
  — no: negative slope B0, ~zero B1a/B1b; B3-diagonal predicted ~zero on the
  gated addresses); anti-write probe on every U-trained B0/B2 checkpoint with
  its decision rule stated (out-mass vs anti-write discriminated by
  opposing-sign write detection at shared addresses, bar: detection above the
  matched-null 95th percentile), erase-mass probe on B1/B3.
- **FF**: **multi-flip-flop** — ≥3 independently SET/RESET keys (register
  count above n_head where B3s runs — T10), interleaved, probe uniform over
  keys, randomized command→probe distance (kills bounded lookback — R2).
- **PAR**: geometry decorrelates k from episode length and from last-marker
  position (fixed-length episodes, k drawn independently, filler adjusted);
  a **length-parity control arm** reports what a length-only readout achieves
  (R15); **episode-aligned batching / loss-mask fix mandatory first** — as v1
  stood, 80% of k=64 episodes were mislabeled by window packing and the row
  was unfalsifiable (O2); curve criterion, not a point: EM(k) ≥ 0.9 through
  k=32 and above the length-parity control through k=64 (M11, T22); state-
  level parity probe (linear readout on ρ) alongside EM; unary-reference-
  stream variant as the designed rescue arm (T22); 5 seeds on B0 and B1b, 2
  on others.

**The matrix** (cells typed A/R; load-bearing cells starred; pass = CI
excludes bar; every cell reported as a load-slope):

| Arm | U_latest (sharp at low load) | U_retain | FF | PAR curve | REC acquisition |
|---|---|---|---|---|---|
| B0 | A\*: fail as *state* mechanism (mass-war signature: negative slope vs rebinds; a sharp *behavioral* switch with anti-writes found is in-class, not a falsification) | high | A: fail multi-FF at load | A: fail beyond control | R: baseline (10 seeds) |
| B1a | A\*: pass, ~zero slope | f(overlap) — stated vs measured ⟨q_A,q_D⟩ | A\*: pass | A: fail | R: two-sided (T13: bulk-direction erasure may hurt; mediating measurement logged) |
| B1b | A: pass | f(overlap) | A: pass | A\*: pass on coherent-band condition (T3) | R: ~B1a |
| B2 | A: fail | high | A: fail | A: fail | R: two-sided, kernel-shape measurement primary (T12) |
| B3 (diag) | A: pass on gated addresses | ~zero collateral on LN argument; crosstalk-ratio secondary (T5) | A\*: pass at register count > B3s capacity | A: fail | R: ~B0 |
| B4 | as B0 (REC-only) | — | — | — | R\*: cold-rate ↑, exact test at 10v10 |
| B5 | reported | reported | reported | reported | reported |
| B6 | reported | reported | reported | reported | reported |

Falsification attaches to starred A cells only, after the §2.4 replication
rule. **Scored cost columns for every arm** (the phase's actual output —
rev_premise P12): unlock slope, REC regression, acquisition survival curve,
**surgery/ledger preservation** (B0=B2=B6-BDH-levels exact; B3 exact given the
per-step decay log; B1 requires replay — the ordering derived in rev_premise
P8, measured not assumed), throughput (B1 measured 2.56× compiled), VRAM
(delta arms are exclusive on 24GB).

**Selection function** (pre-registered — P12): an arm is a scale candidate iff
(unlock with ~zero load-slope on ≥2 of {U_latest, FF} at stated bars) AND
(REC acquisition RMST ≤ 1.25× B0) AND (no REC endpoint regression beyond CI
overlap). Candidates ranked by (throughput × surgery preservation ×
acquisition reliability); ties break toward ledger preservation. B6 competes
on the same function. The comparative LM run (§8) takes B0 + the top
candidate.

---

## 5. Track 8C — Routes 2 and 3 on the common battery

v1 never tested the routes on a common yardstick (rev_premise P3). The common
battery is {U, FF, PAR, REC-as-acquisition-control}, identical bars.

- **8C.1 Variable-R on the mixture**: train B0-arch with L sampled per batch,
  on the same REC+U+FF mixture; eval with L swept past the trained range,
  including L scaled with load. The Route-2 question is whether FF/PAR/U
  performance at high load rises with eval-L. Plateau bar restated as a
  contrast (M19): mean K4 EM across trained-L range ≥ 0.9 with worst-depth
  Wilson lower bound ≥ 0.85, scored against R4's dome, conditional on REC
  criterion (R28). Compile note: distinct L values are distinct graphs —
  cache_size_limit raised; eval sweeps run uncompiled as today (O15).
- **8C.2 The hop/depth staircase** (redesigned per rev_theory T18 — v1's 3-hop
  at L=8 was inside the depth budget and tested nothing): the committed
  accounting is **k-hop needs L ≥ k+1** (1 transcription level + 1 per novel
  hop). Train at L=4 (affords 3 hops), sweep hops 1..6 × eval L ∈ {3..12};
  prediction: a diagonal frontier at hops = L−1 for the variable-L arm;
  fixed-L=14 cells are labeled replications of R4's collapse (R27). VocabV4
  (superset, §2.6); its own B0 baseline; 2-hop transformer gate per §2.1.
- **8C.3 Route 3 (restate)**: restate-then-answer on U *and* PAR (the PAR-CoT
  arm doubles as PAR's positive control — §2.1). Pre-registered bars (T14):
  restate-benefit on U decays with rebind count (slope < 0 with CI excluding
  0) and increases with restate→probe proximity; PAR-CoT EM ≥ 0.9 at k=64
  (the known-positive). Token-cost reported per benefit unit.

---

## 6. Track 8D — acquisition science (the phase P7's own finding demands)

Promoted to a peer track (rev_premise P2: P7 named optimization as the
blocker; v1 gave it one arm).

- **8D.1 Lottery decomposition — runs before everything** (M17): split
  `--seed` into `--seed-init`/`--seed-data` (two lines), 3×3 grid on B0-raw +
  3×3 on B0-denom. Output: variance attribution (init vs stream), which sets
  the seed budget for every other track and chooses between curriculum-side
  and restart-side interventions.
- **8D.2 Restart-on-stall**: is the basin event detectable online (gate_k4
  derivative, code-density inflection) early enough that kill-and-reseed beats
  waiting? If yes, a detect-and-restart policy is worth more than any prime,
  and C-iii is achievable by recipe alone.
- **8D.3 F4 adaptive curriculum** (=B4, specified in §2.8/§4).
- **8D.4 Curriculum generality** (rev_premise P13): FF trained flat vs
  "locally-cheapest-first" ramp, 2×2 seeds. Tests whether P7's most exportable
  principle transfers beyond recall.
- **8D.5 Recipe × mutation interaction** (M8): {B0, B1a} × {F3, F4}, the
  interaction pre-registered as the quantity of interest; fail cells under F3
  alone are reported as "not acquired under F3", never "does not unlock".

---

## 7. Track 8E — width, monosemanticity, and the appendix instruments

- **8E.1 mult-128 behavioral seeds** (un-deferred — rev_residue R17): 2–3
  fresh mult-128 F3 seeds (raw norm) + §6d extensions, ~103 min/run. Resolves
  R7's explicitly-open behavioral clause without waiting on any gate.
- **8E.2 Monosemanticity/WriteSAE battery** (restored — R4; v1 dropped a named
  Phase-8 candidate silently): eval-only, conditional on an acquired mult-128
  checkpoint from 8E.1 (a battery on the query-blind `bdh128d_f3_s0` would
  measure the wrong thing — that reason now stated rather than implied).
- **8E.3 Appendix instruments** (theory-confirmation, off the decision path,
  run opportunistically or handed to bdh-investigation): the parameter-free
  kernel test (predict K̂(Δ) from the measured code, correlate with the
  empirical kernel; ghost prominence only at each key's own spectral-mass
  argmax against the local log-decay envelope — T6); self-match dilution with
  matched next-tokens and non-probed key nouns as the control (T17, R22);
  spectral placement vs retention with named checkpoints
  {bdh32d_f3_s0x, s2x, bdh32r_f3_s0}, per-key episode counts sized for the
  attenuation calculation (M12/M14/R30). Clock-drift numbers recomputed at
  each arm's actual width (the theory's 10²·p horizon is a mult-128 figure;
  at mult-32 it is ~45·p — rev_theory §unexploited).
- **Baseline characterization retained on the decision path** (was 8A.1/8A.3;
  rev_premise P9 kept these two): the mass-war/update eval on existing
  checkpoints — with the T1 state-space primary, the R7 order×mass crossing
  (both write orders at every r), and the R8/M15 validity precondition
  (r→∞/r→0 sanity cells + prior-fallback rate gate; if most episodes fail it,
  the result is "not measurable on update-naive checkpoints", not a verdict) —
  as 8B's required B0-behavior reference; and the level-role decomposition
  with a **depth-preserving control ablation** (norm-matched shuffled read
  instead of zeroing, deltas reported against the control at the same level —
  T7), bar recalibrated against R3's measured 0.41 profile after a
  one-checkpoint pilot (R9), ablation implementation specified (zero the
  level-ℓ read; LN(0) guarded).

---

## 8. The scale gate and the capstone

- **Comparative LM run**: B0 + the §4 selection-function winner (and B6 if it
  is the winner), LM-scale (30–50M), curriculum episodes mixed into natural
  text, against the 8Z-calibrated baseline. Gated on the selection function
  only — the power constraint does not gate cloud runs (v1's G4 conflated an
  ops constraint with a sequencing choice; rev_premise P5).
- **Capstone (state-API demo)**: deferred until arm selection, and scoped
  honestly (rev_residue R18, rev_ops O7): surgery preservation is a *scored
  column* now; the demo runs only on an arm that preserves it; the §7-v1
  claims are restated with R3's numbers and scope tags (del_fact 0.95→0.000
  with matched-filler control 0.94; transplant 0.98; channel-split
  static-channel result s0x-specific; "no softmax model has this" replaced
  with the defensible "S-linearity admits exact write-level edits; softmax
  attention has no analogous closed form").
- Phase close: adversarial self-review (standing).

---

## 9. Budget, velocity (corrected), and the compute strategy

**Velocity, as measured across all P7 runs** (v1's table planned on the best
run — rev_residue R10, rev_ops O5): mult-32 F3 median **9.8 it/s effective
(range 8.7–21.3)** under the 2–3-job co-scheduling the queue actually does;
solo compiled ≈ 21.9 it/s. Per-run wall 28–42 min co-scheduled. Transformer
~8.8 it/s (~45 min). mult-128 3.9 it/s (~103 min). Delta arms: **2.56×
compiled (benchmarked), VRAM 11.3 GB ⇒ exclusive on 24 GB — their wall-clock
is their GPU time.** Warm-extension incidence ~50% × ~0.6 length on
capability runs (O5). Byte-level 30M (8Z): estimated 3–6 GPU-h/run, pinned by
a 1-seed pilot before the fleet launches.

**Run inventory** (mult-32-class unless noted):

| block | runs | GPU-h (est) |
|---|---|---|
| 8Z (30M byte, 6 runs) | 6 | ~25 |
| Task-validity gates (ropegpt × {U,FF,PAR,2-hop} × 2 seeds) | 8 | ~6 |
| 8D.1 lottery grid (9 raw + 9 denom) | 18 | ~9 |
| 8B: B0×10, B4×10 (48k cosine speed runs) | 20 | ~16 |
| 8B: B1a×5, B1b×5 (2.56×, exclusive) | 10 | ~13 |
| 8B: B2×8 + B2m×8 (paired speed) | 16 | ~10 |
| 8B: B3×5, B5×3, B6×3 | 11 | ~7 |
| PAR family (5+5 primary, 2×4 others, +controls) | ~20 | ~9 |
| 8C (variable-R ×3, staircase ×3, restate ×4) | 10 | ~8 |
| 8D.4/8D.5 | 8–12 | ~5 |
| 8E.1 mult-128 ×3 (+ext) | 3 | ~8 |
| capability-checkpoint extensions (~50% of claim arms) | — | ~15 |
| **total** | **~130–140** | **~130–140 GPU-h** |

At cloud 4090 rates that is **$45–65 of compute for the entire phase**. GPU
cost is not a constraint and never was; the binding resource is
**engineer-days: 28–41** (rev_ops §3's line-item table, adopted verbatim into
the plan), dominated by the dual-implementation + equivalence-test discipline
and the certificate harness. Descope order if time-boxed: full certificate
suite first (retain B0-anti-write and B1 certificates, negotiate B3's as
parallel work with bdh-investigation), then B3s/B1c optional arms, then 8E.3.

**Compute strategy (the fastest route to a training-based result).**

*Vendor*: **RunPod on-demand 4090s ($0.34/hr community while it lasts,
$0.74 secure) as the default lane; Vast.ai RTX 5090s ($0.32–0.40/hr
on-demand) for the delta/wide lanes** — the 5090's 32 GB removes the delta-arm
exclusivity and the mult-128 gradient-checkpointing tax, and it is the best
price/performance on the current market. Interruptible/spot is a false
economy at 4090 tier (measured ~11.5% below on-demand for real preemption
risk) — take on-demand; per-second billing on both vendors. Hold pods and
loop runs from the §2.7 manifest (container cold-start is 2–5 min, a 10–20%
tax on 25-min runs if you provision per-run). For the LM-scale block:
**Hyperstack A100 80GB at $1.35/hr** (per-minute billing, free egress) or
RunPod Secure H100 if staying on one platform. Egress free everywhere except
Vast (negligible at our volumes; avoid the outlier hosts). Full pricing table
with sources: pricing-scout report, 2026-08-16.

*Sequencing for wall-clock* (the actual answer to "fastest to a result"):

1. **Days 0–2** (code: seed-flag split, byte loader, loss-mask fix, cfg
   assert, atomic saves — the cheap prerequisite set): launch **8Z (6 runs on
   3–4 pods, overnight, ~$10)** and **8D.1 (18 runs on 4 pods, ~5 h, ~$4)**.
   These are the first training-based results of the phase — the premise
   check and the seed-budget calibration — and they need none of the kernel
   work.
2. **Days 2–7** (code: task generators + gates + certificates-for-B0): task-
   validity gates, then the B0/B2/B2m/B4 grid on 6–8 pods (~1 day wall,
   ~$15).
3. **Week 2+** (code: delta + gated kernels with equivalence tests): B1/B3 on
   2–3 5090 lanes (~1 day wall), PAR family, 8C, 8E.1 interleaved.
4. LM comparative run last, on A100s, after the selection function fires.

Local 4090 remains the dev/pilot/eval box (power constraint honored; it also
keeps eval instruments on the always-available machine). Nothing above uses
mallory-dev-1.

---

## 10. Gates (rewritten)

- ~~G1~~ dissolved (decoration — P9/T16). Replaced by the per-family
  **task-validity gates** of §2.1, which run first and can actually halt.
- **G2′**: B1b runs regardless of B1a (M10). Implementation-level divergence
  (the §1 runtime invariant tripping) is the only early-stop for either.
- **G3′**: "no arm separates from B0" is adjudicated per-family against the
  validity gates: valid task + no separation ⇒ the finding stands and Routes
  2/3 carry the phase; invalid task ⇒ recipe result, no arm conclusion, the
  F1/F2 precedent language applies.
- **G4′**: the comparative LM run is gated on the §4 selection function only.
  8Z is gated on nothing.
- Universal: pre-registered bars with CIs; amendments append-only; every
  number ships with its measurement file; adversarial review before close.

---

## §R Adversarial review ledger (v1 → v2)

Five referees, 102 findings: rev_methods M1–M19, rev_theory T1–T22, rev_ops
O1–O17, rev_residue R1–R30, rev_premise P1–P14. Reports committed under
`results/p8/design_review/`. Disposition:

**Accepted in full — structural** (the v2 skeleton): P1 (routes not
exhaustive → Route 0 null + B6 hybrid + named deferrals), P2 (acquisition
promoted to Track 8D), P3 (common battery for all routes), P4 (competence
operationalized §0), P5 (8Z launched first; G4 rewritten), P8+O7 (surgery
preservation as a scored column; capstone deferred and rescoped), P9+T16 (8A
scorecard and G1 dissolved), P11 (8B reframed compatibility-and-cost), P12
(selection function pre-registered), M1+R1+P7 (positive controls restored as
gating instruments), T15 (load as primary axis, slopes not points).

**Accepted in full — technical**: T1 (state-space primaries; falsifier was
inverted), T2≡O1 (β reparameterization; the v1 arm was numerically
impossible, measured), T3 (RoPE×delta conditionality + parameter-free erase-
efficacy test; B1c held optional), T4 (U_latest/U_retain split), T5 (both
retention predictions were unlicensed; overlap-conditioned restatement), T8
(B0 anti-write certificate; slope discriminator), T9 (A/R cell typing), T10
(B3 promoted to diagonal), T11 (reverse-leakage attribution dropped), T12/T13
(two-sided acquisition predictions + mediating measurements), T14 (Route 3
recharacterized, two new predictions), T18 (hop staircase at the boundary),
T19–T22, O2 (loss-mask/alignment fix; PAR was 80% mislabeled), O3+O17
(task-aware gates; B4's gate could never fire as written), O6 (dual
implementation budgeted), O8/O9/O12/O14 (resume/cfg-assert/atomic-save/
per-instance logs/VRAM declaration/require-compile), O10 (fp32 cumsum), O11+
R24 (VocabV4 compatibility matrix), O13 (B2m named), M2–M6 (seed counts,
survival analysis, 48k single-cosine for speed claims, fresh B0, aggregation
+ replication rules), M7 (validation-split gate for F4), M8 (recipe×mutation
crossing = 8D.5), M10 (G2 inverted), M11+T22+R15 (PAR curve criterion,
decorrelated geometry, length-parity control, 5 seeds), M12–M16, M17 (lottery
decomposition, runs first), M18–M19, R2 (shortcut-killing conjunctive bars +
recency-decorrelation + multi-FF), R3 (single probe), R5 (capacity-matched U
+ mult-128 control), R6 (held-out extension), R7 (order×mass crossing), R8+
M15 (validity precondition), R9 (bar vs R3's 0.41), R10+O5 (velocity table
corrected to medians), R11 (raw norm default; extension-aware budget), R12,
R13, R14 (mirror equivalence gate), R16, R17 (mult-128 seeds un-deferred),
R18, R19–R30, P13 (curriculum generality = 8D.4), P14 (PAR de-emphasized to
its diagnostic role), O4 (mixture stated; B4 REC-only at 10 seeds), O5, O15,
O16 (engineer-day budget adopted).

**Accepted modified**: P6 (isms factorial) — B5 promoted to a mandatory
matched-DeltaNet bound with the factorial's trigger pre-registered, full
per-ism decomposition deferred to Phase 9; reason: engineer-days are the
binding resource (O16) and B5 answers the decision-relevant question ("do the
isms collectively earn their keep") at 1/4 the cost. P-cut list (8A.4/8A.5/
8A.2) — moved to the 8E.3 appendix in their T6/T17-corrected forms rather
than deleted; reason: near-zero GPU cost and standing value to the theory
collaboration, but off the decision path exactly as argued. M3's n=27 option
— took the 2.5×-primary/8-seed/paired/log-rank package instead, as the
referee itself recommended.

**Rejected**: none outright. The closest call was O1 option 2 (L2-normalized
keys throughout), rejected *for the reasons the referee itself gave* — it is
a second confounded mutation; option 1 (normalized erase direction only) is
adopted.

**Corrections to the review**: rev_ops cites its B4 power table against
"P7's 1/4 (line 271) vs 1-of-3 (line 305)" — the 1/4 is the correct
denominator (the 1-of-3 line describes the bdh128 arm's cross-reference);
noted so the discrepancy the referee flagged is resolved rather than left
open. rev_theory T7's worry that level ablation is ill-defined was withdrawn
by the referee itself upon checking the per-level state structure; recorded
as verified-clean.

---

## §A1 Amendment (2026-08-16): performance review re-pricings — measured, append-only

An 8-agent performance review (report: `results/p8/perf_review.md`; raw data
`perf_review.json`; bench scripts `results/p8/bench/`; 10 same-session
benchmarks on the local 4090) amends §9's planning constants. Original text
above untouched.

- **B3 re-priced**: the gated-decay fold measured **2.55× / 14.62 GB** — not
  the assumed near-free — making B3 delta-class in time and near-exclusive in
  VRAM; the §9 "B3×5 ≈ 7 GPU-h" line is ~2× undersized. The bench also found
  two bugs in the v2 patch sketch (chunk-boundary rebase double-count;
  double k̃ scaling); **the fp64-validated recurrence in
  `results/p8/bench/bench_gla.py` is the only admissible production form.**
- **Delta package improved**: T20 reassociation measured **1.29×** (fp32
  equivalence 2.92e-6, declared fp-order change) and per-level grad-ckpt puts
  delta peak VRAM at **2.44 GB** (+35% time) — B1 is no longer
  VRAM-exclusive on 24 GB. A delta **dtype-policy bench** (queue-gap, <10
  min) may take the 2.56× planning constant to ~1.2–1.7×; the §9 **Vast 5090
  lane is now decision-pending** on that bench plus a 2-process co-residency
  test — if both land, the 5090 lane (and its cu130 toolchain fork) is
  dropped.
- **Gate fast lane**: batched fixed-pad-512 compiled gates measured
  **3.85×/3.21×** (mult-32/128); at P8 gate load (5 families × n=256) this
  saves an estimated 15–40 GPU-h phase-wide. Ships inside the O3 gate
  rewrite with a pre-registered single gate dtype (bf16 A/B on record;
  norope sweep to close before launch).
- **Cloud policy amended**: **one run per pod** (co-scheduling measured ~−11%
  aggregate steps/$ from P7 jsonls) + LPT manifest assignment (replaces §2.7's
  idx%N). SDPA ropegpt (1.41× vs compiled hand-rolled, −34% VRAM) lands
  pre-registered before the task-validity gates. Persistent
  `TORCHINDUCTOR_CACHE_DIR`/`TRITON_CACHE_DIR` + variable-L warmup;
  cache-blob/image machinery rejected.
- **Toolchain pins (§9 compute strategy amended)**: torch 2.13.0+cu126
  **cannot drive RTX 5090** (SASS sm_50–90, no PTX; no cu128 build of 2.13
  exists). Pin `pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime` for **all
  sm_89 lanes** (toolchain-identical to local); any 5090 lane requires the
  cuda13.0 image + driver ≥580.65.06 host filter + per-lane equivalence
  pass; bare `pip install torch` is banned (PyPI default is a CUDA-13 build
  that hard-fails on common cloud drivers); wheel/driver/GPU stamped into
  every jsonl header.
- **8Z prerequisite surfaced**: the assumed byte data-loader does not exist;
  a memmap uint8 loader (~0.5 day, sampling/doc-boundary/token-accounting
  pre-registered) joins the Days-0–2 code list. 8Z keeps single-chunk
  attention through T=1024 (crossover arithmetic; no chunked-kernel work at
  these T).
- **Local platform decision**: driver 560→580 + HWE kernel upgrade executes
  **now, before any baseline is frozen** (satisfying both the
  fix-from-the-start directive and the review's no-mid-phase-changes rule);
  the cu126 venv/wheel is retained as the phase's sm_89 platform.
  Acceptance: reproduce the 45.6 / 116.4 ms anchors within noise + one full
  equivalence-harness pass post-reboot, committed before the first
  speed-claim run.
- Consolidated equivalence/pre-registration flags: perf_review.md §3 (8
  items) — anything shipping without its flag is a protocol violation.
## §A2 Amendment (2026-08-16): Days-0–2 build landed — pre-registrations bound

The Days-0–2 prerequisite code is landed (commits e2bcf6a..c2e4b20: six
packages + a 3-referee review, 26 findings all verified, 4 MAJOR all fixed).
The following pre-registrations are now **binding**, recorded under
`results/p8/prereg/` with their measurement files:

- **loss_mask.md** — the O2 window-severing fix: measured 41.49% of answer
  tokens were severed-and-trained-on under P7 packing (matches rev_ops O2),
  0 after; a training-distribution change vs P7, so P7 runs are reference
  rows only (as §2 already required).
- **gate_dtype.md** — gate fast lane: bf16 phase-wide default; compiled-fp32
  lane is EXACT vs the P7 reference (0/256 flips on all 18 P7 checkpoints);
  bf16 worst case 4/256 flips on the lowest-EM checkpoint, ≤1 flip in the
  criterion zone; --gate-n=256; speed 3.81–3.83×/3.21× (fp32 fallback
  1.47×). Gate numerics never change mid-phase.
- **sdpa.md** — control-path SDPA: parity ≤2.1e-6 (0/64 flips on trained
  ckpt), 1.93× at the P7 shape, 1.37× at the 8Z shape, windowed 1.51×;
  lands before all task-validity gates. (Implementation note: the control
  lives in review/gpt_rope.py, not p7/modeling.py.)
- **bytes_corpus.md / 8z_configs.md** — TinyStoriesV2 uint8 memmaps (2.195GB
  train / 22.2MB val, 0x00 doc separator, sha-pinned); 8Z arms sized and
  instantiated: byte-BDH mult-32 D=560 (30.39M) vs byte-gptrope 8×560
  (30.43M, +0.14% non-embed); ICL bins 40–103 vs 448–511; smoke: 7.6 / 45
  it/s, 17.2 / 2.4 GB at B=16 T=512.
- **fleet_ops.md** — manifest/worker/mirror/merge contracts incl. the
  tag-reuse guard (recovery = --resume-full or explicit --clobber) and the
  terminal-instance analysis rule for resumed runs.
- **pre_launch_obligations.md** — three items with no landed owner (delta
  production kernel, --require-compile, gate_u/ff/par families), each with
  its trigger; none gates 8Z/8D.1.

Trainer now: --seed-init/--seed-data, --resume-full (exact, refuses
finished runs), --resume-warm (documented ramp replay), per-instance jsonl
with platform stamps, atomic saves, --data bytes, p7/gates.py fast lane.

- **Platform upgrade completed 2026-08-16** (driver 560.35.05→580.178.04-open,
  kernel 6.8.12→7.0.0-28 HWE; cu126 wheel unchanged): full harness pass
  (identities ~1e-6 both norms, grad_cos 0.9998) and anchors reproduced
  within noise — compiled baseline 46.4 ms (was 45.6, +1.8%), delta C=128
  118.7 ms (was 116.6), T20 1.288× (was 1.289×), per-level ckpt 2.44 GB
  (identical), equivalence 2.921e-6 (identical). Ratios unchanged to three
  digits; §9 planning constants stand. Record:
  `results/p8/bench/rebaseline_post_upgrade.txt`. These are the phase's
  official velocity anchors. (Side effect: kernel-mft-dkms removed —
  Mellanox mst/firmware ops need a newer MFT before use; mlx5 data path
  unaffected.)

## §A3 Amendment (2026-08-16): 8D.1 executed — acquisition protocol re-defaulted

Track 8D.1 ran same-day as three fleet waves (54 runs; analyses
`results/p8/8d1_wave{1,2,3}_analysis.md`). Findings, binding on all
subsequent tracks:

- **Cold acquisition on the fixed-mask distribution is a waiting-time
  process at moderate LR.** Protocol rates: 24k fast cosine ≈ 5% (1/19
  pooled); 48k slow cosine ≈ 43% (6/14 pooled); 24k budget with 48k shape
  1/10 — budget (time at useful LR), not decay shape, is the lever
  (A-vs-B Fisher p ≈ 0.043).
- **Default training protocol for every Phase-8 arm: 48k single cosine.**
  Capability cells needing an acquired checkpoint: 5 init seeds
  (P≥1 ≈ 0.92 at measured p̂ ≈ 0.4); rate-comparison cells: 10. Init seeds
  are the sampling axis. §6d warm extension survives only as capability
  salvage, never in rate statistics.
- Wave-1's "init-dominance" and wave-2's cell predictions were refuted in
  sequence (scorecards in the wave analyses) — per-(init,data) outcomes are
  protocol-conditional; only protocol-level rates are stable claims. §9
  budgets re-derive from these rates.
- **8Z pilot (n=1/arm)**: byte-BDH 0.5705 bpb vs matched gptrope 0.6129 at
  30.4M params / 393M bytes, BDH ahead at every logged checkpoint; ICL
  scores equal (−0.094/−0.096). C-i's competitiveness bar is met with
  margin at pilot scale; wall-clock cost 5.9× the control. Pilot geometry
  frozen: B=16, T=512. The 8Z fleet (3 seeds/arm) inherits it.
