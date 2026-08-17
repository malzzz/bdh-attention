# 8E.2 — monosemanticity / WriteSAE battery: results

**Date**: 2026-08-16 · **Track**: P8_DESIGN §7 8E.2 (restored by
rev_residue R4) · **Pre-registration**:
`results/p8/prereg/battery_8e2.md`, committed at `abec9355` **before the
instrument was written or run**. Every bar, reading-order row, control
and ceiling quoted below is from that document, not from these results.

**Co-residency, recorded per the standing instruction**: a process from an
unrelated repository (`qwen38-qua-moe`) and another wave's `cii_recall.py`
shared this GPU during the run. **8E.2 therefore makes no timing,
throughput or cost claim of any kind**, and none may be added by
amendment. Every endpoint below is an EM, a rate, a purity or a CI — all
co-residency-invariant.

---

## 1. Verdict

All three instrument-validity gates pass. The reading order (§12 of the
prereg) is applied mechanically in `p8e2/analyze.py::reading_order`; the
first matching row is the verdict.

| lane | row | verdict |
|---|---|---|
| **π_ctx over the full declared budget — the pre-registered lane** | **3** | **NULL — no monosemantic structure above the search budget** |
| π_ctx restricted to eligible units — unregistered refinement (§10) | 5 | **INSTRUMENT INFLATION** — the untrained model clears the same bar |
| z-statistic — unregistered addition | — | **VOID** (its own null is numerically unbounded; §10) |

**C1 fails, on both checkpoints, by a wide margin and in the same way.**
The causal clauses do not depend on which lane sets the threshold, and
they fail identically in all of them:

- **M3 (storage ablation) fails.** Δ_targeted / Ceiling_{ℓ\*} = **0.000**,
  bootstrap 95% CI **[0.000, 0.000]** (bar: ≥ 0.50 with CI lower bound
  > 0.25), against a *measured* Ceiling_{ℓ\*} of **0.370** (i1) and
  **0.460** (i2).
- **M7 (directed steering) fails.** Flip rate **0.000**, Wilson 95%
  **[0.0000, 0.0019]** on n = 1 972 (i1) and **[0.0000, 0.0020]** on
  n = 1 963 (i2) — bar: ≥ 0.20 absolute and ≥ 0.25 × Transplant_{ℓ\*},
  against a measured Transplant_{ℓ\*} of **0.549** (i1) / **0.408** (i2).
- **M5 (beats matched-random) fails**: gap 0.000, CI [−0.001, 0.000].
- M4 and M6 pass **vacuously** — the intervention changes nothing
  anywhere, so it is trivially specific and the shuffled-feature null is
  trivially dead.
- **M8** holds *for the negative*: both checkpoints agree exactly.

The sharpest single statement the data supports:

> Ablating the 32 most concept-selective synapse addresses at ℓ\* returns
> the **identical answer on 1 972 / 1 972 episodes** (i1) and
> **1 963 / 1 963** (i2) as the depth-preserving control. Not the same
> rate — the same episode-by-episode outcome. At m = 512, 16× the bar's
> set size, the agreement is 1 970/1 972 and 1 961/1 963.

Reading-order row 3's own gloss ("the strongest negative available")
needs the qualification in §10: in the pre-registered lane **nothing could
have passed**, because the threshold itself came out degenerate. The
substantive negative is the causal leg, which had ample power and used it
(§7).

---

## 2. Preconditions (§5 O1–O4) — the reference frame

All four ran on **unmodified P7 code**. Each ships its own file.

### O1 — behavioural reference · `results/p8/8e2/battery_m128_i{1,2}.json`

| endpoint | m128_i1 | m128_i2 | `bdh128d_f3_s0` (V-1 control) |
|---|---|---|---|
| K1 EM | 0.890 | 0.785 | 1.000 |
| K2 EM | 1.000 | 0.960 | 0.535 |
| **K4 EM** | **0.985** | **0.945** | **0.245** |
| K6 EM | 0.775 | 0.715 | 0.200 |
| K8 EM | 0.660 | 0.510 | 0.145 |
| per-probe EM | 0.960 | 0.935 | 0.247 |
| all4_track_rate | 0.850 | 0.780 | 0.000 |
| **query_blind_rate** | **0.000** | **0.000** | **0.980** |
| wrongkey_stored_leak | 0.790 | 0.795 | 1.000 |
| state full / reset / nofact | 0.950 / 0 / 0 | 0.945 / 0 / 0 | 0.220 / 0 / 0 |

(V-1 column from the frozen `results/p7/battery_bdh128d_f3_s0.json`, read
only.) The subjects do query-conditioned selection; the V-1 control does
not. That contrast is what R4 said the battery had to wait for.

**Raw-128 activation census** (the number the prereg needed and the record
did not have — the only mult-128 census on file was a *denom* checkpoint):
x density per level, i1 `[0.205, 0.199, 0.202, 0.212, 0.251, 0.440]`,
i2 `[0.201, 0.203, 0.206, 0.208, 0.229, 0.328]`; gate density i1
`[0.0084, 0.0072, 0.0076, 0.0089, 0.0167, 0.0234]`. Raw-128 is **denser**
than denom-128 (`bdh128d_f3_s0`: x 0.103–0.202). Measured over all
ctx-eligible corpus positions rather than the probe's last token, the
density is 0.119–0.184 (`disc_i1_l*.json:x_density_ctx`).

### O2 — surgery reference and the per-level ceiling · `surgery_m128_i{1,2}_k{2,4}.json`

K = 4, n = 100, every condition identity-gated:

| condition | i1 | i2 |
|---|---|---|
| noop | 0.98 | 0.97 |
| del_fact (all levels) | **0.000** | **0.000** |
| del_filler (matched) | 0.98 | 0.97 |
| transplant | 0.95 | 1.00 |
| keep_static_only | 0.09 | 0.27 |
| keep_rot_only | 0.91 | 0.78 |
| del_fact_L0 … L5 | 0.92 / 0.66 / 0.63 / 0.75 / 0.51 / 0.50 | 0.92 / 0.72 / 0.62 / 0.71 / 0.55 / 0.47 |

### O3 — exactness · `o3_exactness_{i1,i2,s0}.json`

`ledger_identity_check` on 25 held-out episodes per arm: max relative
error **4.51e-06** (i1), **4.27e-06** (i2), **4.26e-06** (s0), against the
1e-3 gate. Passes on raw-128 and on denom-128.

### O4 — level registration · `o4_level.json`

Computed and written **before any selectivity statistic existed**, from a
different measurement (O2's K=4 profile), exactly as §5 O4 requires:

| ℓ | 0 | 1 | 2 | 3 | 4 | **5** |
|---|---|---|---|---|---|---|
| Ceiling_ℓ (pooled) | 0.055 | 0.285 | 0.350 | 0.245 | 0.445 | **0.490** |

**ℓ\* = 5.** Every ℓ ≥ 1 clears the 0.10 in-scope floor, so reading-order
row 2 ("no testable level") does not fire.

---

## 3. Instrument-validity gates (§9) — all three pass

| gate | requirement | result |
|---|---|---|
| **V-1** capability linkage | the query-blind `bdh128d_f3_s0` **must fail** M3 and M7 | **passes**: M3 ratio 0.000, flip 0.000, on n = 2 000 (`causal_s0_c*.json`) |
| **V-2** pipeline correctness | π_ctx for KEY at ℓ = 0 must sit at chance (1/62 = 0.0161) | **passes**: max over eligible units **0.0241**, median **0.01613**, vs a null p95 of 0.257 (i1) / 0.327 (i2); at chance on all four arms |
| **V-3** exactness | ledger ≤ 1e-3; every surgical condition identity-gated per episode | **passes**: O3 above; per-episode gate drops **28/2 000** (i1), **37/2 000** (i2), **0/2 000** (s0) |

V-2 is the strongest available confirmation that the pipeline measures
what it claims: at ℓ = 0, `x_sparse` is an exact function of the token id
(proved in `p8e2/test_8e2.py::test_level0_theorem`, max deviation < 1e-5),
so KEY purity must be at chance *as a theorem*. It came out at 0.01613 —
1/62 to four figures — while **TOKEN purity at the same level is 1.000**.
That is the token-identity ceiling, present exactly where §7.3 predicted.

---

## 4. The N4 null — what the declared search budget does to the paper's statistic

Budget: 196 608 unit-sites × 1 051 concepts = **2.066 × 10⁸ tests**, over a
1 000-episode discovery corpus (250 708 tokens, 241 708 ctx-eligible),
200 label shuffles preserving every per-concept marginal.

| lane | N4 threshold = 95th pct of the max statistic | max over 200 draws | median |
|---|---|---|---|
| **π_ctx, all 196 608 unit-sites (pre-registered)** | **1.0000** | 1.0000 | **1.0000** |
| π_ctx, eligible units only (fire ≥ 1%) — i1 | 0.7929 | 0.8467 | 0.6894 |
| π_ctx, eligible units only — i2 | 0.8542 | 0.9191 | 0.7020 |
| π_ctx, eligible units only — untrained (N5) | 0.6830 | 0.7163 | 0.6326 |

**The pre-registered statistic is saturated.** At 2.07e8 tests the maximum
purity reachable under pure label noise is 1.0 in the median shuffle — so
no observed value can exceed the FWER-0.05 threshold, and M1 is
unfalsifiable in that lane. This is a first-class result: it is the direct,
quantitative answer to P7_RESEARCH §3.4's *"no baseline given the same
search budget"*. Given the same search budget, the paper's statistic has
**zero** discriminating power.

Per-family thresholds (i1, eligible lane, 95th pct / Bonferroni-over-7):
TOKEN 0.102/0.111, KEY 0.257/0.296, VAL 0.499/0.626, ROLE 0.645/0.705,
POSITION 0.358/0.383, RECENCY 0.371/0.384, IS_PROBED_FACT 0.793/0.844.

---

## 5. M1 / M2 — what clears, and what it is

`disc_{arm}_l{0..5}.json` and `.npz`; counts in
`verdict.json:arms.*.M1M2`.

| clause | i1 | i2 | verdict |
|---|---|---|---|
| **M1**, pre-registered lane | 0 units | 0 units | **fails** |
| **M1**, eligible lane | 6 598 CMUs at ℓ ≥ 1, 55 concepts | 8 298 CMUs, 48 concepts | passes (bar: ≥ 20 units, ≥ 5 concepts) |
| **M2** as written (π_ctx ≥ 0.50 × π_raw) | 1.00 of CMUs | 1.00 of CMUs | passes |

**But the family breakdown settles what those CMUs are.** A CMU is a unit
clearing the threshold with AUC ≥ 0.90 and firing rate ≥ 1%. On both
trained checkpoints, at every level, **100 % of CMUs win on a TOKEN or a
ROLE concept. Zero win on KEY, zero on VAL, zero on IS_PROBED_FACT.**

| level | i1 CMUs (families) | i2 CMUs (families) |
|---|---|---|
| 0 | 186 (TOKEN 186) | 275 (TOKEN 272, ROLE 3) |
| 1 | 765 (TOKEN 765) | 1 305 (TOKEN 1 300, ROLE 5) |
| 2 | 1 340 (TOKEN 1 231, ROLE 109) | 1 714 (TOKEN 1 617, ROLE 97) |
| 3 | 1 483 (TOKEN 1 168, ROLE 315) | 2 437 (TOKEN 2 091, ROLE 346) |
| 4 | 2 103 (TOKEN 1 434, ROLE 669) | 1 939 (TOKEN 913, ROLE 1 026) |
| **5 = ℓ\*** | 907 (ROLE 476, TOKEN 431) | 903 (ROLE 580, TOKEN 323) |

**At ℓ\* not one of the 20 frozen KEY concepts has a CMU at all.** The
single most KEY-selective eligible address at ℓ\*, over all 20 concepts,
reaches π_ctx of only 0.065–0.392 (i1, median 0.145) and 0.054–0.528 (i2,
median 0.161) — below even the family-restricted KEY threshold (0.257 /
0.327), let alone the global one. The causal leg was nevertheless run on
these sets, so the strongest available candidate got a fair test.

**N5 (untrained arm)** clears the same bar: 181 CMUs at ℓ ≥ 1 spanning
9 concepts, at its own identically-constructed threshold — which is why the
eligible lane reads row 5, INSTRUMENT INFLATION, rather than row 4 or 6.
Its CMUs are also exclusively ROLE and TOKEN.

---

## 6. The causal leg (§8 I1–I4, §9 N2/N3/N7)

20 frozen concepts × 100 episodes on corpus **E** (disjoint from the
discovery corpus D by the `disc` predicate — 1 229 vs 1 260 pairings, zero
shared), unit sets found on D, ~48 conditions per episode, every condition
exact write algebra on a per-episode ledger.
Files: `causal_{i1,i2,s0}_c{0..19}.json`.

| condition | i1 (n = 1 972) | i2 (n = 1 963) | s0 / V-1 (n = 2 000) |
|---|---|---|---|
| noop | 0.961 | 0.941 | 0.268 |
| **N3 depth-preserving control (m = 32)** | **0.962** | **0.941** | **0.268** |
| **I1 ablation (m = 32)** | **0.962** | **0.941** | **0.268** |
| matched-random mean (R = 20) | 0.962 | 0.941 | 0.267 |
| N7 shuffled-feature harvest | 0.960 | 0.941 | 0.267 |
| C3 paper-method set (top-32 by π_raw) | 0.961 | 0.941 | 0.267 |
| I2 read-path ablation | 0.962 | 0.941 | 0.268 |
| concept-absent ablation (M4) | 0.961 | 0.941 | 0.267 |
| **delete the fact's writes at ℓ\* (Ceiling)** | **0.592** | **0.481** | 0.000 |
| delete the fact's writes at all levels | 0.001 | 0.000 | 0.000 |
| **whole-fact transplant at ℓ\* (Transplant)** | **0.549** | **0.408** | 0.002 |
| **I3 targeted transplant (m = 32)** | **0.000** | **0.000** | 0.000 |
| I4 activation clamp on the steered read | 0.000 | 0.000 | 0.000 |
| donor-only baseline | 0.000 | 0.000 | 0.000 |

### m-curve (§9 N11) — flat everywhere

| m | 1 | 4 | 16 | **32** | 128 | 512 |
|---|---|---|---|---|---|---|
| Δ = EM(ctrl) − EM(abl), i1 | 0.000 | −0.001 | 0.000 | **0.000** | +0.001 | −0.000 |
| Δ, i2 | 0.000 | 0.000 | 0.000 | **0.000** | +0.001 | 0.000 |
| flip rate, both | 0.000 | 0.000 | 0.000 | **0.000** | 0.000 | 0.000 |

### The bar, clause by clause

| clause | bar | i1 | i2 | |
|---|---|---|---|---|
| M1 | ≥ 20 units, ≥ 5 concepts, ℓ ≥ 1 | 0 (registered lane) | 0 | **fail** |
| M2 | π_ctx ≥ 0.50 × π_raw | 1.00 | 1.00 | pass as written; see §5 |
| **M3** | Δ/Ceiling ≥ 0.50, CI lower > 0.25 | **0.000, CI [0.000, 0.000]** (Ceiling 0.370, CI [0.348, 0.392]) | **0.000, CI [0.000, 0.000]** (Ceiling 0.460, CI [0.437, 0.485]) | **fail** |
| M4 | \|ΔEM\| ≤ 0.05, CI upper < 0.10 | 0.000, CI [0.000, 0.000] | 0.000 | pass (vacuously) |
| **M5** | Δ_targeted − Δ_random ≥ 0.10 and > 95th pct of R = 20 | **−0.000**, random p95 = 0.001 | **0.000**, random p95 = 0.000 | **fail** |
| M6 | Δ_shuffled ≤ 0.05 and 0 units above threshold | 0.002, CI [0.000, 0.003]; perm-0 max 0.688 < 0.793 | 0.000; perm-0 0.727 < 0.854 | pass |
| **M7** | flip ≥ 0.20 and ≥ 0.25 × Transplant, CI excludes 0.05, donor-only ≤ 0.02 | **0.000**, Wilson [0.0000, 0.0019]; Transplant 0.549; donor-only 0.000 | **0.000**, Wilson [0.0000, 0.0020]; Transplant 0.408 | **fail** |
| M8 | every clause on both checkpoints, no tuning | — | — | holds, for the negative |
| STRONG | ratio ≥ 0.80, flip ≥ 0.50 × Transplant at m ≤ 8 | not reached | not reached | — |

**The instrument had power and used it.** The same code, the same
episodes, the same level, the same ledger: removing the fact's seven write
tokens at ℓ\* costs 0.370–0.460 EM and substituting the donor's costs
0.408–0.549 in flip rate. Removing the 32 (or 512) addresses the
selectivity search nominates costs **nothing at all**. This is exactly the
intervention the paper does not perform, and the answer is negative at
n = 1 972 / 1 963 episodes with a CI that excludes 0.002.

---

## 7. C3 — the paper's own method against the controlled one (reported in every row)

The paper's method as described: post-hoc raw selectivity, no null, no
eligibility filter, no intervention. Run as its own lane on the same
activations (`disc_*_l*.json:real.pi_raw_*`, `.npz:topraw_*`).

**Units with π_raw ≥ 0.9 for some concept — real vs one label shuffle
through the identical method:**

| level | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| i1 real | 608 | 5 800 | 6 828 | 9 993 | 14 275 | 8 938 |
| i1 shuffled | 0 | **1 064** | **1 672** | **1 803** | 228 | 1 |
| i2 real | 218 | 5 324 | 8 248 | 7 710 | 13 596 | 11 988 |
| i2 shuffled | 0 | **1 067** | 62 | **1 571** | 1 175 | 1 |

At ℓ = 1–3 the uncontrolled method's yield is **15–30 % reproduced by pure
chance**, and it offers no way to tell which. Among i1's 5 800 level-1
"concept synapses" it reports 301 KEY-concept and 267 VAL-concept
synapses; at level 2, 576 KEY and 490 VAL. Top-1 raw purity for the 20
frozen KEY concepts hits **1.000** at levels 1–3 on both checkpoints.

**Then the controlled lane answers each of those claims:**

1. Under the max-statistic null at the declared budget, the threshold is
   **1.0** — none of them survives.
2. Restricting to units that fire on ≥ 1 % of positions and demanding
   AUC ≥ 0.90, **every** survivor is a TOKEN or ROLE detector; the KEY and
   VAL winners do not survive.
3. Ablating the paper's own top-32 by raw purity changes EM by
   **0.000** on both checkpoints.
4. An **untrained** model at the same config through the same pipeline
   also clears the eligible-lane bar (181 CMUs, 9 concepts).

**That dissociation is the durable contribution of this track**, and the
prereg required it be reported whatever C1's sign. The uncontrolled method
says "thousands of concept synapses, including hundreds for specific
bindings". The controlled method says: a chance-matched search finds as
many; the survivors are surface-token and role detectors; and none of them
carries the binding.

One qualification, in the paper's favour and recorded: the trained
checkpoints' paper-lane yield is genuinely larger than the untrained arm's
(untr: 0/0/6/85/268/512 units ≥ 0.9, almost all POSITION). Training does
create real high-purity structure. It is role, token and position
structure, and at ≤ 512 addresses it is not the binding.

---

## 8. C2 — the WriteSAE leg

Top-k SAE per head at ℓ\*, **M = 2N = 8192, k = 16** — the operating point
fixed in the prereg — trained on the write-side codes `x_sparse^{(5,h)}`
of a 400-episode discovery sub-corpus (102 209 tokens).
Files: `sae_{i1,i2,untr}.json`, `sae_causal_{i1,i2}.json`.

- Reconstruction is good: FVU per head **0.010–0.029** (i1),
  **0.017–0.029** (i2). The untrained control SAE reaches only 0.212–0.235,
  so the dictionary is genuinely fitting learned structure.
- Selectivity: real max π_ctx = 1.000 vs an eligible-lane null p95 of
  0.752 (i1) / 0.765 (i2) — the SAE features clear. **So does the
  untrained-model SAE** (real 1.000 vs null p95 0.720). N6's first
  trivial-readout control therefore **fires**: an M = 2N dictionary finds
  sparse directions whether or not there is anything to find.
- **Causally: ablating the 32 most concept-selective SAE features at ℓ\*
  costs 0.000 EM** (i1 0.938 → 0.938; i2 0.932 → 0.932), identical to 32
  random features. The change of basis finds nothing the native address
  basis missed.

**C2 is negative.** The escalation clause (§7.4: "run in full only if the
native leg fails M1 or M3") is triggered but was not exercised beyond the
headline operating point — recorded as unrun work in §12.

---

## 9. Deviations from the pre-registration

Stated as deviations, with direction of effect.

| § | registered | run | why / direction |
|---|---|---|---|
| 6.2 | discovery corpus **2 000** episodes | **1 000** (250 708 tokens; 241 708 ctx) | activation matrix is 16.8 GB/level at 1 000; a smaller corpus **raises** the null max, i.e. conservative against a positive claim. E-corpus episode counts unchanged (20 × 100). |
| 6.4 | AUC in a dedicated pass over ≤ 5 000 candidates | AUC on a shared 60 000-position ctx sub-sample, candidate pool = top-3 000 by π_ctx ∪ top-3 000 by z ∪ top-256 per frozen concept | tractability; the same sub-sample is used for every concept |
| 7.4 | SAE on the full discovery corpus | 400 episodes, 3 000 Adam steps/head | tractability; FVU ≤ 0.029 shows it converged |
| 8 | ~26 conditions/episode | ~48 (adds the m-curve at every m, the C3 paper-set ablation, and I4) | strictly more, not fewer |
| 11 | one N4 threshold | the registered one **plus** two unregistered lanes (eligible-restricted, z-standardised), reported alongside and never in place of it | the registered threshold came out degenerate (§4); §10 |

**Boundary cases the prereg leaves open, fixed here and recorded** (all in
`p8e2/corpora.py`, all fixed before any model was run):
IS_PROBED_FACT is a one-concept family, so a family-balanced purity over it
is identically 1; an internal complement concept (not part of the declared
1 051-test budget, never scored) supplies its denominator, making its
chance level 1/2. POSITION = absolute-position quartile; RECENCY = index of
the most recently seen fact (0–3) — with gaps randomised these are not
functions of one another. KEY at probe positions = the probed key; VAL is
not assigned at probe positions (the value is not present there; assigning
it would make VAL a synonym for "probe position"). The N3 control permutes
the removed rows **within a head**, since a cross-head permutation would
change each head's written mass.

---

## 10. Unregistered outcomes — named as such

The prereg is silent on each of these. They are reported, not resolved.

1. **The pre-registered max statistic is degenerate at the declared
   budget.** Its FWER-0.05 threshold is 1.0 in the median shuffle, so M1
   could not have passed for any observation. Reading-order row 3 fires,
   but its gloss ("nothing survives") must be read as "nothing *could*
   survive", which is a stronger statement about the statistic than about
   the model. The eligible-restricted lane is the repair — and it too
   fails its own trivial-readout control (row 5).
2. **M2's arithmetic does not discriminate.** π_ctx ≥ 0.50 × π_raw holds
   for 100 % of CMUs, because they were *selected* on π_ctx. What settles
   "is this token identity?" is N8's winning-family report, which says
   TOKEN or ROLE for every surviving unit on both checkpoints. The
   pre-registered M2 clause and the pre-registered N1/N8 controls give
   opposite readings; the controls are right and M2 as drafted is not a
   usable discriminator.
3. **The ≥ 1 % firing-rate eligibility criterion is not transportable to
   the SAE basis.** Top-16-of-8192 gives a mean feature density of
   16/8192 = 0.00195 by construction, so the criterion excludes 98.9 % of
   SAE features (725 of 65 536 eligible on i1, 653 on i2). Any future
   cross-basis comparison needs a density-matched criterion.
4. **The z-standardised lane (my own unregistered addition) is void.** Its
   null max runs to 10⁶–10⁷ because units whose within-family activation is
   numerically constant have an unresolvable variance. It is reported in
   `verdict.json` for completeness and carries no weight.
5. **The mult-128 raw level profile inverts R3's mult-32 denom profile.**
   R3 (`P7_RESULTS.md:228-230`) measured L0 as the *most* causally
   important level (0.41 EM drop) and L1–L3 as mild (~0.12). Here L0 is
   nearly inert (Ceiling 0.055) and the deep levels carry the binding
   (L4 0.445, L5 0.490). The prereg's §7.3 argument — "the level that is
   simultaneously most causally important and most trivially monosemantic
   is the trap" — turns out **not** to describe these checkpoints: at
   mult-128 raw the trivially-monosemantic level is also the causally
   *least* important one. The trap is real but it is at L1–L4, where TOKEN
   purity is still 1.000 and Ceiling is 0.245–0.445.
6. **The channel split also inverts.** R3 on `bdh32d_f3_s0`: static-only
   0.36, rotating-only 0.06. Here at K = 4: static-only 0.09 / 0.27,
   rotating-only 0.91 / 0.78. At mult-128 raw the read is carried by the
   rotating subspace. Descriptive, from O2, outside 8E.2's claim.
7. **Ceiling_{ℓ\*} measured against the N3 control (0.370 / 0.460) is
   smaller than O2's `noop`-referenced value (0.480 / 0.500)**, because the
   causal corpus is E (held-out, `disc`-complement) while O2 uses
   `pool="any"`. Both are reported; the bar used the N3-referenced one, as
   registered.

---

## 11. Scope — what n = 2 licenses, and what it does not

Licensed, and stated with the mandatory tags: **on both acquired mult-128
raw-norm F3 checkpoints in this lineage (2 initializations at ONE data
seed, REC family only, ℓ\* = 5), sets of ≤ 512 synapse addresses selected
for concept purity on a held-out discovery split carry no measurable part
of a REC binding: ablation costs 0.000 of a 0.370–0.460 level ceiling and
directed transplant redirects the answer at a rate whose 95 % upper bound
is 0.002.**

**Not** licensed, restated from §13 of the prereg so it cannot be quietly
assumed: any *rate* over checkpoints (n = 2 is not a denominator); any
per-checkpoint n = 1 outcome as a claim; any claim about mult-128 in
general, BDH in general, denom norm, other widths, other task families
(U/FF/PAR/LM — these checkpoints have **never seen U**; `recipe="f3"`,
`GATE_FAMILIES["f3"] = ("rec",)`), or natural text; any claim controlling
for the **data seed** — both checkpoints share `seed_data = 0`, so
data-stream-specific structure is *replicated, not controlled*; any speed,
throughput or cost claim (§ header).

A negative generalises no further than a positive would. What this rules
out is the ≤ 512-address, single-level, REC-binding version of the
concept-synapse claim on these two checkpoints — which is the version the
paper's evidence class asserts.

---

## 12. Open issues (reported to the coordinator, not acted on)

1. **P8_DESIGN §9 still has no budget line for 8E.2** (prereg §16.1). The
   track is eval-only and consumed roughly one hour of serialized GPU;
   an append-only §A amendment is the coordinator's call.
2. **`p7/battery.py` and `p7/surgery.py` needed no change** to run at
   mult-128 raw (prereg §16.5 asked this be reported either way). Both ran
   unmodified and produced sane numbers on raw and denom.
3. **The M2 clause and the N4 statistic both need redrafting** before any
   future monosemanticity battery reuses them — see §10.1 and §10.2. A
   density-matched eligibility criterion (§10.3) is a precondition for a
   fair native-vs-SAE comparison.
4. **Unrun, declared**: the §7.4 full SAE escalation (all M, all k, all
   ℓ ≥ 1) is triggered by C1's failure but was run only at the registered
   headline operating point. The post-RoPE channel-pair activation lane
   (§6.1 secondary) was not needed and was not run.
5. **`m128_i0`** (the censored run) was available as the optional
   acquisition-linkage arm and was **not** run; with C1 failing on both
   acquired checkpoints it could not have changed the verdict.

---

## 13. Files — every number above ships with its measurement file

| file | contents |
|---|---|
| `results/p8/prereg/battery_8e2.md` | the pre-registration (frozen, append-only) |
| `results/p8/8e2/battery_m128_i{1,2}.json` | O1 behavioural reference + raw-128 census |
| `results/p8/8e2/surgery_m128_i{1,2}_k{2,4}.json` | O2 surgery reference and level profile |
| `results/p8/8e2/o3_exactness_{i1,i2,s0}.json` | O3 ledger exactness (V-3) |
| `results/p8/8e2/o4_level.json` | O4 level registration (ℓ\* = 5) |
| `results/p8/8e2/disc_{i1,i2,untr,s0}_l{0..5}.json` | per-level real maxima, the 200-draw N4 null, densities, C3 raw-purity counts |
| `results/p8/8e2/disc_{arm}_l{lv}.npz` | per-unit purities, firing rates, AUCs, harvested unit sets (disk-only intermediates, not committed) |
| `results/p8/8e2/causal_{i1,i2,s0}_c{0..19}.json` | per-episode EM for every condition, per concept, with the unit sets used |
| `results/p8/8e2/sae_{i1,i2,untr}.json`, `sae_causal_{i1,i2}.json` | C2 WriteSAE and its N6 controls |
| `results/p8/8e2/verdict.json` | thresholds, M1–M8, gates, mechanical reading-order verdict |
| `results/p8/8e2/harness.log` | `p7/test_harness.py` run before commit (prereg §15) |
| `p8e2/` | the instrument: `corpora.py`, `monosem.py`, `causal.py`, `writesae.py`, drivers, `analyze.py`, and the two self-test suites |
| `results/p8/8e2_report.html` | rendered report, published at <https://claude.ai/code/artifact/e7edd368-d5a0-491c-965c-6c5bab73e3ed> |

Reproduce: `bash p8e2/run_all.sh` (idempotent, one `flock` per command),
then `python p8e2/analyze.py` and `python p8e2/summarize.py`.
Instrument self-tests: `p8e2/test_8e2.py` (24 checks, incl. the level-0
theorem and exact equivalence of the surgical probe read with
`BDH.forward`) and `p8e2/test_pipeline.py` (end-to-end on a tiny CPU
model). Both must end `PASS`.
