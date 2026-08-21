# Q-0x geometry re-run — the learned key geometry is IMPORTANT on 43 of 48 GDN layers

**Pre-registered verdict, threshold 0.5, primary arm `isotropic`, primary
interval a cluster bootstrap over whole documents:**

| layer | observed RMST(384) | isotropic | **ratio** | 95 % cluster CI | **verdict** |
|---|---:|---:|---:|---|---|
| 0 | 60.9 | 121.2 | **1.99×** | [1.87, 2.14] | unresolved |
| 1 | 39.4 | 78.9 | **2.00×** | [1.90, 2.12] | unresolved |
| 28 | 39.1 | 124.4 | **3.18×** | [3.04, 3.35] | **important** |
| 57 | 6.6 | 59.3 | **9.04×** | [8.02, 10.41] | **important** |

*Re-run 2026-08-20 with three corrections, none of which changed a verdict:
clusters are **33 articles** (not 35 parquet rows — two pairs are paragraphs
of one article); the isotropic arm is **16 independent draws** with the draw
resampled as a variance component (it was one fixed draw, so its
Monte-Carlo variability was invisible); and the `shuffled` permutation is
drawn **per unit** (it was four draws per layer, shared across all 35 × 48
units).*

**Removing the learned key geometry is *important* on 43 of 48 GDN layers
at the full frame (§13); `unresolved` on five that sit on the 2.0 bar, and
`small` on none. The unresolved set is NOT depth-ordered.** On layer 0 the
two pre-registered endpoints DISAGREE and no endpoint-independent verdict
is available.

Stated precisely, because the shorter version was collapsing two
pre-registered endpoints into one:

> The **RMST(384) endpoint** is `unresolved` at layers 0 and 1 (1.99×,
> 2.00×, straddling the 2.0 bar) and `important` at layers 28 and 57.
> The **fixed-horizon survival endpoint** identifies an *important* effect
> at layer 0 (+32.9 pp at h = 128) and agrees elsewhere. **The
> disagreement reflects distribution-shape dependence and precludes a
> single endpoint-independent verdict** (§12).

It is "small" nowhere on the primary endpoint — the equivalence region
[0.80, 1.25] is entered by no layer.

**Intervals are calibrated at 90.7–94.7 % — EVERY measured cell is below
the nominal 95 %, not straddling it** (§11). Every interval
below should be read that way; there is no analytical correction applied
and none is claimed.

> **⚠ Read the ratio as a truncated-area contrast, not a lifetime
> multiplier.** Independent review established that no single
> multiplicative factor maps observed onto isotropic (§6). These are
> `E[min(H,384)]` ratios at threshold 0.5. They are valid as such and are
> **not** half-life multipliers.

**Unit of analysis: 33 independent article clusters, yielding 6,720
within-article survival observations per condition.** The 6,720 are not
6,720 independent observations, and every interval below resamples whole
articles. (Also: the model has 16 linear key heads serving 48 value heads,
so the 48 "heads" are 16 key streams triplicated — carried automatically by
article-level resampling, but it means 6,720 overstates the information
content.)

Capture `p9/q0x_capture.py` (35 documents, per-document, 83 s GPU);
measurement `p9/q0x_geometry.py`; estimator `p9/q0x_survival.py`;
pre-registration `q0x_freeze_and_protocol.md` §8–§9, fixed before the
capture ran. Audited in `failure_ledger_adjudicated.md`; keys are captured
with the kernel's exact `l2norm`, and re-running on faithful keys
reproduced every figure below to three significant figures.

---

## 1. What this corrects in Q-02

**(a) Layer 1 is not null — and Q-02's error there was the *statistic*,
not the sample size.** Q-02 reported 1.00× and concluded "on layer 1 the
geometry does literally nothing". The median genuinely does not move: it
is **2 tokens in every one of the five arms**. But RMST(384) goes
39.4 → 78.9 and p90 goes **127 → 342**. Both readings are true. Geometry
does nothing to the typical write on layer 1 and doubles the tail, and a
median-only reading cannot see it.

**(b) The cone model *understated* layer 57, it did not overstate it.**
Q-02 concluded "E0c's synthetic overstated the effect by roughly 3–7×".
For layer 57 the synthetic predicted 5.8× and the properly powered
measurement gives **9.04× [8.02, 10.41]** (`q0x_geometry48.json`; an earlier
draft here read [8.06, 10.26], which no committed artifact produces). That conclusion is reversed for
the layer where geometry matters most.

**(c) The "layer-dependent sign" of temporal order is falsified.** Q-02
found shuffling *hurt* layer 0 (98.5 → 71.5) and *helped* layer 57, and
built an argument on the sign being layer-specific. Measured properly the
sign is **never negative**:

| layer | 0 | 1 | 28 | 57 |
|---|---:|---:|---:|---:|
| `shuffled` ratio | 1.01× | 1.18× | 1.79× | 2.00× |
| CI | [0.98, 1.04] | [1.15, 1.21] | [1.72, 1.85] | [1.86, 2.17] |

*(Per-unit permutations. The earlier 1.02/1.19/1.75/2.14 came from four
shared draws per layer with permutation uncertainty unpropagated; L57 moved
2.14 → 2.00. No verdict changed.)*

Temporal order is irrelevant on layer 0 (**small**) and matters more with
depth. Monotone, not sign-flipping.

## 2. The layer ordering — the third "surviving" claim needed correction

`q02b` established the ordering **0 > 28 > {1, 57}** — since FALSIFIED, see below — at P ≥ 0.968, and the
freeze document listed it as one of three claims that survived. Paired
cluster bootstrap on the observed arm
(regenerated 2026-08-21 into `results/p9/q0x_crosslayer.json` by
`p9/q0x_crosslayer.py`; every point estimate reproduces exactly):

| comparison | ratio | CI | |
|---|---:|---|---|
| L0 vs L1 | 1.54× | [1.47, 1.62] | L0 > L1 |
| L0 vs L28 | 1.55× | [1.42, 1.69] | L0 > L28 |
| L0 vs L57 | 9.27× | [7.90, 10.90] | L0 > L57 |
| **L1 vs L28** | **1.01×** | **[0.94, 1.08]** | **TIED** |
| L1 vs L57 | 6.00× | [5.18, 6.99] | L1 > L57 |
| L28 vs L57 | 5.96× | [5.24, 6.82] | L28 > L57 |

**The true ordering is 0 > {1 ≈ 28} > 57.** What survives: L0 highest and
L57 lowest, both decisively. What does not: `28 > 1` is false — they are
statistically tied — and grouping **1 with 57 was wrong**, since layer 1
sits 6× above layer 57. Of the three claims the freeze said survived, this
is the second to need amendment once measured properly.

## 3. ⚠ The verdict is NOT stable to the 0.5 threshold

The pre-registered threshold — "the write is gone when its transported
norm falls below **half**" — is an instrument assumption of exactly the
kind this project has been repeatedly burned by (`0.5117`, `0.08`, `0.9`).
Swept:

| layer | thr = 0.25 | **thr = 0.50 (pre-reg)** | thr = 0.75 |
|---|---|---|---|
| 0 | 1.21× small | **1.99× unresolved** | 3.35× important |
| 1 | 1.10× small | **2.00× unresolved** | 4.30× important |
| 28 | 1.40× unresolved | **3.18× important** | 5.80× important |
| 57 | 2.24× important | **9.04× important** | 11.74× important |

**Three of four layers change verdict with the threshold.** The
pre-registered verdict in the headline stands as the pre-registered
verdict — that is what pre-registration is for, and it is not revised
after seeing this table — but **its generality is limited to the 0.5
criterion, and that must be quoted with it.**

What survives the sweep: **layer 57 is important at every threshold**, and
the effect-size ordering `57 > 28 > {0, 1}` is stable throughout.

A post-hoc reading, offered as a hypothesis and not a finding: effect size
is monotone in the threshold, so removing geometry does not shift the
distribution uniformly — it **fattens the tail**. A strict threshold
measures deep decay, which the gate `g` dominates; a lenient one measures
the first rapid loss, which the keys dominate. If that is right, E0's
"the gate does the work" and E0a's "the geometry does the work" were
measuring different parts of one curve. **Untested. It is the obvious next
experiment and it is not run.**

## 4. Secondary endpoint, and where it disagrees with the primary

Pre-registered: survival at h = 32 and h = 128, important if ±15 pp is
excluded at either.

| layer | Δ at h=32 | Δ at h=128 | secondary verdict |
|---|---:|---:|---|
| 0 | +10.4 pp | **+32.8 pp** | important |
| 1 | +4.4 pp | +14.5 pp | not important, not small |
| 28 | **+30.6 pp** | **+28.4 pp** | important |
| 57 | **+30.0 pp** | **+19.7 pp** | important |

**The secondary endpoint calls layer 0 important where the primary called
it unresolved.** Both are reported; the primary is primary. The divergence
is the same tail story as §1(a) — layer 0's RMST ratio is diluted by a
large unaffected body while its survival at 128 nearly triples.

## 5. Scope and non-licences

- **The corpus is the binding constraint, not compute.** wikitext-2-raw
  supplies **37 documents** ≥ 512 tokens across all splits, of which this
  experiment uses **35** (= 33 distinct articles) — 93 % of the available
  corpus at this length, not all of it. The cluster bootstrap is 1.5×–3.3× wider than the naive
  per-unit interval, so an iid reading would have been overconfident by up
  to 3.3×. (That factor is a CI **width inflation**, not Kish's variance
  design effect; the JSON field is `ci_width_inflation`.)
- ~~**L57's interval carries 11.9 % extrapolated bootstrap replicates.**~~
  **WITHDRAWN 2026-08-20 — the claim was false and it contradicted the
  bullet three lines below it.** The `extrapolated` predicate was wrong:
  it fired whenever the last observation fell below τ, omitting the
  `S(last) > 0` conjunct, so it also fired when the KM curve had already
  reached zero and the area was **exact**. Measured: **244 of 244** of
  L57's flagged replicates were false positives, and **zero** replicates
  were genuinely extrapolated. The `[8.04, 10.15]` sensitivity figure was
  computed by discarding 244 exact replicates — and could not be
  regenerated by shipped code, since `ratio_bootstrap` took no `flag`
  argument. The predicate is now a *measurement* of the tail term actually
  added (`p9/q0x_survival.py::RMST.extrapolated`), `tail_area` is
  serialised so the boolean is re-derivable from the artifact, and
  `frac_flagged` is **0.0 on every layer and arm**. The next bullet was
  the true one all along.
- **One corpus, one length, one checkpoint, four layers of 64.** The four
  layers were chosen in Q-02 to span the retention range; they are not a
  random sample, so "deep layers" means these two deep layers.
- **Verdicts hold at threshold 0.5 only** (§3).
- Censoring is 0.0 %–8.8 % and **every RMST is flagged
  `extrapolated: False`** — the horizon amendment (512 → 384, filed before
  the capture) means the primary statistic is fully supported by evidence
  for every unit, with no extrapolation anywhere.
- **Half-life is a norm threshold on the transported write.** It is
  lineage persistence under the operator — **not** an information horizon,
  not a claim about what the model can retrieve, and not behavioural.
- `isotropic` replaces the key geometry with random unit vectors. That
  answers "does the learned geometry matter", **not** "which property of
  it matters" — `centred` (1.10/1.20/1.34/2.42×) and `whitened`
  (1.69/1.82/2.66/7.55×) decompose it, and Q-03 is the entry that would
  characterise it.
- Nothing here unfreezes Q-03, Q-04 or Q-05; each needs its own
  effect-derived n.


---

## 6. The estimand is a truncated-area contrast, not a lifetime multiplier

Independent review (`gpt-5.6-sol`, max effort) attacked the scalar framing and
**won**. A single time multiplier requires every within-layer quantile
ratio to be equal. They are not:

| layer | isotropic/observed at p50 / p75 / p90 | PH coefficient, h=2 → 256 |
|---|---|---|
| 0 | 4.63 / 2.28 / 1.69 | .925 → .393 |
| 1 | **1.00** / 3.84 / 2.69 | .970 → .563 |
| 28 | 3.82 / 5.33 / 4.55 | .692 → .392 |
| 57 | 10.00 / 20.50 / 15.77 | .210 → .459 |

Proportional hazards fails too — the coefficient varies by 1.72–2.36×
within a layer. Censoring cannot explain it: every quantile quoted lands
before the 447-step minimum window.

**So "how long does a write survive?" is not a scalar question here.** The
intervention changes the *shape* of the survival distribution. Layer 1 is
the clean demonstration: the median does not move at all (2 → 2) while p90
goes 127 → 342. Reporting a half-life ratio was conceptually
underspecified from the start — the threshold instability in §3 is a
symptom of that, not an independent problem.

This is why the KM curves are now retained in the artifact; the earlier
runner discarded them, which made this very question unanswerable from the
data it shipped.

## 7. Cluster-level power — what 35 documents can actually decide

The earlier "n ≥ 768 is powered" claim was derived under an **iid**
sampling unit and licenses nothing about this design. Replaced by a
non-parametric hierarchical analysis (`p9/q0x_cluster_power.py`) that
resamples whole observed documents, imposes a known ratio by AFT scaling,
re-censors at each unit's own window, and runs the actual decision rule
(150 studies × 400 replicates):


> **⚠ THE NULL ROW IS A TAUTOLOGY — WITHDRAWN 2026-08-20.** At `c = 1.0`
> `scaled_arm` returns `ceil(1.0 x t) = t`, so arm B is **bit-identical**
> to arm A: every replicate gives a ratio of exactly 1.0, the CI collapses
> to [1, 1], and "small 100 %" is arithmetic, not power. The deeper defect
> is that arm B is a *deterministic monotone map* of arm A at every `c`, so
> the simulation carries **zero unit-level replay scatter** — and AFT
> scaling is precisely the scalar-multiplier model that §6 shows the real
> intervention does not obey. **The claim "35 clusters are ample and
> equivalence is reachable" is therefore NOT SUPPORTED and is withdrawn.**
> A correct null needs two *independent* draws (e.g. two isotropic arms),
> which have a true ratio of 1.0 with realistic scatter. What survives:
> understated variance means real intervals are *wider*, so `unresolved`
> at a true 2.0x is if anything reinforced.

| true ratio | L0 | L1 | L28 | L57 |
|---|---|---|---|---|
| 1.00× | ~~small 100 %~~ tautology | ~~small 100 %~~ | ~~small 100 %~~ | ~~small 100 %~~ |
| 1.25× | small 100 % | small 100 % | small 100 % | unresolved 100 % |
| 2.00× | unresolved 100 % | unresolved 100 % | unresolved 100 % | unresolved 100 % |
| 3.00× | important 100 % | important 68 % | important 100 % | important 100 % |
| 9.00× | important 100 % | important 100 % | important 100 % | important 100 % |

~~**35 clusters are ample, and equivalence is reachable on every layer**~~
**WITHDRAWN — see the box above; the null row that licensed this is a
tautology.** Whether equivalence is reachable at 33 clusters is **open**. So the shallow-layer
`unresolved` is **not** a power failure: a true 2.00× returns `unresolved`
100 % of the time *by construction*, because 2.0 is exactly the decision
boundary, and L0/L1 measured 1.99× and 2.00×. **They are sitting on the
threshold, not starved of data.** The one genuinely weak cell is L1 at a
true 3.0× (68 %).


---

## 8. `nogeom` — exact geometry removal, and it is important on EVERY layer

**Post-hoc, not pre-registered.** Added after the audit, as a deterministic
reference with no random draw at all. The pre-registered verdict remains
the `isotropic` row in the headline; this is reported alongside it.

Setting `β = 0` on the operators removes the delta-rule projection
*exactly*, leaving pure gate decay. It is the algebraic limit of "geometry
removed", it needs no random keys, and it therefore sidesteps both the
Monte-Carlo draw and the GQA key-sharing mismatch entirely.

| layer | observed | `nogeom` | ratio | 95 % cluster CI | verdict |
|---|---:|---:|---:|---|---|
| 0 | 60.9 | 202.9 | **3.33×** | [3.13, 3.58] | important |
| 1 | 39.4 | 98.1 | **2.49×** | [2.37, 2.63] | important |
| 28 | 39.1 | 169.4 | **4.33×** | [4.16, 4.52] | important |
| 57 | 6.6 | 108.7 | **16.56×** | [14.67, 19.06] | important |

**Two things follow.**

First, the arms form a clean monotone ladder at every layer —
`observed < centred < shuffled < whitened < isotropic < nogeom` — so the
manipulations decompose the effect rather than merely perturbing it.

Second, and more interesting: **`nogeom` is *important* on all four layers,
including the two where `isotropic` is unresolved.** Random keys are not a
neutral control — a random unit key still projects onto the transported
write and still destroys it, just in an unlearned direction. So the shallow
layers' `unresolved` reflects how much damage *random* geometry does, not
an absence of geometry-driven decay. Removing the projection outright
lengthens the horizon by 2.5×–16.6×.

This does not overturn the pre-registered result; it says the
pre-registered contrast is a *conservative* measure of what key-driven
decay costs.


---

## 9. Is `small` reachable at 33 clusters? Partly answered.

The earlier answer was a tautology (§7 box). Replaced with a null that has
**genuine scatter**: two *independent isotropic realisations*. Both arms
are the same intervention on the same writes, differing only in the random
draw, so the **true ratio is exactly 1.0 by construction** while the
unit-level scatter and the within-article dependence are real, not
simulated. 120 pairs per layer from 16 realisations, `p9/q0x_null_power.py`.

| layer | `small` | `unresolved` | `important` (type I) | median CI half-width |
|---|---:|---:|---:|---:|
| 0 | **100 %** | 0 % | **0 %** | 0.0033 |
| 1 | **100 %** | 0 % | **0 %** | 0.0028 |
| 28 | **100 %** | 0 % | **0 %** | 0.0023 |
| 57 | **100 %** | 0 % | **0 %** | 0.0054 |

**What this establishes.** The decision procedure has **zero type I error**
on a real null, and the `small` verdict is **attainable** — the machinery
can return equivalence rather than merely failing to reject. That was the
open question and it is answered in the affirmative.

**What it does NOT establish, and the gap is large.** The null pair shares
everything except the random draw, so article-level variation *cancels* in
the paired ratio. Its interval is **40×–224× tighter** than the real
isotropic-vs-observed interval:

| layer | null half-width | real half-width | ratio |
|---|---:|---:|---:|
| 0 | 0.0033 (0.33 %) | 0.135 (6.8 %) | 41× |
| 1 | 0.0028 (0.28 %) | 0.112 (5.6 %) | 40× |
| 28 | 0.0023 (0.23 %) | 0.155 (4.9 %) | 68× |
| 57 | 0.0054 (0.54 %) | 1.197 (13.2 %) | 224× |

So this is a **floor on achievable precision**, not an estimate of the
precision a null between *structurally different* arms would have. Whether
33 clusters could declare equivalence between two genuinely different
interventions of equal magnitude is **still open**, and no construct on
this data settles it: the only exactly-null pair available is two draws of
the same intervention. (A global orthogonal rotation of the key field is
exactly equivariant — it reproduces the half-lives bit-for-bit — so it is
the identity in disguise and cannot serve as a null either.)

**Also not derived:** power against a true non-null effect. §6 established
the intervention is a distribution-*shape* change, so no scalar-multiplier
alternative is an adequate stand-in, and approximating it with one is what
produced the tautology in the first place. Left open rather than faked.

---

## 10. The verdict envelope — what the scalar was hiding

Every verdict now ships with an envelope (`p9/q0x_envelope.py`), and
`q0x_lint` rule L7 rejects any verdict reported without one. Three things
it surfaced that the bare ratios did not.

**Every primary verdict is heterogeneous across start position.** The
pooled ratio is an average over four strata that genuinely differ:

| layer | start 8 | start 16 | start 32 | start 64 | spread | strata agree? |
|---|---:|---:|---:|---:|---:|---|
| 0 | 1.85 | 2.09 | 2.04 | 2.01 | 1.13× | yes — all `unresolved` |
| 1 | 1.82 | 2.04 | 2.04 | 2.13 | 1.17× | yes — all `unresolved` |
| 28 | 3.59 | 3.15 | 3.30 | 2.87 | 1.25× | yes — all `important` |
| 57 | 8.45 | 7.78 | 10.28 | 9.64 | 1.32× | yes — all `important` |

So the headline numbers are **mixtures** and must be read as such. But the
*conclusion* survives stratification: at every layer all four strata return
the same verdict. Heterogeneous in magnitude, homogeneous in verdict.

**Threshold instability is far broader than §3 reported.** §3 swept the
primary arm and found 3 of 4 layers flip. Sweeping **every** arm whose
verdict is quoted — which obligation C6 required and which had never been
done — **15 of the 20 arm-layer cells are verdict-unstable.** Among the
primary arm only **L57 is stable**; L0, L1 and L28 all move. Several
secondary arms span all three verdicts across τ ∈ {0.25, 0.50, 0.75}
(`whitened` and `isotropic` on layers 0 and 1, `shuffled` on layer 28).
This does not revise the pre-registered verdict at τ = 0.5, but it widens
the scope clause considerably: **only the layer-57 result is
threshold-robust.**

**Five pooled quantiles are undefined in some of their own strata**, and
one is on a primary arm: L28 `isotropic` p90 = 446 against a 447-token
minimum window. Also `nogeom` p75/p90 on layers 0, 28 and 57 and p90 on
layer 1. The pooled value exists only because pooling borrows across
strata; each is now flagged in the artifact rather than reported as if
estimable.

**And the analysis family is declared, not asserted in prose.** `nogeom`
carries `EXPLORATORY — not in the pre-registration; no confirmatory
conclusion may rest on it`, taken from the arm registry. L7 fails the run
if a post-hoc arm is not so labelled.

---

## 11. Coverage of the procedure that actually decides — it under-covers

Obligation C1: the only coverage evidence in this repo was for a
**single-arm, iid, non-ratio** bootstrap on simulated lognormal lifetimes.
Every verdict here comes from a **paired cluster percentile bootstrap on an
RMST(384) ratio over 33 article clusters**. Validating one and reporting
the other is validation by proxy.

Measured directly (`p9/q0x_coverage.py`): the 33 observed articles are
taken as the population, θ is the full-sample ratio, a study is 33 articles
drawn with replacement, and the shipped procedure runs inside it. 300
studies × 400 inner replicates. Monte-Carlo SE is 1.26 pp.

| layer | arm | θ | coverage | vs nominal 95 % |
|---|---|---:|---:|---|
| 0 | isotropic | 1.99 | 94.3 % | ok |
| 0 | nogeom | 3.33 | 94.7 % | ok |
| 1 | isotropic | 2.00 | **90.7 %** | −3.4 SE |
| 1 | nogeom | 2.49 | **91.7 %** | −2.6 SE |
| 28 | isotropic | 3.18 | **92.3 %** | −2.1 SE |
| 28 | nogeom | 4.33 | 94.0 % | ok |
| 57 | isotropic | 9.04 | **92.3 %** | −2.1 SE |
| 57 | nogeom | 16.56 | 93.3 % | ok |

**The intervals are modestly anti-conservative. A nominal 95 % interval is
really about 91–94 %, and on layer 1 the deficit is 3.4 SE — real, not
Monte-Carlo noise.** Misses are roughly balanced between the two tails, so
this is an interval that is slightly too *narrow* rather than one that is
displaced. Every reported interval in this document should be read as
approximately 92 % rather than 95 %.

**No verdict flips.** The two `important` verdicts sit far from their bar:
L28's lower bound would have to fall **34 %** and L57's **75 %** to reach
2.0, against a width correction of a few percent. And widening only pushes
`unresolved` further into `unresolved`, so L0 and L1 are unaffected in
direction. The conclusions survive; the stated precision does not.

This also finally discharges the deficit the estimator rebuild disclosed
and never carried forward — the 88.2 % short-horizon RMST coverage. Layer
57's observed arm has a median of 1 token and sits squarely in that regime,
and it is one of the cells measured off nominal here.

**Scope.** This is calibration against the *empirical* population of 33
articles, not the text population they came from. A procedure can calibrate
against the sample it was given and still generalise badly.

---

## 12. The secondary endpoint, implemented — and it disagrees with the primary

§8 pre-registered a secondary endpoint and the runner docstring restated
it, but **it was never implemented and no artifact ever carried its
verdict** — so it was a post-hoc reading wearing a pre-registered label.
It now has one spelling (`DESIGN.secondary_verdict`), is computed by a
paired cluster bootstrap on the survival difference in percentage points,
is serialised, and lint rule L8 re-derives it from its own stored intervals.

**Four cells where the two pre-registered endpoints disagree:**

| layer | arm | primary | secondary | Δ at h=128 |
|---|---|---|---|---|
| 0 | **isotropic** | `unresolved` | **`important`** | +32.9 pp [+30.8, +34.7] |
| 0 | whitened | `unresolved` | `important` | +20.3 pp [+18.6, +22.0] |
| 28 | shuffled | `unresolved` | `important` | +10.6 pp [+9.6, +11.6] |
| 57 | centred | `important` | `unresolved` | +0.7 pp [+0.4, +1.1] |

**The first row is the consequential one.** On layer 0 the *primary*
pre-registered endpoint says `unresolved` (1.99×, straddling the 2.0 bar)
while the *secondary* pre-registered endpoint says `important` — survival
at h = 128 nearly triples, +32.9 pp with an interval nowhere near ±15 pp.
Both were fixed in advance. Neither is post-hoc.

This is not a measurement problem and more data will not settle it. It is
the same fact §6 identified from the other side: **the intervention changes
the shape of the survival distribution**, so an area-ratio and a
fixed-horizon survival difference are measuring different features and can
legitimately disagree. Layer 0 has a large unaffected early body that
dilutes the RMST ratio, and a tail that geometry removal massively extends.

The headline retains the primary verdict, because that is what §8 makes
primary. But **"unresolved on layers 0 and 1" is now an incomplete
statement of the pre-registered result** and should not be quoted without
its secondary counterpart. Layer 1 is unaffected — both endpoints return
`unresolved` there (+14.5 pp, just inside the ±15 pp bar).

---

## 13. Full frame — 48 GDN layers, and the four-layer sample was NOT representative here

All 48 GDN layers, same pre-registered rule, same 33 article clusters:

| arm | verdict distribution | ratio range |
|---|---|---|
| `isotropic` (primary) | **43 important, 5 unresolved** | 1.91× – 9.04× |
| `nogeom` (exploratory) | **48 important** | 2.23× – 16.56× |

**Removing learned key geometry is `important` on 43 of 48 GDN layers.**
Median 3.19×, quartiles 1.91 / 2.38 / 3.19 / 4.09 / 9.04. The five
unresolved layers are **0, 1, 42, 46, 49** — all sitting on the 2.0 bar
(1.91×–2.06×), none of them `small`.

**And the four-layer sample was unrepresentative in exactly this respect.**
Each sampled layer reproduces its own value and verdict *exactly* — the
data is the same — but **L0 and L1 are 2 of only 5 unresolved layers in the
entire model, and they were 2 of the 4 layers sampled.** The sample's
verdict mix was 50 % unresolved against a full-frame 10 %.

That is not bad luck. Q-02 chose those layers to *span the retention
range*, i.e. deliberately to pick extremes — and the boundary cases came
with them. So the earlier headline, "important in the deep layers and
unresolved in the shallow ones", **overstated the unresolved region by 5×**
and mislocated it: L42, L46 and L49 are deep layers that are also
unresolved, and the pattern is not depth-ordered.

**This corrects §1 rather than the sample's arithmetic.** Nothing measured
at four layers was wrong; the generalisation drawn from it was. γ showed
the same lesson from the other side (§4): the sample reproduced the
*pattern* faithfully while over-representing the boundary.

**Corrected statement:** removing learned key geometry is `important` on
**43 of 48 GDN layers** at threshold 0.5, `unresolved` on five that sit on
the decision boundary, and `small` on none. Exact removal (`nogeom`) is
important on **all 48**.
