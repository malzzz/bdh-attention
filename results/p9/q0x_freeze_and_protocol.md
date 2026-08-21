# Q-0x is FROZEN. The estimator gets rebuilt before the question is asked again.

> **STATUS 2026-08-20: the freeze is DISCHARGED for the geometry question
> only.** The estimator was rebuilt (`p9/q0x_survival.py`), validated
> (`q0x_estimator_rebuild.md`), and the single pre-registered re-run
> completed (`q0x_geometry.md`). §4's "outstanding item" is done. **Q-03,
> Q-04 and Q-05 remain frozen** and each still needs its own
> effect-derived n.

**No further provenance measurement runs until the protocol below exists
and is committed.** Not E0d, E0e, E0f each producing another headline —
one properly powered measurement with the estimator frozen in advance.

The reason is `q02b_order_and_instability.md`: the estimator used to
generate several successive mechanistic stories was operating in a regime
where ordinary sampling variation could move the reported median from
**2 to 82**. Once that is known, **E0 → E0a → E0c → Q-02 has to be reread
partly as instrument-development history, not purely as a sequence of
discoveries about Qwen.** That is a good thing to find out now, and it is
a bad thing to keep building on.

---

## 1. The reporting rule, corrected

`q02b` proposed "n ≥ 300 per cell". **Withdrawn** — that is another magic
constant waiting to betray us, exactly like `0.5117`, `0.08` and `0.9`
before it. The rule is:

> **No provenance statistic is reportable until its uncertainty is small
> relative to the effect the experiment is intended to distinguish.**

Sample size is then derived per experiment from the effect it must
resolve, not asserted in advance.

## 2. Make the distribution the object

The per-write half-life within a single layer spans p05 = 1 to
p95 = 258 tokens. A single median is not a description of that. Every
future measurement reports, per (layer, arm):

- the **empirical survival curve** `P(H > h)`;
- **p10 / p25 / p50 / p75 / p90**;
- **survival at fixed, pre-registered horizons** `h ∈ {2, 8, 32, 128, 256}`
  — chosen before the data, so no horizon is picked after seeing where
  the curves separate;
- **distribution-free bootstrap intervals** on each of the above;
- **restricted mean survival time** to a fixed horizon (512), which is
  well defined under censoring where a bare mean is not.

Quantile-based inference is the right tool precisely because it does not
require pretending these data are Gaussian.

## 3. Document boundaries become CENSORING, not contamination

Q-02 concatenated four documents into one 2048-token stream and 6 of 48
layer-0 measurements transported past a boundary, using operators the
real model never applied to that write (each document had a fresh state).
That was disclosed as contamination. It is better handled as what it is:

> A write whose contribution has not crossed the threshold before its own
> document ends is **right-censored at the remaining document length**.

Documents are never concatenated for transport. This makes the whole
measurement a survival analysis, which is conceptually correct — it is
literally time-until-an-identifiable-contribution-falls-below-criterion —
and it removes the boundary artefact instead of caveating it.

## 4. The geometry question gets asked ONCE, with an equivalence region

Re-running Q-02 at adequate n is the outstanding item, and it must not be
another "is it different from 1.0?" test. **Pre-register what magnitude
would make geometry scientifically important, before running:**

> Removing the learned key geometry is **important** if it increases
> restricted mean survival by ≥ X %, or moves survival at h = 32 and
> h = 128 by ≥ Y percentage points; **small** if the interval lies wholly
> inside the equivalence region; **unresolved** otherwise.

X and Y are fixed in the protocol before the run. **They are now fixed — see §8.** Three outcomes —
important, small, unresolved — and *small* and *unresolved* are different
findings, both reportable.

This exists specifically to prevent what already happened: **1.36× was
narratively promoted because it was not 1.0, despite estimator variance
large enough to produce it from nothing.**

## 5. What stays live while Q-0x is frozen

- **The exact-annihilation result.** β = 1.0 in 33 of 48 layers on 0.895 %
  of 9,437,184 head-steps. A direct count, not an estimate of a
  tail-heavy quantity. Unaffected.
- ~~**The layer ordering.** 0 > 28 > {1, 57}~~ **FALSIFIED 2026-08-20 by
  `q0x_geometry.md` §2.** The true ordering is **0 > {1 ≈ 28} > 57**: L1
  and L28 are tied (1.01×, CI [0.94, 1.08]) and L1 sits ~6× ABOVE L57, not
  beside it. What survives is only L0-highest and L57-lowest. E0a's
  "remarkably uniform" is still wrong. ~~Magnitudes are not pinned~~ — they
  are now pinned within the experiment's scope (threshold 0.5).
- **PC-1's arithmetic.** The log-versus-state size counting is arithmetic,
  not measurement.
- **The frame.** Provenance is a cost. What is frozen is the measurement
  of *how much*, not the question.

## 6. What is withdrawn pending the rebuild

- Q-02's per-layer medians as point estimates (98.5 / 2.5 / 11.0 / 1.0).
- Q-02's geometry ratios (1.94× / 1.00× / 1.36× / 3.00×).
- Q-02's `shuffled ≠ observed` claim — does not replicate at n = 48.
- E0c's synthetic magnitudes (5.4× / 10.1× / 5.8×) as predictions of
  anything real; they remain a demonstration that geometry *can* control
  the horizon **inside a cone model**.
- Q-02b's first-pass order effects at n = 12.

## 7. The methodological principle this thread produced

Worth keeping regardless of what happens to BDH or Qwen:

> **Increasing sample size is not only increasing confidence. It can
> change the phenomenon you believe exists.**

At n = 12, reversing the operator order gave 8.31×. At n = 48, 1.00×. At
n = 384, the original median was revealed as a heavy-tail draw. This is
also precisely why "we ran more seeds after an exciting result" is
dangerous when the new seeds are silently pooled into the original claim
— here the larger sample was allowed to *challenge* the earlier result
rather than being laundered into stronger evidence for it, and that is
the only reason the instability was found at all.

Companion principle already filed at
`results/p8/par_shortcut_family_defect.md` §6: finding a shortcut
falsifies a task design; failing to find one cannot certify it.

---

## 8. The equivalence region, FIXED — 2026-08-20, before any data

§4 required X and Y to be pre-registered before the geometry re-run. This
fixes them. Estimator: `p9/q0x_survival.py`, committed with this document
and validated in `results/p9/q0x_estimator_rebuild.md`.

**Primary statistic.** RMST(512) of the geometry-removed arm divided by
RMST(512) of `observed`, per layer, with a paired percentile-bootstrap
95 % interval.

| verdict | rule |
|---|---|
| **important** | the 95 % CI lies wholly **above 2.0** |
| **small** | the 95 % CI lies wholly inside **[0.80, 1.25]** |
| **unresolved** | anything else |

**Secondary.** Survival at `h = 32` and `h = 128`, in percentage points:
**important** if the CI excludes ±15 pp at either horizon; **small** if it
lies inside ±5 pp at both.

**Why 2.0 and 1.25, and not another pair of magic constants.** They are
derived from the disagreements this mechanism was invoked to explain, not
chosen for convenience. E0 overestimated the retentive layers by 4–25×;
E0a over-corrected layer 0 by ~9× in the other direction. A mechanism
proposed as *the* explanation for discrepancies of that size must itself
be worth at least a factor of 2 — below that it cannot account for any of
the competing stories, and at 1.25 or less it is not distinguishable from
the arithmetic slack between them. Both boundaries are recorded here so
that a result landing between them is reported as **unresolved**, which is
a real finding and not a failure.

~~**Sample size: n ≥ 768 per (layer, arm).**~~ **SUPERSEDED 2026-08-20.**
The figures below come from `q0x_estimator_rebuild.md` §3, whose power
table was computed at the withdrawn τ = 512 *and* under `starts =
(0,128,256)` — a geometry in which 67 % of units have windows ending
before τ = 384, precisely what §9 was written to eliminate. It is also an
**iid** derivation and so licenses nothing about a clustered design. At
τ = 384 the same rows read 85 % / 28 % / [0.51, 2.29]. Retained verbatim
below for the record only. ~~Under the null, n = 768 returns "small"
76 % of the time, n = 384 returns it 9 %, and **n = 24 (what Q-02 ran)
gives a null interval of [0.47, 2.55]**, which spans both boundaries and
therefore could not have produced an informative answer either way.~~ The
Q-02-was-uninformative conclusion survives — it holds at both τ — but the
**768 floor does not**, and no replacement floor is currently derived.

**Capture requirements.** Documents are processed separately and never
concatenated; a write that has not crossed threshold when its own document
ends is right-censored there. Units are `documents × heads × starts` and
the per-unit censoring time is recorded alongside the event indicator.

**Non-licence.** Meeting these requirements licenses *the geometry
question* only. Q-03, Q-04 and Q-05 stay frozen, and each needs its own
effect-derived n before it runs.

---

## 9. Amendment to §8 — RMST horizon 512 -> 384. BEFORE ANY DATA.

*2026-08-20, written while building the capture, before a single stream
was taken. No data has been seen.*

§8 fixed RMST(**512**) as the primary statistic. **That was not
achievable by construction and I should have checked the capture geometry
before writing it.** Documents are 512 tokens, so a write at position `s`
can be observed transporting at most `511 - s` steps; no unit can ever
provide evidence at 512. RMST(512) would have been reported with the
estimator's `extrapolated` flag set on every layer — i.e. the primary
decision statistic would have been partly assumption.

**Corrected: the primary statistic is RMST(384).** Start positions are
`{8, 16, 32, 64}`, giving per-unit windows of 503 / 495 / 479 / 447, so
**384 lies inside every unit's observation window** and the statistic is
fully supported by evidence for every unit in every arm.

**This does not move the goalposts.** The decision thresholds are
unchanged — *important* is still a 95 % CI wholly above **2.0**, *small*
still wholly inside **[0.80, 1.25]** — and they are **ratios**, which are
invariant to the choice of horizon. Shortening τ changes the scale of the
statistic, not the bar it must clear. The pre-registered survival horizons
{2, 8, 32, 128, 256} are all inside 447 and are unchanged.

**Why not position 0.** Starting at 0 would give a 511-token window and
make RMST(512) honest, but the first token of a document is atypical —
no left context, BOS-adjacent — and one unrepresentative position is a
worse defect than a shorter horizon.

**Corpus depth is disclosed as the binding constraint.** wikitext-2-raw
contains exactly **35 documents** that tokenise to >= 512 tokens; that is
the whole corpus, not a sample of it. Units are
`documents x heads x starts` = 35 x 48 x 4 = **6720 per (layer, arm)**,
comfortably past the n >= 768 floor — **but the 6720 are not independent**,
because units sharing a document share its content. The **primary
interval is therefore a cluster bootstrap resampling whole documents**
(35 clusters), with the naive per-unit interval reported alongside so the
design effect is visible rather than assumed away. If the cluster interval
is too wide to decide, the verdict is **unresolved** and the finding is
that corpus depth, not compute, is the next constraint — which is
reportable, and feeds Q-04.

---

## 10. Chronology of the §9 amendment — where the evidence actually lives

Filed because a reviewer will ask, and because **git does not answer it**.

The §9 amendment (RMST 512 → 384) and the results it governs landed in the
**same commit**, `71a4411`. Git therefore cannot establish that the
amendment preceded the data. It did, and the auditable evidence is the
session transcript:

| event | timestamp (UTC) |
|---|---|
| §8 equivalence region committed | 2026-08-20 10:03:18 |
| **§9 horizon amendment appended** | **2026-08-20 10:57:47** |
| capture script written | 2026-08-20 10:58:27 |
| **capture launched on GPU** | **2026-08-20 10:58:44** |
| measurement run | 2026-08-20 11:01:16 |

Transcript:
`~/.claude/projects/-data-repos-bdh-attention/4b663d6d-7d72-459c-8fc7-74b5e870cf8d.jsonl`.
The margin is **57 seconds**, in-session — the amendment was written while
building the capture, on noticing that a 512-token document cannot supply
evidence at 512.

**The process failure is real even though the ordering is clean:** a
pre-registration amendment must be committed *before* the run it governs,
not bundled with its results. Standing rule from here.

---

## 11. Correction to §9 — "the whole corpus" is the whole TRAIN SPLIT

*Appended 2026-08-20. Append-only: §9's text is left exactly as written.*

§9 states "wikitext-2-raw contains exactly **35 documents** that tokenise to
>= 512 tokens; that is the whole corpus, not a sample." **That is the whole
`train` split.** wikitext-2-raw-v1 also ships `validation` and `test`.
Verified with the same selection rule and the same tokeniser:

| split | rows | documents >= 512 tokens | distinct articles |
|---|---:|---:|---:|
| train | 36,718 | 35 | 33 |
| validation | 3,760 | **0** | 0 |
| test | 4,358 | **2** | 2 |
| **total** | | **37** | **35** |

So the corpus ceiling is **37 documents / 35 articles**, not 35 / 33. The
shipped measurement uses the train split only and is therefore **93 % of the
available clusters**, not 100 %. The exhaustion language in §9 is corrected
here; the practical effect on the reported intervals is a 6 % increase in
cluster count that has **not** been taken, and taking it would mix splits —
harmless for a non-training measurement, but a deliberate choice that would
need registering rather than drifting into.

---

## 12. PRE-REGISTRATION — the gate/geometry decomposition, γ(h)

*Appended 2026-08-20, committed ALONE and BEFORE the measurement runs.
§10 records why: the §9 amendment and its results landed in one commit,
making the ordering provable only from a transcript. This one is separable
in git by construction.*

### Why a new estimand rather than another ratio

§6 established that the geometry intervention changes the **shape** of the
survival distribution, and §12 of the results doc shows two pre-registered
endpoints disagreeing at layer 0 as a consequence. A scalar contrast
cannot test shape-versus-scale: for any shape alternative there exists a
scale alternative with the same ratio, so **power equals size**. The
committed artifact already contains the counterexample — L0 ratio 1.99×
with a quantile-ratio profile *falling* 4.63 → 1.69, L1 ratio 2.00× with a
profile *rising* 1.00 → 2.69.

This estimand needs **no counterfactual arm, no threshold, and no scalar
multiplier assumption**, because the decomposition is algebraic.

### The algebra, verified on the real streams before pre-registering it

With `û` the unit direction, `ρ = ‖û − β(k·û)k‖`:

    log(‖u_h‖/‖u_0‖) = A(h) + B(h),   A(h) = Σ log g,  B(h) = Σ log ρ

Measured on `results/p9/q0x_streams.pt`, all four layers:

| claim | measured |
|---|---|
| `A + B` equals the log ratio | max error **4.1e-12** |
| `B` is independent of `g` | max difference **0.00e+00** (exact — `g` cancels in the direction update) |
| `β, g ∈ (0,1]` | true on every layer ⇒ both terms non-positive ⇒ **γ ∈ [0,1]** |
| missingness at every horizon | **0.00000** |

### Estimand

Per unit `i = (article, head, start)` and horizon `h`:

    γ_i(h) = A_i(h) / (A_i(h) + B_i(h))        the GATE SHARE of log-decay

**Primary:** the function `h ↦ E[γ(h)]` on the already-frozen horizons
`h ∈ {2, 8, 32, 128, 256}`, per layer. **Secondary scalar:** the tilt
`Γ = γ(256) − γ(2)`.

**Time-indexed, not depth-indexed.** γ at fixed decay depth is
survivorship-contaminated — 54 / 28 / 58 / 31 % of units on L0/L1/L28/L57
never reach depth 8 inside their own window, and the unreachable ones are
exactly the long-lived units the hypothesis is about. γ(h) has zero
missingness because 256 < the 447-step minimum window.

### Decision rule

Per layer, **no pooling across layers** (4 of 64, non-randomly chosen).
Intervals: 95 % percentile **cluster bootstrap over the 33 articles**,
B = 4000, seed fixed in this commit at 20260820.

**Bar 1 — dominance — is DERIVED, not chosen.** The decomposition is
exactly additive with both terms non-positive, so γ ∈ [0,1] and **0.5 is
the unique equal-contribution point.** "Dominates" has no other referent.

**Verdicts, evaluated in this order:**

| verdict | condition |
|---|---|
| **reconciled (depth-swap)** | CI[γ(2)] wholly **below** 0.5 **and** CI[γ(256)] wholly **above** 0.5 |
| **gate-dominant throughout** | CI[γ(h)] wholly above 0.5 at every h — E0 right, E0a wrong |
| **geometry-dominant throughout** | CI[γ(h)] wholly below 0.5 at every h — E0a right, E0 wrong |
| **graded, no swap** | CI[Γ] excludes 0 but 0.5 is never crossed — shape change real, reconciliation false |
| **uniform** | CI[Γ] wholly inside ±0.05 — a real finding; §3's threshold instability would then need another explanation |
| **unresolved** | anything else |

**Bar 3 — Γ_small = 0.05 share points** — the **larger** of two independent
derivations, both recorded so neither can be quietly swapped:

1. *Scientific floor.* §3 shows the geometry-removal effect moving
   1.21× → 3.35× on L0 across thresholds 0.25 → 0.75 — a 2.8× change in
   mechanism mix. A 5-point tilt is at most a ~10 % relative change and
   cannot produce that; below 0.05 the reconciliation hypothesis is dead
   regardless of significance.
2. *Attainability floor.* A bar below the achievable precision would make
   `uniform` unreachable and silently collapse six verdicts into five.

0.05 exceeds the attainability floor, so the scientific floor binds and
`uniform` is reachable.

### Reproduction obligations, passed before any verdict is read

- **R1** the log-domain integrator reproduces `transport()` crossing times
  exactly (already verified: 0 disagreements / 80,640 comparisons).
- **R2** it reproduces the published RMST(384): 60.86 / 39.40 / 39.15 / 6.57.
- **R3** the artifact carries `protocol_sha`, seed, B, and the article map.
- **R4** every number quoted in the write-up resolves to an artifact key
  (`q0x_lint` L5).

### Non-licences

γ(h) describes how accumulated log-decay divides between two exactly
orthogonal mechanisms. It is **not** an information horizon, **not** a
behavioural claim, and **not** a statement about what the model retrieves.
Four layers of 64, one corpus, one checkpoint. Intervals are calibrated at
~91–95 % (§11 of the results doc), not 95 %.

---

## Amendment 9 — coverage restated (append-only; §11 text above is NOT edited)

*Added 2026-08-21. The line above reads "Intervals are calibrated at ~91–95 %
(§11 of the results doc), not 95 %." That understates the deficit in one
direction that matters.*

**The eight measured cells are 90.667 / 91.667 / 92.333 / 92.333 / 93.333 /
94.000 / 94.333 / 94.667 % (`q0x_coverage.json`). EVERY cell is below the
nominal 95 %.** Writing the range as "~91–95 %" rounds the ceiling up to
exactly nominal and so reads as though the range straddles it. It does not.
The correct statement is **90.7–94.7 %, all below nominal**.

No analytical correction is applied and none is claimed. This amendment
changes the *wording of a scope statement*, not any pre-registered constant,
threshold, endpoint or decision rule. The prior text is retained above
verbatim per E5, which this document has already violated once (`81e5cf1`
rewrote §5 in place; `22853cb` deleted clauses) and will not violate again.

---

## Amendment 10 — the null interval quoted in §8 is at the withdrawn tau (append-only)

*Added 2026-08-21.* The line above reads "gives a null interval of
**[0.47, 2.55]**". That value was computed at **tau = 512**, which §9 withdrew.
At the live **tau = 384** the null interval at n = 24 is **[0.51, 2.29]**.

The conclusion is unchanged and unchanged in kind — either interval is wider
than the entire decision space, so no outcome of Q-02 could have been
informative. Only the number is stale. Original text retained verbatim per E5.

---

## Amendment 11 — the exact-annihilation figure welded two thresholds (append-only)

*Added 2026-08-21.* §5 above reads "β = 1.0 in 33 of 48 layers on 0.895 % of
head-steps". That sentence attaches the **β > 0.99** fraction to the
**β = 1.0** claim. They are different measurements of different quantities,
and `e0_provenance.md` §88–89 originally stated them separately and correctly.

Re-derived by direct count on the corrected 35-document capture
(`q0x_annihilation.json`, 41,287,680 head-steps):

- **β exactly 1.0: 39 of 48 layers, 0.0869 % of head-steps.**
- **β > 0.99: 48 of 48 layers, 0.886 % of head-steps.**

The exact-annihilation *rate* was therefore overstated **10.2×**, and the
layer count understated — 33 of 48 came from an 8-document sample, and
presence/absence over layers is corpus-size sensitive in a way the frequency
is not (0.895 % → 0.886 % is stable).

The qualitative claim is unchanged: exact rank-1 annihilation is reachable,
on more layers than reported. Original text retained verbatim per E5.
