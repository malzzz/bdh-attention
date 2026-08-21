# Pre-registration — is the not-observed-to-cross group a tail or a regime?

**Committed ALONE and BEFORE the run.** CPU replay of `q0x_streams48.pt`. No
GPU, no new capture, no counterfactual arm, no threshold.

## 1. The question

`q0x_crossover.md` found that the per-unit crossing horizon has median **2
tokens**, while a **median 26 %** of units (worst layer 47 %) are **not
observed to cross within h ≤ 256**. If that group is the tail of one
continuous distribution, "the timescale" is a poorly-estimated but coherent
quantity. If it is a separate regime, then E0 / E0a / E0c were not merely
using bad estimators — they were averaging over qualitatively different
mechanisms, and no single timescale exists to estimate.

**This pass characterises. It does not fit a mixture and does not name a
subpopulation.** Bimodality must earn that word.

## 2. Primary object — the crossing hazard, as a curve

For each layer, over the dense grid of `q0x_crossover.py`:

    at_risk(h)  = units with γ_unit(h') < 0.5 for all h' < h
    cross(h)    = units whose first γ_unit ≥ 0.5 occurs at h
    λ(h)        = cross(h) / at_risk(h)

**λ(h) is reported as a curve, per layer and pooled. No scalar summary of it
is the result.** Also reported: the Kaplan-Meier curve of not-yet-crossed
fraction, and the at-risk census at every grid point.

## 3. The pre-registered discriminator, fixed before looking

> **Tail:** λ(h) remains bounded away from 0 across the grid — units keep
> crossing at a non-vanishing rate, and the uncrossed group is simply what
> has not crossed *yet*.
>
> **Regime:** λ(h) decays toward 0 while a substantial fraction remains at
> risk — the units that were going to cross have crossed, and the remainder
> are not on the same clock.

Operationalised, fixed now: compare **λ over the last quartile of the grid
(h ∈ [64, 256])** against **λ over h ∈ [8, 32]**. Report the ratio and a
cluster-bootstrap CI over the 33 articles.

- ratio CI wholly **below 0.1** → consistent with a **regime**
- ratio CI wholly **above 0.5** → consistent with a **tail**
- anything else → **unresolved**, reported as such

This is deliberately a three-way rule with a wide dead zone. An unresolved
verdict is the expected outcome if the data are genuinely ambiguous, and it
will be reported rather than resolved by choosing a different window.

## 4. Stability (prereg, not exploratory)

The not-observed-to-cross fraction is computed **per article cluster**. If it
varies wildly across the 33 clusters, the pooled figure is a corpus artifact
and the §3 verdict is reported as corpus-dependent. Reported as the
across-cluster IQR, always, whatever it shows.

## 5. Registered descriptive signatures — descriptive only

For the crossed and not-observed-to-cross groups, we report the distributions
of `γ(256)`, mean `β`, and mean `g` per unit. **These are descriptions, not
tests, and no claim of mechanism is licensed by them in this pass.** They
exist so that a later, separately pre-registered experiment has candidate
signatures to test rather than inventing them after seeing the split.

## 6. What would make this uninformative

- The at-risk census falls so low by h = 64 that λ in the late window is
  estimated on a handful of units → reported as underpowered, no verdict.
- The verdict flips between the pooled and per-layer analyses → reported as
  heterogeneous across layers, with no pooled claim.

## 7. Non-licences, stated in advance

- **No mixture model is fitted in this pass.** Not a two-component
  Gaussian, not an EM fit, not a cluster assignment.
- **The word "subpopulation" is not used in the results document** unless
  §3 returns `regime` and §4 shows cross-cluster stability.
- "Never crosses" is not used at all. The measured horizon is `h ≤ 256`, a
  property of the capture, not of the mechanism.

## 8. Scope

One checkpoint, one corpus, one sequence length, 33 article clusters. γ's
interval coverage is measured at 90.7–94.7 %, every cell below nominal;
these intervals inherit that, uncorrected.

---

## Amendment 1 — the window statistic, disambiguated BEFORE the run (append-only)

*Added 2026-08-21, before any run. §1–§8 unchanged.*

§3 says "λ over h ∈ [64,256]" without saying whether that means pooled
events / pooled at-risk, or the mean of the per-grid-point hazards. Those are
different numbers and the choice must not be made by implementation after
looking. Fixing it now.

### A1.1 The grid is not uniform, and that is decisive

`GRID` is every integer 1–64, then 72, 80, 96, 112, 128, 160, 192, 224, 256.
Interval width is **1 token** throughout the early window `[8,32]` and **8–32
tokens** through the late window `[64,256]`. A unit recorded as first crossing
at `h = 72` crossed somewhere in `(64, 72]`.

**A per-grid-point hazard would therefore count a 32-token bin as one
"opportunity," identical to a 1-token bin — inflating the late-window hazard
by up to 32× and biasing the verdict toward `tail`.** The bias runs against
the more interesting hypothesis, which is not a defence; it is a reason to fix
it before seeing the number.

### A1.2 The registered statistic: per-token incidence rate

For a window `W`:

    events(W)      = # units whose FIRST crossing grid point lies in W
    exposure(W)    = Σ over grid intervals (h_{j-1}, h_j] in W of
                       at_risk(h_j) × (h_j − h_{j-1})
    λ(W)           = events(W) / exposure(W)          [per token at risk]

`at_risk(h_j)` is the count of units **not yet crossed immediately before
`h_j`** — the actual at-risk set, never the original population. With ~26 %
of units uncrossed at the end of the grid, that distinction is the whole
measurement.

**The reported statistic is `λ([64,256]) / λ([8,32])`**, bin-width invariant
by construction, cluster-bootstrapped over the 33 article clusters —
resampling clusters, carrying all constituent units, recomputing the complete
statistic in each replicate. The §3 verdict bands (< 0.1 regime, > 0.5 tail,
otherwise unresolved) are unchanged and apply to this ratio.

The transition region `h ∈ (32, 64)` remains excluded, as registered — it is
not asked to vote on either hypothesis.
