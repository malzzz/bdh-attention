# γ(h) — E0 and E0a were measuring different parts of the same curve

**Pre-registered verdict (`q0x_freeze_and_protocol.md` §12, committed alone
at `8515928` before this ran): dominance SWAPS with horizon on three of
four layers.** Geometry does the early work; the gate does the late work.

| layer | γ(2) | γ(8) | γ(32) | γ(128) | γ(256) | tilt Γ | **verdict** |
|---|---:|---:|---:|---:|---:|---|---|
| 0 | 0.400 | 0.407 | 0.446 | 0.497 | 0.524 | +0.125 [+0.109, +0.141] | **reconciled (depth-swap)** |
| 1 | 0.673 | 0.681 | 0.716 | 0.754 | 0.773 | +0.100 [+0.088, +0.111] | **gate-dominant throughout** |
| 28 | 0.342 | 0.394 | 0.487 | 0.569 | 0.609 | +0.267 [+0.246, +0.287] | **reconciled (depth-swap)** |
| 57 | 0.269 | 0.420 | 0.573 | 0.671 | 0.708 | +0.440 [+0.425, +0.454] | **reconciled (depth-swap)** |

γ is the **gate share** of cumulative log-decay. 0.5 is not a chosen bar:
both terms are non-positive, so γ ∈ [0,1] and 0.5 is the unique
equal-contribution point.

---

## 1. What it settles

**E0 and E0a were both right, about different regions.** E0 looked at the
decay gate and said *there is the memory timescale*. E0a showed the
projector mattered enormously and E0's numbers were wrong. Then Q-02 found
E0a had over-corrected. The decomposition ends the argument without
adjudicating it: on layers 0, 28 and 57 **geometry dominates the first few
tokens and the gate dominates the tail**, and the crossover is inside the
observation window. Neither account was wrong; each described one side of
a crossing.

**It explains the threshold instability mechanically.** §3 of the geometry
document found the isotropic ratio moving 1.21× → 3.35× on L0 as the
threshold went 0.25 → 0.75, and could only offer that pattern as a
hypothesis. It follows directly: a **strict** threshold (0.25) measures
deep decay, which the gate dominates, so removing geometry changes little;
a **lenient** threshold (0.75) measures the first rapid loss, which
geometry dominates, so removing it changes a great deal. The monotone
dependence of the ratio on the threshold is what a crossover looks like
through a scalar summary.

**And it explains layer 1's immovable median.** L1 is the one layer that is
**gate-dominant throughout** — γ never drops below 0.673. Its median
half-life is 2 tokens in all five arms of the geometry experiment, which
looked anomalous. It is not: on L1 the gate does the early work, so
intervening on key geometry cannot move the early quantiles. The tail still
moves (p90 127 → 342) because geometry's share rises with horizon even
where it never dominates.

**Depth ordering.** The tilt grows monotonically with depth —
+0.125 / +0.267 / +0.440 on L0 / L28 / L57 — so the deeper the layer, the
more sharply the mechanism hands over from geometry to gate. L1 is the
exception in level, not in direction.

## 2. Why this estimand and not another ratio

A scalar contrast cannot distinguish shape change from scale change: for
any shape alternative there is a scale alternative with the same ratio, so
power equals size. The committed artifact holds the counterexample — L0 at
1.99× with a quantile-ratio profile *falling* 4.63 → 1.69, L1 at 2.00×
with one *rising* 1.00 → 2.69, two nearly identical ratios over opposite
distributional behaviour.

γ(h) needs **no counterfactual arm, no threshold, and no scalar-multiplier
assumption**, because `log(‖u_h‖/‖u_0‖) = A(h) + B(h)` is an identity, not
a model. Verified before pre-registration: the identity holds to 4.1e-12,
and `B` is independent of `g` to **0.00e+00** — exactly, because `g`
cancels in the direction update.

**It also required no GPU.** The capture stores `(k, β, g)` per document,
which is the complete state of the recurrence, so the decomposition was
already inside data taken days ago.

## 3. Scope and non-licences

- **Descriptive of the operator, not of behaviour.** γ divides accumulated
  log-decay between two exactly orthogonal mechanisms. It is **not** an
  information horizon, **not** a retrieval claim, and says nothing about
  what the model can use.
- **Four layers of 64**, chosen non-randomly to span the retention range.
  The depth ordering is suggestive and rests on three deep-ish points.
- **One corpus, one length, one checkpoint**, 33 article clusters.
- Intervals are cluster-bootstrap percentile intervals; the companion
  calibration (`q0x_coverage.md` / geometry §11) measured **~91–95 %**
  coverage for the ratio statistic on this design, not 95 %. No analytical
  correction is applied and none is claimed. γ's own coverage has **not**
  been separately calibrated — obligation C1 is discharged for the ratio
  procedure only.
- `reconciled (depth-swap)` is a statement about **where the crossover
  falls inside a 447-step window**, not that one mechanism is generally
  more important than the other.
