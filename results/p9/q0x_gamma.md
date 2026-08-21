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

~~**Depth ordering.** The tilt grows monotonically with depth.~~
**WITHDRAWN — this was a 3-layer sample.** On the full 48 the tilt
quartile profile is **non-monotone** (0.270 / 0.354 / 0.336 / 0.357) and
Spearman(tilt, depth) is **not significant** (+0.268, perm-p = 0.067).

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
  calibration (`q0x_coverage.md` / geometry §11) measured **90.7–94.7 %**
  coverage for the ratio statistic on this design, not 95 %. No analytical
  correction is applied and none is claimed. γ's own coverage has **not**
  been separately calibrated — obligation C1 is discharged for the ratio
  procedure only.
- `reconciled (depth-swap)` is a statement about **where the crossover
  falls inside a 447-step window**, not that one mechanism is generally
  more important than the other.

---

## 4. Full frame — all 48 GDN layers

The four-layer sampling frame was the largest standing scope limit and the
only one compute could fix. It cost **94 seconds of GPU**: all 48 GDN
layers (every index not ≡ 3 mod 4; the other 16 are full-attention),
20 GiB, `results/p9/q0x_streams48.pt`.

**The pre-registered rule, applied unchanged to all 48 layers:**

| verdict | layers |
|---|---:|
| **reconciled (depth-swap)** | **41 / 48** |
| gate-dominant throughout | 4 / 48 — layers **1, 2, 4, 5** |
| graded, no swap | 3 / 48 — layers 13, 45, 46 |
| geometry-dominant throughout | **0** |
| unresolved | **0** |

**Three things this establishes.**

**The four-layer sample was representative.** L0, L1, L28 and L57 reproduce
to every printed digit — γ(2) 0.400 / 0.673 / 0.342 / 0.269 and γ(256)
0.524 / 0.773 / 0.609 / 0.708, identical to the four-layer run. Those
layers were chosen in Q-02 to span the retention range, so they *could*
have been unrepresentative. They were not.

**The handover is universal.** The tilt Γ is **positive on all 48 layers**
(min +0.100, median +0.336, max +0.501). Every GDN layer in this model
hands over from geometry-dominated early decay to gate-dominated late
decay. No layer is geometry-dominant throughout, and **no layer came back
`unresolved`** — the rule decided everywhere.

**The exceptions are four layers, and they are not a second finding.**
The gate-dominant-throughout layers are **1, 2, 4, 5** — inside the first
two macroblocks, though layers **0 and 6** sit there too and are *not*
gate-dominant, so "shallowest" is wrong.

~~γ(2) falls with depth (0.488 vs 0.356).~~ **WITHDRAWN as an independent
result.** That contrast quotes only the first and last quartile; the full
profile is **0.488 / 0.350 / 0.396 / 0.356**, a step rather than a slope,
and half-vs-half gives **0.043** against the 0.132 implied. It is also
**near-circular**: `gate-dominant throughout` *requires* γ(2)'s CI lower
bound > 0.5, and those four layers are the only four in the model with
γ(2) > 0.5 at all. Excluding them the trend vanishes (Spearman **−0.109,
perm-p = 0.48**). Layer 1's immovable median is explained by its own
gate-dominance, **not** by a gradient.

**Scope, unchanged.** One corpus, one checkpoint, 33 article clusters,
τ = 0.5 nowhere involved (γ needs no threshold). γ's own interval coverage
is still **uncalibrated** — C1 is discharged for the ratio procedure only,
and that procedure under-covers, so these intervals are likely optimistic
too. The layer-count limitation is now gone; the corpus one is not.

## 5. γ's own interval coverage — measured, and the verdicts survive it

C1 was discharged for the ratio procedure only, and I flagged that γ's
intervals were likely optimistic too. **They are.** Same design as the
ratio calibration — the 33 observed articles are the population, θ is the
full-sample mean γ(h), a study is 33 articles drawn with replacement, 200
studies × 300 inner replicates:

| layer | h | θ | coverage |
|---|---:|---:|---:|
| 0 | 2 | 0.400 | **90.5 %** |
| 0 | 256 | 0.524 | **92.0 %** |
| 57 | 2 | 0.269 | 95.0 % |
| 57 | 256 | 0.708 | **89.5 %** |

Nominal is 95 %; Monte-Carlo SE is 1.54 pp, so 89.5 % is 3.6 SE low. **γ's
intervals should be read as ~90–95 %**, the same regime as the ratio
procedure. No analytical correction is applied.

**Does it threaten the verdicts?** Six of the 41 depth-swap layers have
under 0.05 of slack on one side of the 0.5 crossing — tightest are **L49**
(0.008) and **L0** (0.017), and L0 is the headline layer. Inflating every
CI half-width to compensate:

| inflation | depth-swap verdicts that fail |
|---|---|
| ×1.12 *(the realistic correction for 92 % → 95 %)* | **0 of 41** |
| ×1.20 | **0 of 41** |
| ×1.40 *(deliberately harsh)* | 1 — layer 49 only |

L0's crossing rests on γ(256)'s lower bound exceeding 0.5 by **0.0168**
against a half-width of 0.0077, so it survives even a doubling. **The
coverage deficit is real and is now stated; it does not reach the
conclusion.**
