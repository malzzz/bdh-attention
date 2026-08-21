# The crossing hazard collapses on every layer — and that is not evidence of two populations

**Pre-registered** at `results/p9/prereg_crossing_population.md` (+ Amendment 1),
committed alone before the run. CPU replay of `q0x_streams48.pt`.

## 1. Primary verdict (prereg §3)

Per-token incidence rate, at-risk set recomputed at every grid point, ratio of
`λ[64,256]` to `λ[8,32]`, cluster-bootstrapped over 33 articles.

| | |
|---|---|
| pooled ratio | **0.0827**, CI [0.0750, 0.0915] → **`regime`** |
| early hazard | 1.36e-02 per token at risk |
| late hazard | 1.13e-03 per token at risk |
| per-layer verdicts | **22 `regime`, 26 `unresolved`, 0 `tail`** |
| per-layer drop | median **11.5×**, range 4.7×–32.1× |
| **highest CI upper bound, all 48** | **0.2489** (tail bar is 0.50) |

**The finding that does not depend on where the bar sits: no layer is
consistent with `tail`.** Nothing in the frame comes within half the distance
to 0.50 under either estimator.

Stated most legibly, pooled survival: **S(8) = 0.455, S(32) = 0.338,
S(64) = 0.302, S(256) = 0.244.** Between h = 64 and h = 256 — 192 tokens,
three times the entire preceding span — only **5.8 pp** more of the population
crosses.

**Prereg §4 stability passes:** censored fraction varies across the 33 article
clusters with IQR **0.042**, range [0.21, 0.29]. Not a corpus artifact.
**§6 power:** late-window events median 374, min 89. Not underpowered.

## 2. Representation-invariance audit — non-decision-bearing

The primary statistic needs an implicit choice about *where inside a bin* an
interval-censored crossing occurred: left-edge at-risk gives a unit crossing in
(64,72] the full 8 tokens of exposure, right-edge gives it none. Early bins are
1 token wide so this is negligible there; late bins are 8–32.

**The smoke test had already been seen when this was raised**, so the primary
was frozen and this was added as an audit that cannot change a verdict.

| audit | pooled | verdict |
|---|---:|---|
| edge bracket, left → right | 0.0827 → 0.0837, **spread 0.0009 (1 %)** | — |
| endpoint cumulative hazard | **0.0893**, CI [0.0810, 0.0989] | `regime` |

`λ[a,b] = −(log S(b) − log S(a))/(b−a)` uses survival only at the fixed window
boundaries and is identical whether the grid sampled every token, every eight,
or only at 8/32/64/256 — no within-bin event placement is imagined. It was
proposed in discussion **before** the smoke test and deliberately **not**
adopted into the pre-registration.

**Per-layer verdict agreement: 46 of 48.** The two are **L9** (primary
`regime` 0.0863 [0.0743, 0.0999]; endpoint `unresolved` 0.0939 [0.0800,
0.1084]) and **L40** (primary `regime` 0.0732 [0.0568, 0.0930]; endpoint
`unresolved` 0.0802 [0.0614, 0.1034]). Both are boundary cases and **both fail
in the same direction**, fully accounted for by the systematic ~8 % offset —
nothing idiosyncratic. Recorded by name so a later methodological audit does
not have to re-derive them.

**Zero layers reach `tail` under either estimator** (highest endpoint CI upper bound 0.2745). The result is
representation-invariant, and the primary is mildly *conservative* — the
endpoint statistic runs ~8 % higher, in the direction predicted.

## 3. What this licenses

> **Conditional crossing incidence declines sharply with horizon: pooled
> late/early hazard ratio 0.0827 [0.0750, 0.0915], with per-layer declines of
> 4.7×–32×. The result is robust to interval-censoring and to an endpoint-based
> estimator. This is strongly inconsistent with a homogeneous memoryless
> constant-hazard crossing process. It does not distinguish continuous
> heterogeneity/frailty, a heavy-tailed crossing-time distribution, or a
> structurally distinct persistent class.**

That is the whole claim. Four temptations are refused explicitly.

**"Units that were going to cross have crossed by ~token 32" — not licensed.**
It smuggles in a fixed population with a deadline. The measurement observes a
declining conditional incidence; it does not identify units with a
predetermined fate.

**"The timescale was never one quantity" — not licensed.** That asserts
non-existence from a hazard shape. What is shown is that a homogeneous
constant-hazard process fits the observed population badly.

**"…therefore each unit has its own timescale" — not licensed either**, and
this is the mirror-image error. A heterogeneous population need not decompose
into scalar latent rates; units may have history-dependent hazard, several
characteristic scales, or state-dependent dynamics. The single *population*-
timescale question is retired. Whether the heterogeneity is usefully
represented as a *distribution* of unit-level timescales is a **new model
question**, not a consequence of this result (Amendment 2 §A2.5).

**"Single-timescale description" — avoided as a phrase.** It is broader than
"exponential": a model can have one characteristic scale and a non-constant
hazard. What is ruled out is the **homogeneous memoryless constant-hazard
process**, and the claim stops there.

**Verdict labels are operational, not ontological** (Amendment 2). Read
`22 regime / 26 unresolved / 0 tail` as **22 strong-decline / 26 unresolved /
0 weak-decline**. Under a homogeneous constant hazard the ratio would be
exactly **1.0**; the pooled estimate is 0.0827, a **12.1×** attenuation, and
no layer approaches 1. That reference is interpretive and is deliberately not
retrofitted into the decision rule.

## 4. Why "subpopulation" does not appear (prereg §7)

§7 permits the word if §3 returns `regime` **and** §4 shows cross-cluster
stability. **Both conditions are literally met. The licence is declined.**

**The decisive reason is mechanical, not procedural: a collapsing hazard falls
straight out of continuous heterogeneity.** Fast units leave the risk set
first, progressively enriching the survivors for slower ones, and a smoothly
varying frailty distribution with no distinct class produces exactly this
curve. **The statistic cannot distinguish frailty from a distinct regime**, so
no amount of agreement between estimators earns the word.

A second, weaker reason also applies: 26 of 48 layers land in the dead zone and
per-layer ratios span **6.8×** (0.031–0.213), so pooling across layers assumes
an exchangeability the data contradict. The pooled figure is a summary, not a
finding — the same defect as the 2×2's pooled `11/12 vs 1/12`.

## 5. What this makes askable

The old question — *what is the characteristic decay timescale?* — is answered
in the negative and should be retired rather than re-estimated. What replaces
it is a fork this measurement cannot resolve:

- **continuous heterogeneity** — one frailty distribution, no classes;
- **a structured persistent class** — units whose geometry term dominates for
  a mechanically distinguishable reason;
- **layer- or context-dependence** — the 6.8× spread across layers is real and
  unexplained.

Discriminating these needs a signature that is *not* derived from the crossing
time itself, pre-registered separately. The descriptive signatures registered
in §5 of the pre-registration (γ(256), mean β, mean g per group) exist to give
that experiment candidates rather than have it invent them post hoc.

## 6. Scope

One checkpoint (Qwen3.8-27B), one corpus (wikitext-2-raw-v1), one sequence
length (512), 33 article clusters, horizon h ≤ 256. Units are described as
**not observed to cross within the measured horizon**; the horizon is a
property of the capture, not of the mechanism. γ's interval coverage is
measured at 90.7–94.7 %, every cell below nominal; these intervals inherit
that, uncorrected.
