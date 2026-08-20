# Q-0x estimator rebuilt

> **⚠ SUPERSEDED IN PART, 2026-08-20. The original title claimed "the
> sample size the geometry re-run actually needs is 768 per arm" —
> WITHDRAWN.** This document was never patched by the 81e5cf1 orphan
> sweep, and three defects run through it. (1) Its §3 power table was
> computed at **τ = 512**, the horizon protocol §9 withdrew, and every row
> shifts at τ = 384 (n=768: 76 % -> 85 %; n=384: 9 % -> 28 %; the n=24 null
> interval [0.47, 2.55] -> [0.51, 2.29]). (2) It was simulated under
> `starts = (0,128,256), cap = 480`, giving windows 480/383/255 — so **67 %
> of simulated units have a window ending BEFORE τ = 384**, precisely the
> censoring geometry §9 was written to eliminate; the real experiment uses
> starts {8,16,32,64} with a 447 minimum. (3) The sampling unit is the iid
> observation, not the document, so it licenses nothing about a clustered
> design. **Every "RMST(512)" and "n ≥ 768" statement below is superseded**;
> the live figures quoted from it in `q0x_freeze_and_protocol.md` §8 are
> superseded with it. Retained unedited as instrument-development history.

**The freeze's unblocking condition is met: `p9/q0x_survival.py` exists,
is validated against known ground truth, and is committed before any data
is taken with it.**

Three things came out of building it, and the third changes the plan:

1. **The old estimator's defect is narrower than I first described it, and
   worse where it lands.** The naive median is *unbiased* until censoring
   passes 50 %; it is the **mean** that is destroyed, and Q-02 §4 quoted
   mean ratios.
2. **Kaplan-Meier recovers the truth where the old rule loses 43 % of the
   effect — and reports the wrong answer tightly.** Under heavy censoring,
   a true 3.00× separation is estimated by KM at 3.00 ± 0.15 and by the
   old rule at **1.70 ± 0.06**. Precise, confident, wrong.
3. **The geometry re-run needs n ≈ 768 per arm to be able to conclude
   anything except "unresolved".** The withdrawn "n ≥ 300" rule would have
   bought a run that could not return its own primary finding.

No GPU. No new data. Runner `p9/q0x_survival.py --validate`.

---

## 1. The defect, restated correctly

`q02b_order_sensitivity.py:151`

```python
vals.append(hl if hl is not None else n)
```

A write whose transported contribution never crosses the threshold inside
its window is right-censored at `n`; this enters it as an *observed event*
at `n`. My first description of the consequence — "every quantile is
pulled down" — was **too strong**, and the validation is what corrected
it. Where it actually bites:

| statistic | light censoring (6 %/20 %) | heavy censoring (29 %/55 %) |
|---|---|---|
| true ratio | 3.00× | 3.00× |
| **KM median** | 2.98 ± 0.15 | **3.00 ± 0.15** |
| **naive median** | 2.98 ± 0.15 | **1.70 ± 0.06** |
| true mean ratio | 2.09× | 1.54× |
| **RMST(512)** | 2.09 ± 0.07 | 1.54 ± 0.03 |
| **naive mean** | 1.97 ± 0.06 | 1.46 ± 0.03 |

*(200 replicates, n = 3000 per arm, scored against a 2 M-draw population
reference.)*

**The median is genuinely fine under light censoring.** That is not an
excuse — it is the explanation for how the defect survived four
experiments unnoticed. It only breaks once censoring exceeds 50 %, which
is exactly the long-horizon arms: `whitened`, `isotropic`, layer 0.

**The mean is capped by the measurement geometry**, because every censored
unit contributes its window instead of its true larger value. Both arms
are capped by the *same* window, so the ratio is compressed toward 1.0.
Q-02 §4's "layer 57 mean ratio 12.6×" is a statistic of this kind.

A second, smaller bug: the censoring rate the old code reported,
`sum(1 for v in vals if v >= cap - 1)`, misses every unit censored at a
short window — an observation censored at n = 255 (start 256, T = 512) is
not ≥ 479, so it was counted as an event. **The reported censoring rates
were themselves too low**, which is why the problem looked smaller than it
was.

## 2. What replaces it

Kaplan-Meier, with censoring declared rather than imputed. Quantiles come
off the KM curve; a quantile the curve never reaches is reported
**INESTIMABLE**, never filled in. Intervals are distribution-free
percentile bootstrap, **paired** across arms because the counterfactual
geometries are replayed on the same captured writes. RMST is the summary
that survives censoring where a bare mean does not, and it **refuses to
extrapolate** past the last observation.

Validation (`--validate`):

- **Unbiasedness.** KM recovers the true median at every horizon tested,
  including 28.8 % censoring.
- **Coverage** of the *population* parameter, 400 replicates at n = 192:
  median 96.5 % / 96.0 %, RMST 96.0 % / 94.2 % against nominal 95 %.
  *The short-horizon RMST covers at 88.2 %* — under-covering, caused by
  discreteness when event times are single-digit integers. **Disclosed,
  not smoothed:** for arms with horizons of a few tokens the RMST interval
  is optimistic and should not be read as exact.
- **Refusal.** At a 400-token horizon under a 255–480 token window, p75 is
  correctly reported inestimable; the old rule would have claimed a median
  of 255 against a true 434 — a number manufactured entirely by the
  window.

An earlier version of this validation reported 100 % coverage everywhere,
which was a bug in the *check*: it scored the interval against the median
of the same sample rather than the population parameter, and separately
compared a KM quantile (smallest `t` with `S(t) ≤ 0.5`) against
`np.median` (which interpolates). Both are fixed; the population reference
now uses the survival definition.

## 3. The sample size, derived rather than asserted

Protocol §1 says uncertainty must be small **relative to the effect the
experiment must distinguish**. For the geometry re-run the decision
statistic is the RMST(512) ratio, and the binding requirement is not
"can we detect a difference" but **"can we conclude equivalence when there
isn't one"** — the failure mode that let 1.36× be promoted.

Simulated under the null (both arms identical, medium horizon), 120
replicates:

| n / arm | median ratio CI | half-width | **can return "small"** |
|---:|---|---:|---:|
| 24 | [0.47, 2.55] | 1.018 | 0 % |
| 48 | [0.55, 1.77] | 0.606 | 0 % |
| 96 | [0.65, 1.48] | 0.423 | 0 % |
| 192 | [0.74, 1.33] | 0.299 | 0 % |
| 384 | [0.81, 1.23] | 0.211 | 9 % |
| **768** | [0.87, 1.18] | 0.150 | **76 %** |
| 1536 | [0.90, 1.11] | 0.105 | 99 % |
| 3072 | [0.93, 1.08] | 0.074 | 100 % |

**Q-02 ran at n = 24.** At that size the null interval is [0.47, 2.55] —
it contains both the equivalence region and the importance threshold, so
*no outcome of that experiment could have been informative*, in either
direction. The reported 1.94× / 1.00× / 1.36× / 3.00× all sit inside a
band that pure noise produces.

And **"n ≥ 300", the rule this protocol withdrew, would have delivered
about 5 % power to return its own primary finding.** Withdrawing it was
right for a better reason than the one given at the time: it was not only
an arbitrary constant, it was an arbitrary constant that was *too small*.

## 4. Feasibility

Units are `documents × heads × start positions`. The old capture gave
6 × 4 × 1 = 24 per layer per arm. 768 needs, e.g., 8 documents × 16 heads
× 6 starts — and the capture is ~30 s of GPU. **The binding constraint was
never compute.** It was that nobody had asked what n the question needed.

## 5. Scope and non-licences

- **This validates the estimator, not any claim about Qwen.** No
  provenance measurement is unfrozen by this document. The geometry re-run
  additionally requires the pre-registered equivalence region
  (`q0x_freeze_and_protocol.md` §8) and a per-document capture with no
  concatenation.
- The ground truth is lognormal, chosen so its spread matches what q02b
  measured within a layer (p05 = 1, p95 = 258). **If the real per-write
  horizon distribution is not lognormal the power table shifts**; it is a
  design aid, not a guarantee.
- Coverage is verified at n = 192 only, and is optimistic for
  short-horizon arms (§2).
- RMST(512) is reported with an `extrapolated` flag. A flagged value is
  not reportable without saying so.
- The power table is computed under the **null**. Power to detect a true
  effect at the importance threshold is a different quantity and is not
  claimed here.
