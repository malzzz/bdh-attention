# Q-0x is FROZEN. The estimator gets rebuilt before the question is asked again.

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

X and Y are fixed in the protocol before the run. Three outcomes —
important, small, unresolved — and *small* and *unresolved* are different
findings, both reportable.

This exists specifically to prevent what already happened: **1.36× was
narratively promoted because it was not 1.0, despite estimator variance
large enough to produce it from nothing.**

## 5. What stays live while Q-0x is frozen

- **The exact-annihilation result.** β = 1.0 in 33 of 48 layers on 0.895 %
  of 9,437,184 head-steps. A direct count, not an estimate of a
  tail-heavy quantity. Unaffected.
- **The layer ordering.** 0 > 28 > {1, 57}, bootstrapping at P ≥ 0.968.
  Layers genuinely differ in retention; E0a's "remarkably uniform" is
  still wrong. Magnitudes are not pinned.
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
