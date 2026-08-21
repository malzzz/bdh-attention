# Pre-registration — where the gate/geometry crossover sits (h*)

**Committed ALONE and BEFORE the run.** CPU replay of `q0x_streams48.pt`;
no GPU, no new capture, no counterfactual arm, no threshold.

## 1. Why this question exists, and what it is not

`q0x_gamma48.json` decides all 48 GDN layers on the pre-registered rule: 41
reconciled (depth-swap), 4 gate-dominant throughout, 3 graded, 0 unresolved.
Geometry does the early work and the gate does the late work, everywhere.

But the five pre-registered horizons {2, 8, 32, 128, 256} only bracket the
crossing. Read off the committed artifact, 44 layers start below 0.5 and the
brackets are: **2→8: 15 layers, 8→32: 25, 32→128: 3, 128→256: 1.** Forty of
forty-four crossings happen before h = 32, which the existing grid cannot
resolve.

**This is a descriptive question, not a gradient to extend.** The depth
gradient was withdrawn as near-circular (`PHASE9_CLOSE.md` §1.1). Nothing
here presumes one.

## 2. Estimand

For layer ℓ:

    h*_ℓ  =  min { h ∈ GRID : mean_units γ_ℓ(h) ≥ 0.5 }

with `γ = A/(A+B)`, `A = Σ log g`, `B = Σ log ρ`, exactly as in
`p9/q0x_gamma.py`. GRID = every integer 1–64, then 72, 80, 96, 112, 128,
160, 192, 224, 256.

`h*` is a functional of the sample, so its interval is a **cluster bootstrap
over the same 33 article clusters**, recomputing `h*` inside each replicate.
B = 2000, seed 20260821.

## 3. Censoring — fixed in advance

- `h* = 1` reported as **left-censored** (`≤1`): the crossing is at or before
  the first grid point and its position is not identified.
- No crossing by h = 256 reported as **right-censored** (`>256`), not as 256.
- A layer whose bootstrap distribution of `h*` puts ≥ 10 % of mass in either
  censored class is reported as **unresolved** and excluded from §5.

## 4. Primary output

The distribution of `h*` over the 44 non-gate-dominant layers: median, IQR,
range, and the per-layer table with CIs. That is the result. No test.

## 5. Secondary — depth, with the circularity guard the audit demanded

The four `gate-dominant throughout` layers (1, 2, 4, 5) have `h* ≤ 2` **by
construction**, because that verdict requires γ(2)'s CI lower bound > 0.5.
**They are excluded from every depth analysis here.** Including them is the
exact circularity that killed the depth gradient.

On the remaining layers: **Spearman(h*, depth), permutation p over 10,000
label shuffles, pre-registered bar p < 0.01.** Reported whatever it is.

Forbidden in advance: quoting a first-vs-last-quartile contrast, or any
subset contrast, in place of the whole-sample coefficient. If the trend is
not significant it is reported as not significant, with the coefficient.

## 6. Power, checked before belief

The design is 33 clusters and cannot be enlarged. Before interpreting §5 we
simulate the null by shuffling depth labels and record the distribution of
|ρ|, and we simulate a planted monotone trend to record the smallest ρ this
n can detect at p < 0.01. **If the detectable floor exceeds the observed |ρ|,
§5 is reported as underpowered and no trend claim is made in either
direction** — the Q-02 failure was running a test whose null was wider than
the decision space.

## 7. Secondary — is h* a layer property or an average?

A scalar summary does not get promoted to mechanism before its neighbours are
checked. We therefore also report, per layer, the **spread of per-unit
crossing horizons** (the IQR of the smallest h at which each individual unit
crosses 0.5). If that spread is wide, `h*` is an average over heterogeneous
units and must be reported as such, not as "the layer crosses at h*".

## 8. What would make this uninformative

- ≥ 25 % of layers unresolved under §3 → the grid or the estimand is wrong.
- Per-unit spread (§7) so wide that the layer mean is uninformative → report
  the distribution and withdraw `h*` as a layer-level summary.

## 9. Scope, unchanged

One checkpoint (Qwen3.8-27B), one corpus (wikitext-2-raw-v1), one sequence
length (512), 33 article clusters. γ's own interval coverage is measured at
**90.7–94.7 %**, below nominal; these intervals inherit that and no
analytical correction is applied.
