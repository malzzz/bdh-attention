# Exact annihilation re-derived at full frame — the published sentence welded two different measurements

Direct count on `q0x_streams48.pt`: **35 documents × 512 tokens × 48 heads ×
48 layers = 41,287,680 head-steps**, per-document capture, model-exact keys.
No estimator, no interval, no threshold. Artifact:
`results/p9/q0x_annihilation.json`.

## 1. What was published, and what is true

| quantity | published | **re-derived at full frame** |
|---|---|---|
| layers with β **exactly** 1.0 | 33 / 48 | **39 / 48** |
| head-steps with β **exactly** 1.0 | *(never published)* | **0.0869 %** (35,883) |
| layers with β > 0.99 | *(never published)* | **48 / 48** |
| head-steps with β > 0.99 | 0.895 % | **0.8860 %** |
| head-steps counted | 9,437,184 | **41,287,680** |

**`e0_provenance.md` stated two separate facts correctly** — line 88, "β
reaches exactly 1.0 in 33 of 48 layers"; line 89, "0.895 % of all 9.4M
head-steps have β > 0.99". Different thresholds, different quantities.

**Every downstream restatement welded them into one sentence.** Eight sites,
including `PHASE9_CLOSE.md` §1.4, the pre-registration, and
`pc1_falsification_brief.md` — the package prepared for external adversarial
review — say some form of *"β = 1.0 in 33 of 48 layers, 0.895 % of
head-steps."* That sentence attaches the **>0.99** fraction to the
**exactly-1.0** claim.

**The error is a factor of 10.2×.** Exact annihilation occurs on **0.0869 %**
of head-steps, not 0.895 %. The distinction is mechanical, not pedantic: the
projector `(I − β k kᵀ)` annihilates the k-component *exactly* only at β = 1.
At β = 0.99 it leaves a 1 % residual and the rank-1 wipe is not exact.

## 2. And "33 of 48" was a sample artifact

The published layer count came from **8 documents** (196,608 head-steps per
layer). At 35 documents it is **39 of 48** — 4.4× more data finds exact
annihilation in six more layers, because a layer needs only one saturated
head-step to qualify and rare events are undersampled at n = 8.

The *rate*, by contrast, is stable: 0.895 % → 0.8860 % for β > 0.99. **The
count over layers moved; the frequency did not.** That is the signature of a
presence/absence statistic read off too small a sample, and it is the third
time this phase that a claim drawn from a subsample failed to survive the
full frame.

## 3. What survives, restated

> **β reaches exactly 1.0 — an exact rank-1 wipe of the state's
> k-component — on 39 of 48 GDN layers, at a rate of 0.0869 % of head-steps
> (per-layer 0 % – 0.709 %). β exceeds 0.99 on all 48 layers at 0.886 %
> (per-layer 0.0005 % – 6.93 %). Direct count over 41,287,680 head-steps.**

The qualitative result is unchanged and arguably strengthened — exact
annihilation is reachable in *more* layers than reported, and `transport()`'s
`rho == 0` branch is correspondingly more load-bearing. What changes is the
frequency, which was overstated 10×, and the layer count, which was
understated.

## 4. Scope

One checkpoint (Qwen3.8-27B), one corpus (wikitext-2-raw-v1), one sequence
length (512), 35 documents. β is stored `float32`; "exactly 1.0" is a
bit-exact float32 comparison. This is a count, so it carries no interval and
none is claimed — but it is a count over *this* corpus, and §2 is a
demonstration that presence/absence over layers is corpus-size sensitive.
