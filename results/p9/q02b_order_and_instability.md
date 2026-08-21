# Q-02b — the statistic the whole Q-0x line rests on is unstable

> **The original title claimed ~~"order sensitivity is NOT established"~~.
> That conclusion is REVERSED** (`failure_ledger_adjudicated.md` §217):
> q02b's null was itself underpowered at n = 48, and Q-0x's powered
> joint-shuffle arm gives 1.02 / 1.19 / 1.75 / 2.14 with CIs excluding 1.0
> on layers 1, 28 and 57. The instability finding below stands; the
> order-sensitivity null does not.

**Two results, and the second one matters more than anything else in this
thread.**

**1. Order sensitivity does not survive a larger sample.** At n = 12 per
arm, reversing the operator sequence appeared to lengthen layer 57's
horizon by **8.31×**. At n = 48 the same arm gives **1.00×**. Every
`D_order` is within noise of zero. **Q-02's finding that `shuffled`
differs from `observed` does not replicate.**

**2. The per-layer half-life is not a stable statistic at the sample
sizes every experiment in this line has used.** Within a single layer the
per-write half-life spans p05 = 1 to p95 = 258 tokens. A median computed
from n = 12 has a 5th–95th range of **2 to 82** against a full-sample
median of 33.

---

## 1. What was run

The coordinator's sweep, plus a confound fix. Orderings are applied to
the operators **after** the write; the write itself is held fixed, so
this isolates "does the order of what comes after matter". Arms:
`observed`, `reverse`, 5 independent random permutations, block shuffles
at b ∈ {1…256} (block order permuted, within-block order preserved), and
cyclic shifts at {1, 4, 16, 64}.

**Confound found in Q-02's `shuffled` arm.** It permuted `K` alone and
left β and g in place, so step *j* received key `k_perm(j)` paired with
`β_j` and `g_j` — an operator the model never formed. That conflates
"order changed" with "the (k, β, g) pairing was broken". Both are run
here: `ops` permutes the triple jointly (pure order), `keys` reproduces
Q-02's arm. At n = 48 they agree, so the pairing break was not the issue —
**the effect simply is not there at adequate n. **[WITHDRAWN: n=48 was not adequate; see `q0x_geometry.md` §1(c).]****

## 2. Order sensitivity, n = 12 versus n = 48

| layer | `D_order` at n=12 | `D_order` at n=48 | reverse arm, n=12 → n=48 |
|---|---:|---:|---|
| 0 | +0.083 | +0.250 | 2.25× → 2.25× |
| 1 | 0.000 | −1.000 | (degenerate, horizon 1–2 tokens) |
| 28 | **−0.225** | **+0.025** | 1.70× → 1.13× |
| 57 | **−2.231** | ~0 | **8.31× → 1.00×** |

No block size recovers a distinct "observed" behaviour, because there is
no distinct observed behaviour to recover. The block-size curve is
non-monotone and consistent with noise at both sample sizes.

**The scale question — "at what temporal scale does destroying order
change transport" — has the answer "no scale that this measurement can
detect."** ~~Order sensitivity is not established.~~
**REVERSED 2026-08-20 by `q0x_geometry.md` §1(c):** the powered
joint-shuffle arm gives 1.02 / 1.19 / 1.75 / 2.14 with cluster CIs
excluding 1.0 on layers 1, 28 and 57. Order sensitivity IS established and
grows with depth. **n = 48 was itself inadequate** — this null was a power
failure, which is the same error this document was written to expose.

## 3. The instability, measured

Observed-order half-lives, n = 384 per layer (24 heads × 16 start
positions), against the n = 24 values Q-02 reported:

| layer | Q-02, n=24 | n=384 median | bootstrap 95 % CI | p05 … p95 |
|---|---:|---:|---:|---:|
| 0 | **98.5** | **33.0** | [19, 42] | 1 … 258 |
| 1 | 2.5 | 2.0 | [1, 2] | 1 … 205 |
| 28 | 11.0 | 19.0 | [15, 22] | 1 … 244 |
| 57 | 1.0 | 2.0 | [1, 2] | 1 … 53 |

**Layer 0's Q-02 value of 98.5 lies far outside the n = 384 CI of
[19, 42].** It was a high draw from a heavy-tailed distribution, not a
measurement of a stable quantity.

Sub-sampling the n = 384 pool down to n = 12 and recomputing the median
400 times gives a 5th–95th range of **2 to 82** on layer 0. At the sample
sizes used throughout E0c, Q-02 and Q-02b's first pass, the median is
essentially unidentified.

## 4. What this does to the correction chain

Five positions have been recorded on this quantity:

> §4.2 destroyed → §9.2 impossible → E0 431/1.5/220.8/24.6 → E0a
> 10.7/1.3 → Q-02 98.5/2.5/11.0/1.0

**Some of that chain is sampling noise on a heavy-tailed statistic, not
successive refinement.** E0 and E0a are closed-form estimates and are not
affected by sampling, but Q-02's numbers — which I used to declare E0a
falsified — carry uncertainty I did not report and in one case did not
contain the better estimate. The honest position is that Q-02 established
the *direction* of E0a's error and did not establish its magnitude.

## 5. What survives

~~**The layer ordering is robust**~~ **— FALSIFIED 2026-08-20, see
`q0x_geometry.md` §2: the ordering is `0 > {1 ≈ 28} > 57`.** The sentence
below is retained as written at the time and is more than the individual
numbers are. Bootstrap over 400 resamples:

| comparison | P(a > b) |
|---|---:|
| layer 0 > layer 28 | 0.968 |
| layer 28 > layer 57 | 1.000 |
| layer 0 > layer 57 | 1.000 |
| layer 28 > layer 1 | 1.000 |
| layer 57 > layer 1 | 0.335 |

So: **layer 0 > layer 28 > {layer 1, layer 57}**, with 1 and 57
indistinguishable. **Layers genuinely differ in provenance retention**,
E0a's "remarkably uniform" is still wrong, and the *ratio* between the
extremes (~16× on medians) is real even though the endpoints are not
pinned.

Also surviving: the exact-annihilation result (β = 1.0 on **39 of 48**
layers at **0.0869 %** of head-steps; ~~33 of 48, 0.895 %~~ welded two
thresholds and is SUPERSEDED) — it is a direct count over 41.3M head-steps,
not an estimate of a tail-heavy statistic.

## 6. What this obliges

- **Every future measurement on this quantity reports a distribution with
  a bootstrap interval, never a bare median.** ~~n ≥ 300 per cell~~
  **WITHDRAWN** — replaced by an effect-derived n
  (`q0x_freeze_and_protocol.md` §1, §8: n ≥ 768 for the geometry
  question), because 300 was both arbitrary and too small. Or the
  number is not reportable.
- **Q-02's geometry ratios (1.94× / 1.00× / 1.36× / 3.00×) are withdrawn
  as point estimates.** They were computed from n = 24 medians. Whether
  removing geometry lengthens the horizon is *not currently established
  at adequate n*, and re-running Q-02 at **n ≥ 768** is now the outstanding
  item on the geometry question.
- **`results/p9/q02_counterfactual_replay.md` is stamped accordingly.**

## 7. Scope

Four layers, one corpus, one checkpoint, BF16 weights. `cap = 480`
truncates the tail, so the reported p95 values are lower bounds and the
censored fraction rises with retention. The n = 384 pool uses 24 heads ×
16 starts on one 2048-token concatenated stream, so start positions are
not independent — the true effective n is smaller than 384 and the
intervals above are correspondingly optimistic.
