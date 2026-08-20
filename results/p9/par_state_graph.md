# PAR behavioural state graph — the transformer's repertoire is a subset of BDH's, and it contains no mixed-parity state at all

**Across 582 gate evaluations in six matched transformer rows at
`k_hi` = 16, the fraction of time spent in a state where *any* odd cell
and *any* even cell are simultaneously competent is **0.0 %**. Not low —
zero, at every threshold tested. BDH spends 68–72 % of its gates there.**

**The support difference is one-sided. At `k_hi` = 16 there are 24 states
BDH occupies that the transformer never once visits, and 1 state (a
transient, 2 gates) the reverse.**

> **Corrected after audit.** This document previously said the
> transformer's *behavioural repertoire is a strict subset* of BDH's.
> **Withdrawn** — that is a population claim, and it is not even literally
> true of the sample: transformer-only states exist at τ=0.90 (`{3}`) and
> τ=0.95 (`{8}`). The licensed statement is:
>
> *Across the observed trajectories, transformer empirical state support is
> almost entirely contained within BDH support; mixed-parity competent
> states occur at 0/582 transformer gates and 68–72 % of BDH gates at all
> three thresholds.*
>
> **Uncertainty belongs at ROW level, and there it is stronger than the
> pooled figure suggests.** Mixed-parity occupancy at τ=0.90 by trajectory:
> BDH 71.9 / 82.5 / 61.9 / 67.8 / 78.9 / 61.7 %, transformer
> 0 / 0 / 0 / 0 / 0 / 0 — **6/6 rows against 0/6 rows at every threshold**,
> and it survives truncating every trajectory to a common 63 gates. The
> contrast is not an artifact of pooling serially dependent gates.
> **But the count of 24 is fragile: 14 of the 24 BDH-only states occur in
> only one or two rows.**

Descriptive. No vocabulary imposed — not basin, not interference, not
representation, not mechanism. Runner `p9/par_state_graph.py`. No GPU.

---

## 1. Construction

Each gate becomes a node: the competence vector
`c_t = [1(gate_par_k_c > τ)]` over the law's logged cells — 4 bits at
`k_hi` = 8, 6 bits at `k_hi` = 16. Edges are observed transitions between
consecutive gates. Node weight is occupancy in gates; edge weight is
transition count.

A state is **mixed** if at least one odd cell and at least one even cell
are competent; **single-parity** if only one class is; **null** if none.
The constant-parity readout occupies exactly the single-parity states by
construction, so "mixed" is the thing a parity shortcut cannot produce.

**Threshold stability.** Built at τ ∈ {0.80, 0.90, 0.95}. 0.9 is the
criterion bar and would otherwise become the next hidden instrument
assumption — so the question is not what the graph looks like at 0.9 but
whether its topology survives the choice.

---

## 2. The graphs

| τ | law | arm | gates | states | edges | H(node) | mixed | single-parity |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 0.80 | 16 | gptrope | 582 | 5 | 12 | 0.93 | **0.0 %** | 98.1 % |
| 0.80 | 16 | BDH | 484 | **25** | 105 | 3.35 | **71.9 %** | 26.9 % |
| 0.90 | 16 | gptrope | 582 | 6 | 14 | 0.95 | **0.0 %** | 98.1 % |
| 0.90 | 16 | BDH | 484 | **29** | 125 | 3.49 | **69.8 %** | 28.9 % |
| 0.95 | 16 | gptrope | 582 | 7 | 17 | 0.98 | **0.0 %** | 97.4 % |
| 0.95 | 16 | BDH | 484 | **32** | 160 | 3.71 | **68.2 %** | 30.6 % |
| 0.90 | 8 | gptrope | 561 | 10 | 33 | 1.28 | 5.2 % | 93.0 % |
| 0.90 | 8 | BDH | 245 | 12 | 48 | 2.81 | 60.8 % | 35.9 % |

Every quantity is stable in direction and roughly in magnitude across the
three thresholds. **The topology does not depend on the bar.**

At `k_hi` = 8 the transformer's mixed fraction is 2.9–6.6 % rather than
zero — those gates are `par_shrink_s5`, the one control that eventually
passed, plus brief transients. The `k_hi` = 16 zero is the stronger and
cleaner statement: six rows, 582 gates, three thresholds, no mixed state
ever.

## 3. Support difference — the primary comparison

| τ | law | states BDH-only | states gptrope-only |
|---|---|---:|---:|
| 0.80 | 16 | **20** | **0** |
| 0.90 | 16 | **24** | 1 (occupancy 2) |
| 0.95 | 16 | **26** | 1 (occupancy 1) |
| 0.90 | 8 | 3 | 1 (occupancy 1) |

The BDH-exclusive states are overwhelmingly **mixed**, and the largest by
occupancy at τ = 0.9, `k_hi` = 16:

```
{3,4,7,8,16}     126 gates   mixed
{3,4,7,15}        42         mixed
{3,4,8,16}        42         mixed
{3,4,7,16}        36         mixed
{3,4,7,8,15,16}   30         mixed   <- all six cells at once
{3,4,7,8,15}      25         mixed
```

The single gptrope-exclusive state is `{3}` with occupancy 2 — a
transient, not a repertoire.

**So the transformer's set of occupied behavioural states is (up to one
2-gate transient) a strict subset of BDH's**, and the states BDH adds are
precisely the ones a parity shortcut cannot occupy.

## 4. Thresholding did not manufacture this

In the top BDH-exclusive state `{3,4,7,8,16}` (126 gates), the minimum
score among the cells counted as ON has **p05 = 0.938, median = 0.977,
max = 1.000**. Sample rows:

```
(1.0, 0.9883, 0.9766, 1.0, 0.0, 1.0)
(1.0, 1.0,    0.9805, 1.0, 0.0, 1.0)
(0.9844, 0.9688, 0.9336, 0.9922, 0.0, 1.0)
```

These are not marginal 0.901s sitting just over a bar. Raising τ from
0.80 to 0.95 changes the BDH-only count from 20 to 26 — it goes *up*,
because a stricter bar splits BDH's dense region into more distinct
states while leaving the transformer's sparse one nearly unchanged.

## 5. What this says, in the smallest vocabulary that covers it

> Under the same curriculum, the two architectures traverse very
> different sets of jointly competent behavioural states. The
> transformer's set contains no state in which both parity classes are
> competent. BDH's contains 24–26 such states and it spends about
> 70 % of training in them.

That is an observation about occupied states, not a claim about
mechanism, capability, basins, interference, or circuits. The mechanism
question — *why* — is open and this measurement does not touch it.

## 6. Scope and non-licences

- **Descriptive and exploratory.** Re-analysis of committed rows,
  designed after the simultaneity result. Not pre-registered.
- **Entropy comparisons are confounded by occupancy.** BDH has fewer
  gates (484 vs 582) because passing rows stop early, and more states, so
  H(node) differences are not corrected for sample size. The *support
  difference* is the robust comparison and is why it leads.
- **The state space is only as rich as the logged cells.** Four bits at
  `k_hi` = 8, six at `k_hi` = 16. Cells the trainer does not log are
  invisible, so "state" here means "competence pattern over the logged
  cells", nothing more.
- **Mixed ≠ counting.** A mixed state means both parity classes are above
  the bar simultaneously; the enlarged shortcut family reaches 0.6138 at
  the criterion level and is **not certified closed**
  (`results/p8/par_shortcut_family_defect.md`). The reading is *no
  audited shortcut mechanism produces these states*, not *no shortcut
  can*.
- **Twelve rows per law, one task family, one recipe.**
- No comparative statistic is created and no confirmatory claim is
  re-scored.
