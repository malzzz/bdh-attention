# Phase 9 — closing state

What survives, what was withdrawn, what is open, and what the next phase
has data for. Every claim below carries its evidence and its scope; a
claim without both is not in this document.

---

## 1. What Phase 9 established

### 1.1 The provenance question, answered — and the estimand replaced

**`γ(h)`: geometry and gate exchange dominance with horizon, on 41 of 48
GDN layers.** Pre-registered alone at `8515928` before the run.

`log(‖u_h‖/‖u_0‖) = A(h) + B(h)` is an **identity, not a model** — verified
to 4.1e-12, with `B` independent of `g` to **0.00e+00** exactly, because
`g` cancels in the direction update. So `γ = A/(A+B)` divides accumulated
log-decay between two exactly orthogonal mechanisms, `γ ∈ [0,1]`, and 0.5
is the *unique* equal-contribution point rather than a chosen bar.

| verdict | layers |
|---|---:|
| reconciled (depth-swap) | **41 / 48** |
| gate-dominant throughout | 4 — layers 1, 2, 4, 5 (layers **0 and 6** sit in the same macroblocks and are *not*) |
| graded, no swap | 3 |
| geometry-dominant throughout | 0 |
| unresolved | 0 |

Tilt is positive on **all 48** layers (min +0.100, max +0.501).

**A depth gradient was claimed here and is now withdrawn as a second,
independent finding.** γ(2) quartile means are **0.488 / 0.350 / 0.396 /
0.356** — a step at the shallow end, not a slope. Quoting only the first
and last quartile gave a 0.132 gap; half-vs-half on the same 48 layers
gives **0.043**, three times smaller. Worse, it is **near-circular**: the
verdict rule requires γ(2)'s CI lower bound > 0.5 for `gate-dominant
throughout`, and layers 1, 2, 4, 5 are *the only four layers in the model*
with γ(2) > 0.5 at all. Excluding them, Spearman(γ(2), depth) = **−0.109,
perm-p = 0.48** — nothing. The tilt trend is **not significant even on all
48** (+0.268, perm-p = 0.067) and its quartile profile is **non-monotone**
(0.270 / 0.354 / 0.336 / 0.357), which also retires the earlier
"tilt grows monotonically with depth" taken from a 3-layer sample. The
table row above and this paragraph were the same fact counted twice.

**This settles the E0 → E0a → Q-02 argument without adjudicating it.** E0
said the gate carries the timescale; E0a said the projector did; Q-02 said
E0a over-corrected. Each was describing one side of a crossing that sits
inside the observation window.

It also **explains two prior anomalies mechanically**: the threshold
instability (a strict threshold samples deep decay where the gate
dominates, a lenient one samples early loss where geometry does — the
monotone 1.21× → 3.35× drift is a crossover seen through an area summary),
and layer 1's immovable median (it is the one gate-dominant-throughout
layer, so intervening on keys cannot move its early quantiles).

### 1.2 The geometry contrast, on the pre-registered endpoint

Removing learned key geometry, RMST(384) ratio, 33 article clusters, **all
48 GDN layers**: **`important` on 43, `unresolved` on 5, `small` on none.**
Median 3.19×, range 1.91×–9.04×. The five unresolved layers — **0, 1, 42,
46, 49** — all sit on the 2.0 bar (1.91×–2.06×). Exact removal (`nogeom`,
exploratory) is `important` on **all 48**, 2.23×–16.56×.

**An earlier draft read "important in the deep layers, unresolved in the
shallow ones". That is withdrawn** — it came from the four-layer sample,
in which L0 and L1 (2 of only 5 unresolved layers in the model) were 2 of
4 layers. The sample was 50 % unresolved against a full-frame 10 %, because
Q-02 chose those layers to *span the retention range* and so enriched them
in extremes. The pattern is also not depth-ordered: L42, L46 and L49 are
deep and unresolved.

**Two pre-registered endpoints disagree at L0** — the fixed-horizon
endpoint returns `important` (+32.9 pp at h=128) where the RMST endpoint
returns `unresolved`. Both were fixed in advance; the disagreement is
distribution-shape dependence and **precludes an endpoint-independent
verdict** (§1.1 explains why).

`nogeom` (β=0, exact removal, no random draw) is `important` on **all
four** layers, 2.49×–16.56× — so random keys are not a neutral control,
and the pre-registered contrast is *conservative*.

### 1.3 PAR — simultaneous competence *(exploratory: re-analysis of committed rows, not pre-registered)*

Across 582 gates in six matched transformer rows at `k_hi=16`,
mixed-parity competence occurs at **0.0 %**, against **68–72 %** for BDH,
at τ ∈ {0.80, 0.90, 0.95}. Row-attributed: **6/6 BDH rows against 0/6
transformer rows** at every threshold, surviving truncation to a common 63
gates.

**Why a shortcut cannot produce this — corrected argument.** An earlier
draft justified it as "`k_hi=16` passes its 0.55 launch gate (0.5410)".
**That was the wrong gate.** 0.5410 is the criterion-level max over the
*final-stage* cells {7,8,15,16}; the state graph reads **six** cells
{3,4,7,8,15,16}, and the {3,4} pair's enlarged-family ceiling is
**0.7061**. The correct argument is the **τ margin**: the highest audited
shortcut ceiling over every cell the state graph reads is 0.7061, and the
*lowest* threshold it uses is **0.80**. A shortcut capped at 0.7061 cannot
put a cell above 0.80, so no audited shortcut can manufacture a competent
cell at any threshold used. The margin is 0.09, not a certification.

### 1.4 Survives from earlier phases

Exact rank-1 annihilation: **β = 1.0 on 39 of 48 GDN layers, at 0.0869 %**
of 41,287,680 head-steps; **β > 0.99 on all 48 at 0.886 %**. A direct count
over the 35-document capture (`q0x_annihilation.md`).

*(An earlier version read "β = 1.0 in 33 of 48 layers, 0.895 % of 9,437,184
head-steps". That welded the >0.99 FRACTION to the =1.0 CLAIM — a 10.2×
overstatement — and its layer count came from an 8-document sample.)*

---

## 2. What was withdrawn

- **Q-02 in full.** At n = 24 the null CI on the ratio is **[0.51, 2.29]**
  at the live τ = 384 ([0.47, 2.55] at the withdrawn τ = 512) — either way
  wider than the decision space, so *no outcome could have been
  informative*. Its medians, geometry ratios, and `shuffled ≠ observed`
  are withdrawn. **Propagation is incomplete**: `pc1_falsification_brief.md`
  still carries withdrawn Q-02/E0a numbers unstamped (ledger E3).
- **E0c's synthetic magnitudes** (5.4× / 10.1× / 5.8×) as predictions of
  anything real — reversed in direction at L57 by the measured 9.04×.
- **E0a's "remarkably uniform" horizon** (1.3–12.7 tokens, median 6.5).
  Observed medians span ~27× across four layers.
- **The layer ordering** `0 > 28 > {1,57}` → `0 > {1 ≈ 28} > 57`.
- **"n ≥ 768 is powered"** — derived at the withdrawn τ=512 *and* under a
  censoring geometry §9 exists to eliminate.
- **"35 clusters are ample / equivalence is reachable"** — its null row was
  a tautology (`scaled_arm` at c=1.0 returns arm B bit-identical to A).
- **The `extrapolated` flag's published consequences** — 244/244 flagged
  replicates were false positives; extrapolation was structurally
  impossible in this design.
- **The 2×2's pooled 11/12 vs 1/12** — pools a certified law (k16) with one
  that failed its gate (k8). Restricted: **BDH 5/6 vs gptrope 0/6**.

---

## 3. What is open

**Measured limitations, carried:**
- **Everything is scoped to one checkpoint** (Qwen3.8-27B), **one corpus**
  (wikitext-2-raw-v1) and **one sequence length** (512). No claim here
  separates "this architecture" from "this instance of it".
- The primary arm `isotropic` also **breaks GQA key sharing** (16 key
  heads replaced by 48 independent draws). Measured numerically inert for
  this estimand, but it is a fidelity break (ledger O-11).
- Intervals are calibrated at **90.7–94.7 %** — *every measured cell is
  below nominal*, not "around" it. No analytical correction applied. The
  pre-registered **secondary** endpoint has never been calibrated at all.
- **γ's coverage is now measured: ~90–95 %**, same regime as the ratio
  procedure (`q0x_gamma.md` §5). Verdict-robustness was checked rather than
  assumed: at the realistic ×1.12 correction **0 of 41** depth-swap
  verdicts fail, and only at a harsh ×1.40 does one (L49). L0's crossing
  has 0.0168 of slack against a 0.0077 half-width.
- **15 of 20** arm-layer cells are verdict-unstable across
  τ ∈ {0.25, 0.50, 0.75}. Only L57 is threshold-robust on the primary arm.
- Every primary verdict is **heterogeneous across start position**, though
  all four strata agree on the verdict at every layer.
- **Corpus depth**: 33 article clusters is 93 % of what wikitext-2 can
  supply (37 docs / 35 articles across all splits). Mixing splits is a
  registrable choice, not a drift.

**Phase-8 debt, not fixable by re-measurement:**
- The `k_hi=8` shrink wave rests on a task design that **failed its own
  0.55 launch gate at 0.6138**. Claims must be restricted to k16 or the
  task redesigned.

**Process:**
- **E5 violated and unfixable**: `81e5cf1` rewrote §5 of the
  pre-registration in place (3 lines deleted), and `22853cb` deleted
  clauses from it as well. Both are in history.
- **Sixteen further obligations remain open** and need writing, not
  measurement — B2, B4, B5, D1–D4, D7, E1–E4, F1, F3–F5.

---

## 4. What the next phase has data for

**Already captured:** `q0x_streams48.pt` — 48 GDN layers × 35 documents ×
48 *value-head recurrences* (sharing **16 distinct key streams**, 3 value
heads each) × the first 512 tokens, holding the complete **write-side**
transport state (k, β, g).

**Items 1 and 3 below are CPU replay of it. Items 2 and 4 are NOT** — an
earlier draft said "everything below is CPU replay", which contradicted
item 2 three lines later.

1. **Where the crossover sits.** Directly measurable on the 42 layers whose
   γ starts below 0.5 — but note there is **no established depth trend**
   beyond the four shallow gate-dominant layers (§1.1), so this is an open
   descriptive question, not a gradient to extend.
2. ~~**The 16 full-attention layers.**~~ **WITHDRAWN — γ is not defined
   there.** Full-attention layers have no decay gate and no delta
   projector, so `A = Σ log g` and `B = Σ log ρ` do not exist for them.
   This was never "a capture away"; it is a different measurement, and the
   question it was posed to answer (do they interrupt the depth gradient)
   presupposed a gradient that §1.1 has withdrawn.
3. **γ conditioned on content.** The decomposition is per unit, so it can
   be conditioned on token regime, position, or document — none of which
   needs a counterfactual arm.
4. **PAR at k16 only**, or a redesigned parity task whose shortcut family
   is certified before launch rather than after.

**What would need new GPU:** a redesigned parity task (item 4) — the only
real GPU consumer, and one that buys *concurrency* not capability, since a
PAR row is a ~38 MB model that trains on one 4090. Plus a second checkpoint
or non-delta linear model, to separate "this architecture" from "this
instance of it". The 27B capture itself is local: 94 s at a 20 GiB VRAM cap
with CPU offload.

---

## 5. The methodological yield

Kept because it outlasts the architecture question.

1. A max-over-family shortcut audit is monotonically optimistic — finding a
   shortcut falsifies a design; failing to find one cannot certify it.
2. Increasing sample size is not only increasing confidence; it can change
   the phenomenon you believe exists.
3. **Obligations inherit the blind spots of whoever mines them.** A
   reviewer asked "is the flag respected?" answered correctly, and neither
   of us asked whether the flag was *right*. It was not.
4. Ask what sample size the *decision* needs, and check the null. A design
   powered only to answer "different from 1.0?" can never say "no, and we
   are sure".
5. A pre-registered threshold is still an instrument assumption. Sweeping
   it does not revise the verdict — it establishes how far the verdict
   generalises, and that clause belongs in the headline.
6. Capture the **sufficient state**, not the summary. Every correction this
   phase — clustering, bootstrap, permutation scope, realisations,
   threshold, estimand, stratification — was CPU replay of one 94-second
   capture. The single capture-level fidelity defect cost 83 seconds to
   repair.
