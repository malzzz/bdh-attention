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
| gate-dominant throughout | 4 — layers 1, 2, 4, 5 (shallowest) |
| graded, no swap | 3 |
| geometry-dominant throughout | 0 |
| unresolved | 0 |

Tilt is positive on **all 48** layers (min +0.100, max +0.501). γ(2) falls
with depth (0.488 for layers < 16 vs 0.356 for ≥ 48): deeper layers begin
more geometry-dominated and swing further.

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

Removing learned key geometry, RMST(384) ratio, 33 article clusters:
**L0 1.99× [1.87, 2.14]** and **L1 2.00× [1.90, 2.12]** `unresolved`;
**L28 3.18× [3.04, 3.35]** and **L57 9.04× [8.02, 10.41]** `important`.

**Two pre-registered endpoints disagree at L0** — the fixed-horizon
endpoint returns `important` (+32.9 pp at h=128) where the RMST endpoint
returns `unresolved`. Both were fixed in advance; the disagreement is
distribution-shape dependence and **precludes an endpoint-independent
verdict** (§1.1 explains why).

`nogeom` (β=0, exact removal, no random draw) is `important` on **all
four** layers, 2.49×–16.56× — so random keys are not a neutral control,
and the pre-registered contrast is *conservative*.

### 1.3 PAR — simultaneous competence

Across 582 gates in six matched transformer rows at `k_hi=16`,
mixed-parity competence occurs at **0.0 %**, against **68–72 %** for BDH,
at τ ∈ {0.80, 0.90, 0.95}. Row-attributed: **6/6 BDH rows against 0/6
transformer rows** at every threshold, surviving truncation to a common 63
gates. `k_hi=16` **passes** its shortcut gate (0.5410 < 0.55), so this
rests on a certified design.

### 1.4 Survives from earlier phases

Exact rank-1 annihilation: β = 1.0 in 33 of 48 layers, 0.895 % of
9,437,184 head-steps — a direct count.

---

## 2. What was withdrawn

- **Q-02 in full.** At n = 24 the null CI on the ratio is [0.47, 2.55] —
  wider than the decision space, so *no outcome could have been
  informative*. Its medians, geometry ratios, and `shuffled ≠ observed`
  are withdrawn.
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
- Intervals are calibrated at **~91–95 %**, not 95 % (measured on the
  ratio procedure at 33 clusters). No analytical correction applied.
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
- **E5 violated and unfixable**: commit `81e5cf1` rewrote §5 of the
  pre-registration in place, deleting lines. It is in history.

---

## 4. What the next phase has data for

**Already captured, no GPU needed:** `q0x_streams48.pt` — 48 GDN layers ×
35 documents × 48 heads, the complete state of the transport recurrence.
Everything below is CPU replay of data already taken.

1. **The depth gradient of the crossover.** γ(2) falls and tilt rises with
   depth across 48 layers. Where the crossover *sits* (which horizon) as a
   function of depth is now directly measurable and is a sharper object
   than any ratio.
2. **The 16 full-attention layers.** They were never captured — the
   macroblock is `[GDN, GDN, GDN, attention]`. Whether the attention layers
   interrupt or continue the depth gradient is a natural question the
   current capture cannot answer.
3. **γ conditioned on content.** The decomposition is per unit, so it can
   be conditioned on token regime, position, or document — none of which
   needs a counterfactual arm.
4. **PAR at k16 only**, or a redesigned parity task whose shortcut family
   is certified before launch rather than after.

**What would need new GPU:** a second checkpoint or a non-delta linear
model (Q-05), to separate "this architecture" from "this instance of it".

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
