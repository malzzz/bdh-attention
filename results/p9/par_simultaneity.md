# PAR: the discriminating variable is simultaneous competence, and the interference question cannot be asked of the control

**Across 12 matched transformer rows and 1,143 gate evaluations, the
control holds every in-range parity cell simultaneously in **5** gates —
all five inside the single row that eventually passed. Across 12 BDH rows
and 729 gates, BDH does it in **207**.**

**During the curriculum ramp specifically — 222 gates per arm per law —
the control achieves simultaneous competence exactly ZERO times. Never,
in either law, in any row.**

That is the sharpest separation the PAR family has produced, and it is
not the criterion: at `k_hi` = 16 the criterion reads only {7,8,15,16},
while this statistic also requires {3,4}.

Exploratory re-analysis of committed rows, designed after the
pre-exposure result. No GPU. Runner `p9/par_interference.py`.

---

## 1. The measurement

`par_stage_v1` ramps the training window's top; `train.py` logs
`gate_par_k{3,4,7,8}` (plus 15,16 at `k_hi` = 16) at every gate. So every
curriculum transition already has a before/after pair on disk — eleven
transitions at `k_hi` = 16, three at `k_hi` = 8.

**Simultaneous competence** `S(t)` = min over every *in-range* logged cell
at gate `t`. A constant-parity readout scores 1.000 on one parity class
and 0.000 on the other, so `S` is 0 for it by construction — which is what
makes it the right instrument here.

## 2. Simultaneous competence

| cell | ramp gates | `S` ≥ 0.9 in ramp | all gates | `S` ≥ 0.9 overall |
|---|---:|---:|---:|---:|
| gptrope, `k_hi`=16 | 222 | **0 (0 %)** | 582 | **0 (0 %)** |
| BDH, `k_hi`=16 | 222 | 48 (22 %) | 484 | 78 (16 %) |
| gptrope, `k_hi`=8 | 222 | **0 (0 %)** | 561 | **5 (1 %)** |
| BDH, `k_hi`=8 | 222 | 116 (52 %) | 245 | 129 (53 %) |

The five gptrope gates with simultaneous competence are all in
`par_shrink_s5`, after it passed at 35500 — long after the last
transition at 16500.

## 3. The interference question cannot be asked of the control

The coordinator's pivot was to measure what goes *down* when a new parity
case comes up. Conditioning correctly — *given* the row held all in-range
cells before a transition, did it still hold them at the first gate
after?

| cell | had all before | kept all after | rate |
|---|---:|---:|---:|
| gptrope, `k_hi`=16 | **0** | 0 | n/a |
| BDH, `k_hi`=16 | 20 | 13 | 0.650 |
| gptrope, `k_hi`=8 | **0** | 0 | n/a |
| BDH, `k_hi`=8 | 16 | 13 | 0.812 |

**The precondition never occurs in the control arm.** It is not that the
transformer acquires the new case by displacing the old one — it never
holds the old one and a second one at the same time in the first place,
so there is nothing to displace. *That is the finding, not a missing
measurement.*

Interference is therefore a **within-BDH** question, and BDH's answer is
that it retains simultaneous competence through a transition **26 of 36
times (72 %)** — so acquisition does sometimes cost it, but usually not.

## 4. What this replaces

Four framings, each superseded by measurement:

1. *"BDH solves PAR, the matched transformer cannot"* — dead, a control
   passed at `k_hi` = 8.
2. *"Task range explains the contrast"* — dead, range moves speed not
   escape frequency.
3. *"Early shortcut residence mediates architecture"* — dead, it does not
   predict outcome within an architecture.
4. *"Basin escape"* — descriptive only; no parameter-space basin was ever
   mapped and no stability was demonstrated.

**What survives is narrower and directly measured:** both architectures
acquire whichever single parity class the curriculum currently
emphasises, essentially instantly and equally. They differ in whether
they can hold two adjacent classes at once. The control, during the
entire ramp, never does.

## 5. Scope and non-licences

- **Exploratory.** Designed after seeing the pre-exposure result,
  re-analysing committed rows. Not pre-registered. Re-scores no
  confirmatory claim. All statistics descriptive.
- **`S` is partially entangled with the criterion at `k_hi` = 8**, where
  the criterion cells *are* {3,4,7,8}. It is strictly stronger at
  `k_hi` = 16, where the criterion omits {3,4}, and the 0-of-582 result
  there is the cleaner one.
- **"Holds two adjacent parity classes" is weaker than "counts."** The
  enlarged shortcut family reaches 0.6138 at the criterion level
  (`results/p8/par_shortcut_family_defect.md`), and per that record the
  family is **not certified closed** — failing to find a shortcut cannot
  certify a task. The right reading is *no audited shortcut mechanism
  explains this*, not *no shortcut can*.
- **Simultaneity is not stability.** `par_basin_bdh8_s2` held everything
  at 16500 and 17000 and lost it at 17500. Whether a corrected state
  persists under continued training is a separate experiment and is not
  answered here.
- Two architectures, one task family, one recipe, 24 rows.

## 6. The convergence, recorded and not built on

Both live threads have become the same question, which may be coincidence
and is written down only so it can be checked later:

> **PAR:** new behaviour is easy to acquire; the question is what happens
> to existing behaviour during the update.
>
> **Q-02:** individual projectors do not characterise memory; the
> question is what happens to an existing contribution under the
> sequence of subsequent updates.
>
> Both are: **what survives when new computation is incorporated?**

No theory is built on this. It is one sentence in a results file.
