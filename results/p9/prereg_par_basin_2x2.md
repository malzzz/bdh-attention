# PAR basin 2×2 — pre-registration

**This is a post-result follow-up.** It was designed *after* observing
`par_shrink_s5`, a matched transformer control, pass the criterion at the
shrunk task range. It is **not** part of Phase 8's pre-registration, it
does not discharge any Phase-8 lever, and no attempt is made to launder
it back into `P8_DESIGN.md`. It is a **Phase-9 experiment** with its own
frozen analysis, filed before the missing cells run.

Frozen: 2026-08-20, with the PAR shrink wave still in flight and its
control rate not yet final. Nothing below depends on that rate.

---

## 1. The question

Phase 8 asked whether BDH can solve PAR where a matched transformer
cannot. That question is now confounded: the same recipe, at the same
horizon, with the same seeds, fails at `k_hi` = 16 and succeeds at
`k_hi` = 8. The interesting question changed shape.

> **Does architecture change the probability or speed of escaping the
> parity-shortcut basin, and does that interact with task range?**

Two observations motivate it, both from committed rows:

- **`par_shrink_s5`**: `k_hi=16` same seed → trapped → FAIL;
  `k_hi=8` same seed → basin escape → PASS. Changing the task range
  changed the *optimisation outcome*, not just the tested cells —
  `k_hi` enters the training law through `par_stage_v1`'s ramp.
- **`par_shrink_s4`**: touched **1.0000 on every cell individually** and
  still failed, because it never held them simultaneously; 87 of 97 gates
  inside the constant-even signature. That is not a representational
  capacity threshold. It is **attractor residence**.

Binary PASS/FAIL is therefore demoted from *the phenomenon* to *one
endpoint among several*.

---

## 2. Design — the smallest balanced factorial, reusing what exists

| | `k_hi = 8` | `k_hi = 16` |
|---|---|---|
| **gptrope control** | `par_shrink_s0..s5` — 6 (in flight) | `par_curr_s0..s5` — 6 ✓ |
| **BDH** | `par_shrink_bdh_s0..s1` — 2 ✓ + **4 new** | `par_curr_bdh_{pilot,s1,s2,s3}` — 4 ✓ + **2 new** |

**Rows to run: 6.** BDH `k_hi=16` seeds 4–5; BDH `k_hi=8` seeds 2–5.

**Recipe match verified before filing**, from each row's committed
`args`: every reused row is `mult=32`, `cap=48000`, `par_curriculum=True`,
`par_stage_breaks=None` (defaults 6000/18000), `par_running_frac=0.0`,
`lr=2e-3`, `batch=16`, `block=512`, `gate_n=256`, `gate_every=500`, with
`norm=raw` for BDH and `norm=denom` for gptrope, and
`seed_init = seed_data = s`. `par_curr_bdh_pilot` carries `seed_init=0`
and is therefore the seed-0 BDH row, not a differently-configured pilot.
New rows change **only** `par_k_hi`, the seed, and the tag.

Cost: 6 rows, ~35 min each ≈ 3.5 GPU-hours locally, or ≈ $2.5 on the
fleet. Runs **after** the shrink wave lands — nothing here may pre-empt
a main-line wave.

---

## 3. Measurements — frozen now, before the missing cells run

All computed from committed gate reads by
`results/p9/par_basin_2x2_score.py`, which is committed **before** the
new rows exist.

**Basin membership, per gate.** A gate is *in the constant-parity basin*
iff `min(even cells) > 0.95` and `max(odd cells) < 0.05`, where even =
{k4, k8, k16} ∩ cells and odd = {k3, k7, k15} ∩ cells. This is the
degenerate readout `par_gate_ks` exists to cap at min-EM 0, and all eight
`k_hi=16` control rows terminate in it with a bit-identical signature.

**Primary (all reported per cell; none is "the" result):**

| symbol | definition |
|---|---|
| `pass@cap` | criterion first passage within 48000 (the Phase-8 endpoint) |
| `T_first` | iteration of first passage; **right-censored at 48000** and reported as such, never as a failure value |
| `resid` | fraction of the row's gates inside the basin |
| `T_exit` | first gate outside the basin, given the row ever entered it; `n/a` if it never entered |
| `n_recap` | count of transitions `gate_par ≥ 0.9` → `< 0.9` — the recapture dynamic the PAR family has shown since vg1 |
| `max_gp` | maximum `gate_par` reached, as a proximity measure for censored rows |
| `bind` | the cell that is last to reach 0.9 (the binding cell) |

**Reading order, applied mechanically, first match wins:**

1. If **BDH `resid` is lower than control `resid` at both ranges** and
   the direction replicates in `pass@cap`, the reading is
   **architecture affects basin escape**.
2. Else if **`resid` differs by range but not by architecture**, the
   reading is **range affects basin escape; architecture does not**.
3. Else if **both differ and the range effect is larger in one
   architecture than the other**, the reading is **interaction**, and it
   is reported as an estimate with its interval, not as a test.
4. Else **no structure at this n**.

---

## 4. Power, stated before the data rather than after

**A 2×2 with n = 6 per cell is badly underpowered for an interaction.**
This is an **estimation** design, not a confirmatory one. Consequences,
binding:

- No interaction p-value is reported as a decision. Effect sizes with
  intervals only.
- Per-cell rates are the deliverable. `4/6` versus `6/6` is *not* a
  significant difference and will not be described as one.
- The pre-registered *confirmatory* comparison the phase already owns
  (BDH 3/4 vs control 0/6 at `k_hi=16`, p = 0.0333) is **not** re-run,
  re-scored, or strengthened here. Adding BDH seeds 4–5 to that cell
  changes its denominator; the original comparison keeps its original
  numbers and this wave reports the extended cell separately.

That last point matters and is easy to get wrong: **filling BDH×16 to 6
seeds must not silently restate the p = 0.0333 comparison.** Both are
reported, labelled, and never merged.

---

## 5. Predictions, all of them, before running

- **(a) Architecture-dependent escape.** e.g. GPT-16 0/6, GPT-8 ~2/6,
  BDH-16 4–5/6, BDH-8 6/6 with fast acquisition. Then "architecture
  can/cannot solve PAR" dies, but **an architecture-dependent
  basin-escape account gets substantially stronger** — and it is a better
  question than the one it replaces.
- **(b) Range explains most of it.** GPT-8 reaches 5/6 or 6/6 with
  acquisition speed comparable to BDH-8. Then range explains a large part
  of the original contrast and **the architecture claim should be
  happily killed**.
- **(c) Neither.** Rates similar everywhere, `resid` uninformative → PAR
  discriminates less than assumed and the family's usefulness as an
  architecture instrument is itself in question.
- **(d) Escape is seed lottery.** `resid` and `T_first` vary wildly
  within cells with no cross-cell structure → the phenomenon is
  acquisition-lottery noise and n = 6 cannot see it; report and stop.

All four are reportable. None is a failure of the experiment.

---

## 6. Kill criteria

- If the six new rows cannot complete within 6 GPU-hours, run BDH×8 first
  (it is the cell with only 2 seeds) and report a partial factorial with
  the missing cell named.
- If any new row's `args` differ from its cell's reused rows on anything
  but `par_k_hi`/seed/tag, that row is void and rerun, not adjusted.
- If the basin-membership definition turns out to classify a passing row
  as in-basin at its passing gate, the definition is wrong and this
  document is amended **before** any cell is read.

---

## 7. What this cannot establish

- Nothing about BDH's per-parameter language modelling, the 8Z result, or
  C-ii. This is one synthetic task family.
- No claim that the basin is *the* mechanism; `resid` is a descriptive
  statistic over a hand-specified degenerate readout, not a
  characterisation of the loss landscape.
- The `k_hi` = 16 BDH cell's original 3/4 remains the confirmatory
  number; this wave's extended cell is exploratory by construction
  because it was designed after seeing a result.
