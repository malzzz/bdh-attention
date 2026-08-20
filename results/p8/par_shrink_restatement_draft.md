# DRAFT for coordinator — restating §A9.3's licensed sentence

**Status: PROPOSAL, not an amendment.** `P8_DESIGN.md` is frozen and its
amendments are append-only *through the coordinator* (CLAUDE.md). This
file is a draft of what §A9.3's licensed sentence would have to become if
the PAR shrink wave finishes with ≥ 1/6 controls passing. **Nothing here
is filed, and no claim in it is licensed until the coordinator files it.**

Rate placeholders are marked `[x/6]` and are filled from
`results/p8/bench/par_shrink_verdict.py` once every row is done.

---

## 1. Why a restatement is owed

`results/p8/prereg/par_shrink.md` §4, frozen before any row ran:

> **If ≥ 1/6 controls pass.** R4(i)'s hypothesis is confirmed: PAR at body
> 384 with `k_hi` = 16 **was miscalibrated for ~30M**. … the
> 3/4-versus-0/6 contrast at `k_hi` = 16 is then **at least in part a
> range-calibration artifact rather than an architecture contrast**, and
> §A9.3's licensed sentence must be restated to say so. A sixth
> over-reach joins §A8.5's five: *that the control's 0/6 measured an
> architecture's inability rather than a task range outside its
> resolution.*

`par_shrink_s5` passed the criterion at it = 35500 (two consecutive gates
≥ 0.9 at 35000 = 0.9805 and 35500 = 1.0000), consolidated to 37500,
`censored=False`. The antecedent is met.

## 2. Verification carried out before this draft was written

- **Config identical to the failing control except the one axis.**
  `model=gptrope`, `mult=32`, `norm=denom`, `data=par`,
  `par_curriculum=True`, default breaks (6000/18000),
  `par_running_frac=0.0`, `cap=48000`, `lr=2e-3`, `batch=16`,
  `block=512`, `gate_n=256`, `gate_every=500`, `seed_init=seed_data=5`.
  Only `par_k_hi` differs: 16 → 8.
- **Not a shortcut.** The audited family ceiling on the shrink cells is
  **0.5117** (`par_shrink_shortcuts.py`, refit on the shrunk law).
  `gate_par` is a min over four adjacent-parity cells and reached
  **1.0000**; no member of the audited family can do that.
- **Not a pool change.** k = 3, 4, 7, 8 eval pools are the committed,
  byte-identical ones pinned in `test_tasks.py::test_par_eval_pool_bytes`.
- **A genuine acquisition, not a lucky read.** `k7` was the binding cell,
  flat at 0.000 while k3/k4/k8 sat ≥ 0.98 from it = 33000, then climbed
  0.000 → 0.133 (34500) → 0.980 (35000) → 1.000 (35500).
- **Matched-seed pair.** `par_curr_s5` at `k_hi` = 16 — same `seed_init`,
  same `seed_data`, same recipe — did **not** pass. The wave yields six
  such pairs.

## 3. Proposed restatement

§A9.3's current licensed sentence, in force:

> Under a fixed 48k training horizon and an identical k-curriculum — a
> curriculum selected from a BDH observation, with no comparably-tailored
> control-favourable recipe ever designed or searched for — the BDH arm
> exhibited first passage through the pre-registered PAR acquisition
> criterion in **3 of 4** seeds versus **0 of 6** matched controls; the
> one-sided exact comparison gives **p = 0.0333**. Two pre-registered
> control-remediation strategies each failed in 0/2 seeds, **and a third
> (R4(i)'s shrink-the-task axis) is named by the pre-registration and has
> not been run.**

Proposed replacement:

> Under a fixed 48k training horizon and an identical k-curriculum — a
> curriculum selected from a BDH observation, with no comparably-tailored
> control-favourable recipe ever designed or searched for — the BDH arm
> exhibited first passage through the pre-registered PAR acquisition
> criterion in **3 of 4** seeds versus **0 of 6** matched controls **at
> `k_hi` = 16**; the one-sided exact comparison gives **p = 0.0333**.
> All three pre-registered control-remediation strategies have now been
> run. Doubling the warm and raising `running_frac` each failed 0/2.
> **The third — R4(i)'s shrink-the-task axis, `k_hi` 16 → 8 — did not
> fail: `[x/6]` matched controls acquired the criterion at the shrunk
> range, including at least one seed whose `k_hi` = 16 twin did not.**
> The `k_hi` = 16 contrast is therefore **confounded with task range**.
> How much of it range explains is not established by this wave.

### 3a. Two wording constraints the coordinator imposed on this draft

**(i) Say "confounded", not "how much".** The wave establishes that the
`3/4` vs `0/6` contrast is confounded at least partly by task/curriculum
range. It does **not** establish what fraction range explains. Any
sentence implying a decomposition is unsupported until the balanced 2×2
runs.

**(ii) Do not call it a "range-calibration artifact".** That phrase reads
as an *evaluation* problem — as if the same trained model were merely
scored on the wrong cells. It is stronger and more interesting than that.
`k_hi` enters the **training law** (`par_stage_v1`'s ramp), so changing it
changes the optimisation trajectory, not just the tested range. The
matched pair says so directly:

> `k_hi=16` → same seed, same data → trapped → FAIL
> `k_hi=8`  → same seed, same data → basin escape → PASS

**Changing the task range changed the optimisation outcome.** And
`par_shrink_s4` reaching 1.0000 on every cell individually while never
holding them together shows this is not a representational-capacity
threshold. It is attractor residence.

### 3b. What the rate CANNOT establish at this n — computed before the last row landed

The frozen §4 rule fires on **≥ 1/6**. That is an **existence** test, not
a rate test, and the distinction is load-bearing for the sentence filed.
Exact one-sided tests against the matched `k_hi` = 16 control cell
(`par_curr_s0..s5`, 0/6):

| `k_hi`=8 control rate | one-sided exact p vs 0/6 | |
|---|---:|---|
| 1/6 | **0.5000** | not significant |
| 2/6 | **0.2273** | not significant |
| 3/6 | **0.0909** | not significant |
| 4/6 | 0.0303 | first rate that reaches p < 0.05 |

**At six seeds per range, no observable outcome below 4/6 establishes a
rate difference.** For reference, the phase's confirmatory comparison
(BDH 3/4 vs control 0/6 at `k_hi` = 16) gives p = 0.0333.

So the restatement rests on **three things, of decreasing strength**, and
must not be written as though it rests on the strongest:

1. **Existence (strong).** A matched control acquired the criterion at
   `k_hi` = 8. Across every `k_hi` = 16 control row on disk — six matched
   plus two doubled-warm — none ever did, at any seed, under any of the
   three remediation recipes. If range were irrelevant, that asymmetry
   has no explanation.
2. **The matched-seed pair (suggestive).** `s5` fails at 16 and passes at
   8 with identical `seed_init`/`seed_data`. **n = 1 pair.** It is
   consistent with a range effect and equally consistent with the
   acquisition lottery this family has documented since vg1.
3. **The rate (not established).** Whatever `[x/6]` turns out to be, it
   does not differ significantly from 0/6 at this n.

**Therefore the filed sentence should say the contrast is confounded with
task range and that a matched control can acquire at the shrunk range —
and should NOT say the control's rate is higher at `k_hi` = 8.** The
second claim is unsupported and this wave cannot support it.

## 4. The sixth over-reach, as §4 requires it be named

Joining §A8.5's five:

> **(6)** *That the control's 0/6 at `k_hi` = 16 measured an
> architecture's inability, rather than an optimisation outcome that the
> task range itself moves.* It did not: the same recipe, at the same
> horizon, with the same seeds, escapes the shortcut attractor and
> acquires the criterion at `k_hi` = 8.

## 5. What does NOT change, and must be said in the same breath

- **The BDH result is untouched.** BDH's 3/4 at `k_hi` = 16 stands, and
  its 2/2 at `k_hi` = 8 — acquired within one gate of k = 8 entering the
  curriculum at 16500 — is a task-validity observation, not a comparative
  one. Nothing here says BDH is worse.
- **The §A6.4 provenance clause survives intact and is now *more*
  load-bearing, not less.** The curriculum was selected from a BDH
  observation. This wave shows the *task range* was also mis-set for the
  control. Two independent ways the instrument favoured one arm, not one.
- **No reverse claim is licensed.** There is no matched BDH-vs-control
  comparison at `k_hi` = 8: the two BDH rows are non-gating task-validity
  rows by construction and enter no comparative statistic. A comparison
  at the shrunk range would need its own amendment and its own seeds.
- **This does not vacate the phase.** It converts a comparative claim
  into a scoped one. The honest reading is that PAR at `k_hi` = 16
  discriminates *something* between the arms, and part of what it
  discriminates is where each arm's count resolution sits relative to the
  task's range.

## 6. What the coordinator must decide

1. Whether to file this restatement, or a different one.
2. Whether the R3 trigger takes the feasibility reading (lever
   discharged) or the remediation reading (this is an exploratory row set
   and no lever is discharged) — see
   `results/p8/prereg/par_shrink.md` §1 and §6. **The restatement above
   is worded to hold under either**, because it reports what was measured
   rather than which lever it discharged.
3. Whether §3b changes the disposition. If the coordinator judges an
   existence result insufficient to restate §A9.3, the alternative is to
   record the wave as run, report the existence result, and leave the
   licensed sentence standing with the third lever now marked *run, one
   control acquired, rate not established*. That is a defensible reading
   of the same data and it is the coordinator's call, not mine.
4. Whether a matched BDH arm at `k_hi` = 8 is worth buying. It is cheap
   (~$1.50, or ~2 GPU-hours locally) and it is the only thing that would
   turn this from "the control can count at 8" into a comparison at the
   shrunk range.
