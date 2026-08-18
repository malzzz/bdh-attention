# vg4 verdict — the four named levers, all pre-registered, all resolved

2026-08-18. Spec `p8ops/specs/vg4_levers.json` (12 rows), pre-registration
`task_designs.md` Amendments 3/4/5 with corrections §A3C/§A4C/§A5C,
Amendment 6, **Amendment 7** (the FF one-shot re-cut) and **Amendment 8**
(H1's third state). 12/12 rows complete, 0 failures, 6/6 instances
anchored clean, ~$3. Every row's science and checkpoint is in three
failure domains.

**Headline: PAR entered CONTROL-INVERTED CALIBRATION with a pre-specified
p = 0.0333 — a calibration state that licenses a comparative observation
and nothing else: no capability claim, **no 8B unlock** (the 8B PAR
column stays BLOCKED), and no rate beyond the measured one. The FF
curriculum arm closed permanently; both PAR control remedies are
exhausted; and U's R8b obligations are discharged with every
classification reproducing.**

Every lever this wave carried was named in a pre-registration *before* the
wave existed. None was invented after seeing a number, and none remains
open — which is why this verdict closes more than it opens.

---

## 1. PAR comparative — the wave's result

Four additional k-curriculum **control** seeds, all censored:

| row | final `gate_par` | max |
|---|---|---|
| `par_curr_s2` | 0.0000 | 0.3984 |
| `par_curr_s3` | 0.0000 | 0.0000 |
| `par_curr_s4` | 0.0000 | 0.4219 |
| `par_curr_s5` | 0.0000 | 0.4258 |

With vg3's s0/s1 the control arm is **0 of 6**. Config identity verified
rather than assumed: all six agree on every logged key — model, mult,
norm, data, `par_curriculum`, `par_k_hi`, `par_running_frac`,
`par_stage_breaks`, cap, lr, `lr_horizon`, batch, block, gate cadence,
gate n, recipe — differing only in seed. The BDH arm differs on exactly
`model` and `norm`, the intended contrast.

**Against BDH's 3 of 4, the one-sided exact test (Fisher/hypergeometric,
conditioning on the margins) gives C(4,3)·C(6,0)/C(10,3) = 4/120 =
p = 0.0333.**

**Pre-specified, and git proves it.** `p8ops/specs/vg4_levers.json` at
`f145341` (2026-08-17 17:56:04 -0700) states verbatim *"3/4 vs 0/5 gives
p=0.048, vs 0/6 gives p=0.033"*; every vg4 row header records a later
commit (`c49b8cd`, `02de8bc`). The count was fixed before any row ran, all
four were launched, all four were observed. This is not a p-value found by
adding controls until one appeared.

Amendment 8 promotes CONTROL-INVERTED from a description to a defined
state with six entry conditions; §A8.3 records PAR meeting all six. The
licensed sentence, and only it:

> Under a fixed 48k training horizon and an identical k-curriculum, the
> BDH arm exhibited first passage through the pre-registered PAR
> acquisition criterion in **3 of 4** seeds versus **0 of 6** matched
> controls; the one-sided exact comparison gives **p = 0.0333**. Two
> pre-registered control-remediation strategies each failed in 0/2 seeds.

§A8.5's four named over-reaches stand, including that 6 588 928 vs
9 762 816 parameters does **not** establish less working capacity — BDH
carries a per-head Hebbian state (N = mult x 128 = 4096 at mult-32, a
config fact from the run headers rather than a measured quantity) with no
parameter-count analogue in the control.

## 2. Both PAR control remedies are exhausted

| lever | filed by | seeds | result |
|---|---|---|---|
| Arm-A: double the warm (breaks 6k/18k → 12k/24k) | R5, from case (i) on both vg3 controls | `par_warm2_s0` max 0.2695, `par_warm2_s1` max 0.0352 | **0/2** |
| Arm-B: `running_frac` 0.5 → 0.75 | R4, from arm-level LOW | `par_rp75_s0` max 0.1094, `par_rp75_s1` max 0.3906 | **0/2** |

Arm-B is the sharper null: `G = 0.5273` on **every** RP row at both 0.5
and 0.75 — the identical LOW/constant-even phenotype. More of the
diagnosed-deficient supervision moved the control no distance at all.
Arm-A is worse than null on one seed: `par_warm2_s0`'s maximum (0.2695)
is below what several standard-warm controls reached.

Per §A8.6 this exhausts the **pre-registered** remedy set, not the remedy
space. Any future control remedy that fires exits CONTROL-INVERTED and
withdraws the comparative claim.

## 3. FF — the curriculum arm is closed, permanently

Amendment 7 authorised exactly one re-cut (S1 20k→28k, ~304k→~426k
supervised answers) with the rider that F1 again closes the arm.

| row | LEVEL | base | RISE | class |
|---|---|---|---|---|
| `ff_recut_s0` | 0.1289 | 0.0078 | +0.1211 | **F1** |
| `ff_recut_s1` | 0.1680 | 0.0078 | +0.1602 | **F1** |

`ff_recut_s0` classifies F1 and `ff_recut_s1` classifies F1, so the arm
classification is **F1** ⇒ the rider fires and **the curriculum lever
closes**. FF inherits U's diagnosis per §A4C.1 clause 6.

Two details that matter for how this is read. The longer S1 *did* move the
surface (0.1289/0.1680 against vg3's 0.1406/0.1211, and `s1`'s RISE is the
largest yet at +0.1602) — a training intervention changed behaviour
without producing the hypothesised mechanism. And both rows again reach F1
**via RISE with LEVEL below the query-blind envelope 0.1797**, so
§A4C.1's "a keyed circuit exists" prose does **not** attach to them.

Because exactly one re-cut was authorised in advance, there is no room to
keep stretching S1 until a seed crosses 0.1797. **FF has not "almost
passed." That branch is finished.**

## 4. U — R8b discharged, every classification reproduced

| row | seed 0 L-inf | seed 1 L-inf | classification |
|---|---|---|---|
| `u_diag_curr` / `u_diag_curr_s1` | 0.040 | 0.043 | not drifting, both |
| `u_diag_mix` / `u_diag_mix_s1` | 0.111 | 0.154 | **drifting**, both |

Both original classifications replicate across initialisation, so the
R8b partial move rests on a reproducible treatment-specific distinction
rather than jitter around the 0.10 bar — which matters because mix's
0.111 sat close to it and the rider puts the noise floor at ~0.025.

All three obligations are now discharged: repeat seeds (this wave),
load-sweep of the drifting rows (`mix_s0` at `c6d28e7`, `mix_s1` here),
decomposition of the drifting rows (`mix_s0`, `evaldist_s0`, `mix_s1`).
**Every U row re-scored classifies L0** on both informative cells.

The decompositions say what the drift *is*: lateral within the key-blind
family, not motion toward the task. `u_diag_mix_s1` is the extreme —
mean P(gold) 0.033, an unrelated in-episode value emitted 55.7% of the
time on latest-probes, and, uniquely among all rows scored, **non-zero
out-of-episode nonce emission** (0.183 / 0.112 / 0.206). The mix recipe
does not merely fail to teach retrieval; it degrades the model's
restriction to in-episode candidates.

Nothing here closes a U axis (R8b forbids it), and R10(a) continues to
hold from vg3: the vg1/vg2 basis and the 8B U-column block resting on it
are affirmatively preserved.

## 5. Where the phase stands

- **PAR**: CONTROL-INVERTED. Comparative observation licensed at
  p = 0.0333; the 8B PAR column stays BLOCKED; C-iii still fails on both
  clauses (0.75 < 0.80, and the curriculum is definitionally
  hand-designed). Both filed control remedies spent.
- **FF**: economics closed at the §A3 protocol recipe (vg3); curriculum
  closed by rider (here). Both filed levers spent. The instrument defect
  — the criterion bar sitting inside its own audited bounded family —
  remains FF's finding with the longest reach, and is untouched by this
  wave.
- **U**: no axis closed, no lever fired, obligations discharged,
  classifications reproducible.
- **C-ii**: axis-1 not met (vg3).
- **Every pre-registered lever across all three families is now spent.**
  That is the honest summary of Phase 8's remedy programme, and it is why
  the next decision is a phase-level one rather than another wave.

## 5b. Two disclosed limitations that bear directly on this wave

Both are live here rather than deferred, and each cuts against a
conclusion above.

- **§A3C2.8 L3 — the completed key-blind family is still an
  enumeration.** §4's centrepiece is the R8b drift classification, whose
  statistic is a *minimum* L-inf distance to that family. Adding a member
  can only shrink a minimum, so a query-blind readout found later could
  turn DRIFTING into non-drifting. The reproducibility across seeds
  (0.111/0.154 and 0.040/0.043) makes a *noise* explanation unlikely; it
  does nothing about an *incompleteness* explanation.
- **§A5C2.9 L3 — the `gate_par_run` HIGH/MIDDLE/LOW reduction is a
  choice, not a calibration.** §2's Arm-B null is read through that
  reduction (`G = 0.5273` ⇒ LOW). These are still the first Arm-B rows
  ever run, and L3's obligation to re-state the reduction against their
  own trajectory before a second reading is **not** discharged by this
  wave. The Arm-B checkpoints that re-statement would want were lost in
  the vg3 teardown (`ops_incidents.md`), so discharging it needs fresh
  rows.

## 6. Ops

6/6 instances anchored PASS, zero lemons — the strict host filter
(`reliability>0.99`, `inet_down>600`, `inet_up>200`,
`direct_port_count>=4`, two known-bad machines excluded) held where the
default query gave 3 lemons in 7. One host IP remapped mid-wave
(`1.193.136.233` → `1.193.137.175`), stranding three workers that had
already completed; caught by re-resolving rather than by inference, and
now guarded by `p8ops/vast_resolve.py`. Teardown used
`p8ops/drain_fleet.sh`: 11/11 files verified per instance on the first
attempt, artifact gate 0/12 → 12/12, mirrored to both legs before any
destroy.
