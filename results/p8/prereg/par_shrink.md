# PAR shrink-the-task — pre-registration (P8 tail, the last named lever)

Frozen before any row of this wave ran. Discharges the obligation
Amendment 9 §A9.1 re-opened: *"R3's shrink-the-task axis is therefore
invoked — a pre-registered, named, unrun lever (k_hi 16 → 8, cells
{3,4,7,8})."*

This is a **Phase-8 lever**, run after `fable-phase8` was frozen at
`bcd3dda`. The frozen branch stays frozen; this wave lands on
`fable-phase9` and closes a Phase-8 obligation rather than opening a
Phase-9 one. `P8_DESIGN.md` is not edited.

---

## 1. The trigger, and the ambiguity in it — disclosed before launch

**What fired it.** §A5.7 R4(i), un-superseded, quoted verbatim in
Amendment 9:

> **(i)** no seed leaves the {3,4} floor by it=6000 ⇒ **double the warm**
> … **if a doubled warm also never moves {3,4}, PAR at body 384 is
> miscalibrated for ~30M and the shrink-the-task axis of R3 is invoked.**

Both doubled-warm rows are case (i): `par_warm2_s0` M34 = 0.4023,
`par_warm2_s1` M34 = 0.0469, both < 0.60, MED34 = 0.0000 on each.
The antecedent holds.

**The ambiguity.** R4(i)'s continuation invokes *"the shrink-the-task
axis of R3"*, and R3 (task_designs.md:2978) carries its own
criterion-side condition:

> Both arms 0/2 **and** `gate_par_run` HIGH (≥ 0.9) **and** … on some row
> of the wave, **`m78` ≥ 0.9 at two consecutive gates while `m1516` ≤
> 0.6**.

Measured across every PAR row on disk (`par_shrink_trigger.md`):

| arm | rows | max `M78` | R3 criterion-side met |
|---|---|---|---|
| control (`par_curr_s0..s5`, `par_warm2_s0..s1`) | 8 | **0.5273** | **no, on any row** |
| BDH (`par_curr_bdh_pilot/s1/s2/s3`) | 4 | 1.0000 | **yes, on all four** |

So the condition is met **only on BDH rows**, and `gate_par_run` was
**LOW** (G = 0.5273), not HIGH. Two readings exist and the
pre-registration does not disambiguate them:

- **Feasibility reading** — the condition exists to show the new top
  cells are reachable at all ("a redesign whose new top cells the model
  already fails buys nothing"). BDH at `m78` = 1.000 shows {7,8} is
  learnable at ~30M under this recipe. Condition met; shrink licensed.
- **Remediation reading** — the lever remediates the *control*, so the
  demonstration must come from the arm being remediated. Not met; the
  shrink is contraindicated.

**Ruling for this wave, stated before data.** The wave runs, under the
feasibility reading, for a reason that is itself pre-registered: under
the remediation reading R3's shrink branch is **unreachable by
construction** — it can only ever be invoked when the control is failing,
and a failing control can never supply `m78` ≥ 0.9. A clause that can
never fire is a misreading of the clause. R4(i)'s continuation is also
un-superseded and unconditional in its own text (§A5C2.5: an unnamed
clause binds as filed).

**R3's naming requirement is discharged here:** the row tag whose `m78`
triggered the branch is **`par_curr_bdh_s1`** (`m78` = 1.000 at it =
17000 and 0.996 at 17500, two consecutive gates, with `m1516` = 0.000 at
both). It is a **BDH** row. That is the disclosure, not a footnote: a
control-remediation lever is being fired on a demonstration supplied by
the arm it is not remediating.

**This ruling is scoped to this wave and is not a general precedent.**
If the coordinator prefers the remediation reading, the correct action on
these results is to file them as an exploratory row set with no lever
discharged — the data are the same either way; only the bookkeeping
changes.

---

## 2. Pre-launch obligations (R3's pool-change cost)

R3 requires: *"pool and golden retirement stated up front, fresh SH audit
on the new cells, its own amendment, and the row tag whose `m78`
triggered it named in that amendment."*

**(a) Fresh SH audit on the new cells — DONE, and it passes.**
`results/p8/bench/par_shrink_shortcuts.py` re-runs the committed shortcut
family with the fitted readouts **refit on the shrunk final law**
U{0..8}, because the committed 0.5117 does not transfer: at `k_hi` = 8
the pair {7,8} stops being mid-range and becomes the top of the trained
range.

| pair | `k_hi`=16 (shipped) | `k_hi`=8 (shrunk) | delta |
|---|---|---|---|
| {3,4} | 0.5000 `parity(last-mark-pos)` | 0.5000 `parity(last-mark-pos)` | +0.0000 |
| **{7,8}** | 0.5117 `parity(window-288)` | **0.5117** `parity(window-288)` | +0.0000 |
| {15,16} | 0.5117 `parity(window-288)` | 0.5117 `parity(window-288)` | +0.0000 |

Shrink-cell family max **0.5117** against the 0.9 bar, and below the 0.55
launch-block used by the RP arm. Refitting did **not** strengthen the
fitted classifiers; the winner is a deterministic readout in both laws.
**PASS — not launch-blocked.**

> **⚠ CEILING CORRECTED — see `results/p8/par_shortcut_family_defect.md`.**
> The audited family was **incomplete**: it enumerates suffix windows and
> omits their prefix mirrors. The true criterion-level ceiling at
> `k_hi` = 8 is **0.6138**, not 0.5117 — **above this wave's own 0.55
> launch-block**, so the audit reported PASS where the enlarged family
> gives BLOCKED. No capability conclusion changes (the bar is 0.9 and
> passing rows reach 1.000), but the launch decision rested on a number
> that was too low because the family was not closed.


**(b) Pool and golden retirement — NOT REQUIRED, and this corrects R3's
assumed cost.** R3 calls the shrink "an eval-pool-changing redesign". In
the shipped implementation it is not: `p7/gates.py::par_gate_ks(k_hi)`
returns `{k_hi/2−1, k_hi/2, k_hi−1, k_hi}`, so `par_gate_ks(8)` is
already exactly **(3, 4, 7, 8)** — R3's named cells are what the shipped
function returns. The eval pools are per-`k` and the k = 3, 4, 7, 8 pools
are **already committed and byte-identical**, pinned in
`p7/test_tasks.py::test_par_eval_pool_bytes`. Nothing is retired; what
changes is which cells the criterion reads. No code change is needed for
this wave.

**(c) Amendment** — this document, plus the verdict that will cite it.

---

## 3. Design

One axis moves. `--par-k-hi 8` against the **base** curriculum breaks
(6000/18000), *not* the doubled warm (12000/24000): R4(i)'s continuation
invokes a different axis after the warm doubling failed, and compounding
the two would confound the levers. Everything else is byte-identical to
`par_curr_s*`: `gptrope`, mult 32, denom norm, cap 48000, lr 2e-3,
batch 16, block 512, `--gate-every 500 --gate-n 256`, `--lr-horizon 0`.

**Seeds: 6 controls (seed-init/data 0–5), not 2.** R5 pre-priced Arm-A as
under-powered *before it ran* (§A5.3), and vg4 §2 records that its null
was "the expected outcome rather than an informative one". Repeating a
2-seed arm would repeat that error knowingly. Six matches the existing
control denominator exactly (`par_curr_s0..s5`, 0/6 at `k_hi`=16), so a
null is directly comparable and a positive is rate-estimable.

**Plus 2 BDH rows as a task-validity positive control** (`seed-init` 0–1,
same `k_hi`=8 law). These are **non-gating**: they score no criterion,
enter no comparative statistic, and license no architecture claim in this
wave. Their only job is to answer "does the shrunk task remain acquirable
at all", which is the question a positive control exists to answer. Any
comparative use of them requires a new amendment with its own seeds.

Criterion unchanged: `gate_par` = min over `par_gate_ks(8)` = min(k3, k4,
k7, k8), bar 0.9 at 2 consecutive gates (`CRIT_BAR`/`CRIT_CONSEC`).
Horizon 48000 — R6 binds, no steps are bought.

Cost: 8 rows × ~30 min ≈ **$3** at the wave pricing on record
(vg3par: 5 rows ≈ $1.8).

---

## 4. Reading rule — frozen before results

Report *x*/6 control first passages, against `par_curr_s0..s5` = 0/6 at
`k_hi` = 16.

**If ≥ 1/6 controls pass.** R4(i)'s hypothesis is confirmed: PAR at body
384 with `k_hi` = 16 **was miscalibrated for ~30M**. The consequence is
stated now, before the outcome is known, because it cuts against this
phase's flagship result: the 3/4-versus-0/6 contrast at `k_hi` = 16 is
then **at least in part a range-calibration artifact rather than an
architecture contrast**, and §A9.3's licensed sentence must be restated
to say so. A sixth over-reach joins §A8.5's five: *that the control's 0/6
measured an architecture's inability rather than a task range outside its
resolution.*

**If 0/6.** The shrink-the-task axis is **spent**. PAR's pre-registered
remedy set is then genuinely exhausted — which is what Amendment 8 §A8.6
claimed and Amendment 9 withdrew — and the clause "*and a third (R4(i)'s
shrink-the-task axis) is named by the pre-registration and has not been
run*" closes. The comparative claim keeps its §A6.4 provenance clause
regardless: exhausting the remedy set does not make a BDH-derived
curriculum a neutral instrument.

**Neither outcome licenses a reverse claim.** If controls pass at
`k_hi` = 8, that is not evidence that BDH is worse there; BDH's 2 rows
are task-validity rows by construction and no matched comparison exists
at this scale.

**Censoring.** Any row that does not reach 48000 is reported as censored
with its last gate, and is *not* scored as a failure — the U-family
lesson.

---

## 5. Provenance

- Trigger measurement: `results/p8/par_shrink_trigger.md` (CPU, no GPU).
- Fresh SH audit: `results/p8/bench/par_shrink_shortcuts.py`.
- Spec: `p8ops/specs/par_shrink.json`.
- Committed before launch; the verdict will name this file's commit.

---

## 6. Clarifying note — how §1's ruling should be characterised

*Filed 2026-08-20, after 2 of 8 rows had completed. **It changes no
threshold, no reading rule, no row eligibility, and no outcome
classification** — only the way §1's ruling is described. Everything it
points to was already in this document at commit `3af3fb4`
(2026-08-19 21:52:35 −0700), which precedes the first shrink row's start
(`par_shrink_bdh_s0`, 22:24:33 −0700) by 32 minutes.*

§1 argued the feasibility reading partly on the ground that the
remediation reading makes R3's shrink branch *unreachable by
construction*, i.e. that the original text could not have meant it. That
is a semantic argument about English, and it is the weak version of the
case. A hostile reviewer can argue about it indefinitely; it should not
be load-bearing.

**The correct characterisation, which the record already supports:**

| | status |
|---|---|
| **Original pre-registration** (§A5.7 R4(i) + R3, task_designs.md) | **Ambiguous.** R4(i)'s continuation invokes "the shrink-the-task axis of R3" without restating R3's conjuncts; R3's own criterion-side condition is not met on any control row. Arguably unreachable under the remediation reading. |
| **Amended interpretation, frozen at `3af3fb4` before any shrink row ran** | **Feasibility reading**, with both readings stated, the trigger row named as `par_curr_bdh_s1` and disclosed as a **BDH** row, and the ruling scoped to this wave. |

This is a *defect found, documented, and amended before the relevant new
results were collected* — not a claim that the pre-registration secretly
meant the feasibility reading all along. §1's paragraph beginning "The
wave runs, under the feasibility reading…" should be read as the
amendment's *rationale*, not as an interpretation of the original author's
intent.

The alternative disposition remains open and unchanged: if the
coordinator prefers the remediation reading, these eight rows are filed
as an exploratory row set with **no lever discharged**. The data are
identical either way; only the bookkeeping differs.
