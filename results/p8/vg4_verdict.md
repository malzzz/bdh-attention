# vg4 verdict — the four named levers, all pre-registered, all resolved

2026-08-18. Spec `p8ops/specs/vg4_levers.json` (12 rows), pre-registration
`task_designs.md` Amendments 3/4/5 with corrections §A3C/§A4C/§A5C,
Amendment 6, **Amendment 7** (the FF one-shot re-cut), **Amendment 8**
(H1's third state), **Amendment 9** (which withdraws PAR's entry to it)
and **Amendment 10** (the sentence PAR may state today). 12/12 rows complete, 0 failures, 6/6 instances
anchored clean, ~$3. Every row's science and checkpoint is in three
failure domains.

> **CORRECTED 2026-08-18 after adversarial review — see Amendment 9.**
> The first version of this verdict claimed PAR entered Amendment 8's
> promoted CONTROL-INVERTED state. **It did not**: entry clause (e)
> requires every pre-registered control remedy to be exhausted, and
> §A5.7 R4(i)'s continuation names one that this wave's own result
> triggers and which has not been run. §7 lists every correction.

**Headline: PAR's control arm is now 0/6 against BDH's 3/4, a
pre-specified exact p = 0.0333 — but the comparative claim stays
unlicensed, and PAR remains in Amendment 6's descriptive
CONTROL-INVERTED CALIBRATION rather than Amendment 8's promoted state,
because a third pre-registered remedy (R4(i)'s shrink-the-task axis) is
named and unrun. The 8B PAR column stays BLOCKED. The FF curriculum arm
closed permanently; U's R8b obligations are discharged with every
classification reproducing.**

Every lever this wave carried was named in a pre-registration *before* the
wave existed, and none was invented after seeing a number. One
pre-registered lever does remain open — R4(i)'s shrink-the-task axis,
triggered by this wave's own Arm-A result (§2).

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
rather than assumed: all six agree on every logged **config** key —
model, mult, norm, data, `par_curriculum`, `par_k_hi`,
`par_running_frac`, `par_stage_breaks`, cap, lr, `lr_horizon`, batch,
block, gate cadence, gate n, recipe — differing only in seed. They do
differ on `git`, `driver`, `host` and `uuid` (four shas across the six),
which the first version's "every logged key" wrongly implied they did
not. The code delta is verified inert for this comparison: `par_stage_v1`
and `ff_stage_v1` at `4f6706d` and at HEAD agree at every step from 0 to
48000 inclusive at k_hi=16 with the shipped breaks (0 mismatches), and the `train.py` delta
is header/validation plus threading the same constants through as
arguments. The BDH arm differs on exactly
`model` and `norm`, the intended contrast.

**Against BDH's 3 of 4, the one-sided exact test (Fisher/hypergeometric,
conditioning on the margins) gives C(4,3)·C(6,0)/C(10,3) = 4/120 =
p = 0.0333.**

**Pre-specified, and git proves it.** `p8ops/specs/vg4_levers.json` at
`f145341` (2026-08-17 17:56:04 -0700) states verbatim *"3/4 vs 0/5 gives
p=0.048, vs 0/6 gives p=0.033"*; every vg4 row header records a later
commit (`c49b8cd`, `2e986e2`, `02de8bc` — the first version named only two of the three). The count was fixed before any row ran, all
four were launched, all four were observed. This is not a p-value found by
adding controls until one appeared.

Amendment 8 promotes CONTROL-INVERTED from a description to a defined
state with six entry conditions. **§A8.3 claimed PAR met all six;
Amendment 9 withdraws that** — clause (e) is false (§2). PAR therefore
states §A10.2's sentence, not §A9.3's, which binds only a future entrant:

> Under a fixed 48k training horizon and an identical k-curriculum — a
> curriculum **selected from a BDH observation**, with no
> comparably-tailored control-favourable recipe ever designed or searched
> for — 3 of 4 BDH initialisations exhibited first passage through the
> pre-registered PAR acquisition criterion (Wilson 95% [0.301, 0.954]),
> against 0 of 6 config-identical transformer controls; the one-sided
> exact comparison gives **p = 0.0333**. Two pre-registered control
> remedies failed at 0/2 each and a third, R4(i)'s shrink-the-task axis,
> is named by the pre-registration and has **not been run**. The
> comparative capability claim remains **unlicensed** (§A6.4 provenance),
> the 8B PAR column remains **BLOCKED**, and C-iii remains failed on both
> clauses.

§A8.5's over-reach list — five with §A9.3's addition — stands, including that 6 588 928 vs
9 762 816 parameters does **not** establish less working capacity — BDH
carries a per-head Hebbian state (N = mult x 128 = 4096 at mult-32, a
config fact from the run headers rather than a measured quantity) with no
parameter-count analogue in the control.

## 2. Both *filed* PAR remedies failed — but a third is named and unrun

| lever | filed by | seeds | result |
|---|---|---|---|
| Arm-A: double the warm (breaks 6k/18k → 12k/24k) | R5, from case (i) on both vg3 controls | `par_warm2_s0` max 0.2695, `par_warm2_s1` max 0.0352 | **0/2** |
| Arm-B: `running_frac` 0.5 → 0.75 | R4, from arm-level LOW | `par_rp75_s0` max 0.1094, `par_rp75_s1` max 0.3906 | **0/2** |

Arm-B is the sharper null: `G = 0.5273` on **every** RP row at both 0.5
and 0.75 — the identical LOW/constant-even phenotype on the deciding statistic.

§A5C2.4 binds a fuller report per Arm-B row, which the first version
omitted (`gate_par` max was given instead — a different key):

| row | G | Gmax | final read | span s1–s4 |
|---|---|---|---|---|
| `par_rp75_s0` | 0.5273 | 0.5273 | 0.5273 | 0.5152 / 0.4839 / 0.4688 / 0.6406 |
| `par_rp75_s1` | 0.5273 | **0.5547** | 0.5273 | 0.5152 / 0.4839 / 0.4688 / 0.6406 |
| `par_rp_s0` (vg3) | 0.5273 | 0.5273 | 0.4727 | 0.4848 / 0.5161 / 0.5312 / 0.3594 |
| `par_rp_s1` (vg3) | 0.5273 | **0.5469** | 0.5352 | 0.5303 / 0.5000 / 0.4688 / 0.6406 |

Two Gmax values sit above the §A5C2.5 rider's 0.5354 family max
(0.5547 and 0.5469 — roughly 5 and 3 episodes at n=256, so plausibly
noise, but stated rather than smoothed). Accordingly "moved the control
no distance at all" is too absolute: the deciding statistic G is
identical across all four rows, while the per-row maxima are not.
The first version called Arm-A "worse than null on one seed" by comparing
`par_warm2_s0`'s max against *pooled* control maxima from different
seeds. **At matched seeds it reverses**: the doubled warm moved things up
on both (`gate_par` max 0.0820→0.2695 and 0.0273→0.0352; M34, the
statistic R4/R5 actually specify, 0.1250→0.4023 and 0.0352→0.0469).
Nothing there is significant, but the honest statement is "no
significant movement", not "worse".

**This does NOT exhaust the pre-registered remedy set** — the first
version of this section said it did, and Amendment 9 withdraws that.
Both Arm-A rows are case (i) under §A5C2.2 (M34 0.4023 and 0.0469, both
< 0.60; MED34 0.0000 on each), and R4(i)'s continuation is explicit: *"if
a doubled warm also never moves {3,4}, PAR at body 384 is miscalibrated
for ~30M and the shrink-the-task axis of R3 is invoked."* That axis —
k_hi 16 → 8 on cells {3,4,7,8} — is **named by the pre-registration and
has not been run.**

R5 also pre-priced Arm-A as under-powered before it ran (§A5.3: warm
≈72k supervised answers, doubled ≈145k, against a ≈286k first-movement
precedent), so its null was the expected outcome rather than an
informative one.

## 3. FF — the curriculum arm is closed, permanently

Amendment 7 authorised exactly one re-cut (S1 20k→28k, ~304k→~426k
supervised answers) with the rider that F1 again closes the arm.

| row | LEVEL | base | RISE | class |
|---|---|---|---|---|
| `ff_recut_s0` | 0.1367 | 0.0078 | +0.1289 | **F1** |
| `ff_recut_s1` | 0.1602 | 0.0078 | +0.1523 | **F1** |

Read at **it = 28000**, each row's own S1 end. The first version read them
at it = 20000 — the shipped constant — which `p8diag/ff_s1end.py`
defaulted to regardless of a row's `ff_stage.breaks`. At it = 20000 both
schedules have had *identical* training, so that reading could not measure
the re-cut at all. The tool now reads each row's own breaks.

`ff_recut_s0` classifies F1 and `ff_recut_s1` classifies F1, so the arm
classification is **F1** ⇒ the rider fires and **the curriculum lever
closes**. FF inherits U's diagnosis per §A4C.1 clause 6.

Two details that matter for how this is read. **The claim that the longer
S1 moved the surface is withdrawn**: at the correct step the comparison
against vg3 is 0.1367 vs 0.1406 (down) and 0.1602 vs 0.1211 (up) — mixed,
with no evident effect. (`s1`'s RISE of +0.1523 is still the largest of
the four, so that ranking survives.) And both rows again reach F1
**via RISE with LEVEL below the query-blind envelope 0.1797**, so
§A4C.1's "a keyed circuit exists" prose does **not** attach to them.

Because exactly one re-cut was authorised in advance, there is no room to
keep stretching S1 until a seed crosses 0.1797. **FF has not "almost
passed." That branch is finished.**

## 4. U — R8b obligations discharged; the repeated classifications reproduced

| row | seed 0 L-inf | seed 1 L-inf | classification |
|---|---|---|---|
| `u_diag_curr` / `u_diag_curr_s1` | 0.040 | 0.043 | not drifting, both |
| `u_diag_mix` / `u_diag_mix_s1` | 0.111 | 0.154 | **drifting**, both |

Both *repeated* classifications replicate across initialisation. **The
trigger set is not fully covered**: R8b was triggered by `evaldist_s0`
(0.144) and `mix_s0` (0.111), and only `mix` received a repeat seed —
§A3C.3 scopes the obligation to `curr` and `mix`, which the spec
followed, but it leaves the row furthest above the bar unreplicated. So
the reproducibility statement covers `curr` and `mix`, not the trigger
set. With the rider's ~0.025 noise floor, `mix_s0`'s 0.111 sits inside
that floor of the 0.10 bar; the "not jitter" reading is carried by
`mix_s1`'s 0.154.

All three obligations are now discharged: repeat seeds (this wave),
load-sweep of the drifting rows (`mix_s0` at `c6d28e7`, `mix_s1` here),
decomposition of the drifting rows (`mix_s0`, `evaldist_s0`, `mix_s1`).
**Every U row re-scored classifies L0** on both informative cells.

The decompositions say what the drift *is*: lateral within the key-blind
family, not motion toward the task. `u_diag_mix_s1` is the extreme —
mean P(gold) 0.033 (unweighted over all six cells x three splits), and on
cell K=3 R=1 an unrelated in-episode value emitted 55.7% of the time with
**non-zero out-of-episode nonce emission** (0.183 / 0.112 / 0.206). The
first version called that nonce emission unique to this row; it is not —
`u_diag_mix_s0` also emits out-of-episode nonces on all six cells (summed
0.781 against `mix_s1`'s 2.594), while `base_s2` and `evaldist_s0` emit
none. **The correction strengthens the point**: degraded in-episode
restriction is a reproducible property of the *mix recipe* across both
seeds, not one row's curiosity.

Nothing here closes a U axis (R8b forbids it), and R10(a) continues to
hold from vg3: the vg1/vg2 basis and the 8B U-column block resting on it
are affirmatively preserved.

## 5. Where the phase stands

- **PAR**: remains in Amendment 6's *descriptive* CONTROL-INVERTED
  CALIBRATION — **not** Amendment 8's promoted state, whose entry
  Amendment 9 withdrew. The comparative capability claim stays
  **unlicensed** (§A6.4 provenance); the exact comparison stands at
  p = 0.0333; the 8B PAR column stays BLOCKED; C-iii still fails on both
  clauses (0.75 < 0.80, and the curriculum is definitionally
  hand-designed). Two filed remedies spent, **one named and unrun**.
- **FF**: economics closed at the §A3 protocol recipe (vg3); curriculum
  closed by rider (here). Both filed levers spent. The instrument defect
  — the criterion bar sitting inside its own audited bounded family —
  remains FF's finding with the longest reach, and is untouched by this
  wave.
- **U**: no axis closed, no lever fired, obligations discharged. The
  *repeated* classifications reproduce (`curr`, `mix`); the trigger set
  is not fully covered — `evaldist_s0`, the row furthest above the drift
  bar, was never given a repeat seed.
- **C-ii**: axis-1 not met (vg3).
- **Not every pre-registered lever is spent** — the first version of
  this verdict said so and Amendment 9 withdraws it. U and FF are spent;
  **PAR has one named, unrun lever left: R4(i)'s shrink-the-task axis
  (k_hi 16 → 8, cells {3,4,7,8})**, triggered by this wave's own Arm-A
  result. That is the cheapest remaining experiment in the phase and it
  is the one the pre-registration points at.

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

## 7. Corrections after adversarial review

Four blocking findings, all confirmed by my own recomputation, all
applied. The arithmetic was never wrong — p = 0.0333, the 3/4 and 0/6
counts, the re-score chain, the G reduction, the U L-infs and the
pre-specification timeline all reproduced exactly. **The defects were in
warrant and in reporting.**

1. **The state entry is withdrawn** (Amendment 9). Clause (e) requires
   every pre-registered control remedy exhausted; R4(i)'s continuation
   names one — shrink-the-task, k_hi 16 → 8 — that this wave's own Arm-A
   result triggers and which is unrun. PAR remains in Amendment 6's
   descriptive state.
2. **§A8.1's argument was circular**, and the sentence it credited to
   Amendment 6 is actually from a *results* document written later. The
   pre-registration's real reason for withholding the comparative claim
   (§A6.4 provenance) was never discharged and is conceded in §A8.7.
3. **The licensed sentence now carries its provenance clause**, per
   §A6.4's binding requirement, plus a fifth named over-reach: that this
   is a comparison between two architectures rather than between an
   architecture and a recipe chosen to suit it. A confirmation pass then
   found that §1 still quoted the *superseded* sentence while this ledger
   claimed otherwise — a ledger that overstates what was applied is worse
   than none, because it certifies the block above it. Amendment 10 names
   which sentence PAR may state today (§A10.2) versus which binds a
   future entrant (§A9.3), and §1 now quotes the former.
4. **The FF rows were classified at the wrong step.** `ff_s1end.py`
   defaulted to the shipped `FF_S1_END` = 20000 and ignored each row's
   own `ff_stage.breaks`; at it = 20000 both schedules have had identical
   training. Re-read at 28000 the classification survives (F1/F1, both
   below QB 0.1797) but the "longer S1 moved the surface" claim does not.
   The tool now reads each row's own breaks; vg3 rows are unchanged.

Also corrected: the out-of-episode-nonce claim (not unique to `mix_s1` —
`mix_s0` does it too, which *strengthens* the recipe-level reading); the
pooling standard ("every logged **config** key", with the code-equivalence
proof stated); Arm-A's "worse than null" (reverses at matched seeds);
U's reproducibility scope (the trigger set is not fully covered); and the
git sha enumeration.

**Filed open, not fixed here**: §A8.6's exit clause is incoherent — it
returns a family to CONTROL-VALID while claiming the comparative claim is
withdrawn, though §A8.2 defines CONTROL-VALID as the state that
*licenses* comparison, and "fires" is undefined. It is a defect in a
**standing** rule (§A6.6 makes the state available to U and FF), so it is
recorded in §A10.4 and must be repaired before any family attempts entry.
The §A5C2.4 Gmax figures above the family max (§2) are reported rather
than resolved.

**What survived the attack unchanged**: p = 0.0333 and its pre-specified
provenance; 0/6 and 3/4 from the jsonls with every passer a genuine
two-consecutive-read fire; "the BDH arm differs on exactly `model` and
`norm`" (exactly true on a full arg diff); G = 0.5273 on all four RP
rows; every §4 L-inf; all four load-sweeps L0; the FF closure itself.
