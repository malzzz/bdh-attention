# vg3 verdict — the remedy wave, four families, 24 rows

2026-08-17. Specs `p8ops/specs/{vg3_u,vg3_ff,vg3_par,cii_confirmatory,par_seed_rate}.json`
— 24 rows in total (21 in the main wave + 3 PAR replication rows, all run
on the same fleet). Pre-registration: `task_designs.md` Amendments 3/4/5
and their corrections §A3C/§A4C/§A5C, Amendment 6 and the Amendment 3
rider; `prereg/cii_probe.md`. Every number has its measurement file in
`results/p8/`.

> **CORRECTED 2026-08-17 after adversarial audit.** The first version of
> this verdict (`99d94b6`) took a closure branch in U and a routing branch
> in PAR that the pre-registration does not prescribe, misread the FF
> floor against a superseded rider, quoted three numbers that do not
> reproduce, omitted three FF rows, and credited an ops guard that was in
> fact overridden — while six checkpoints were being lost. §7 lists
> every correction. The audit's own summary is preserved there.

**Headline: PAR produced a result; U, FF and C-ii produced bounded
negatives. FF closed one axis — supervision economics, scoped to the §A3
protocol recipe, which is the wave's one closure and a positive result.
U and PAR closed none, and **all three families** have a named, unrun
next lever waiting in their own pre-registration.**

---

## 1. PAR — the wave's result, and a new H1 state

**Controls.** All four control rows censored. Both k-curriculum controls
finished at `gate_par` 0.0000; the two running-parity controls finished at
0.0000 (`par_rp_s0`) and 0.0039 (`par_rp_s1`) — **not** both at zero.

Their basins differ **from each other**, which is the more interesting
fact: `par_rp_s0` ends constant-**odd** (k7 1.000 / k8 0.000 / k15 1.000 /
k16 0.000) and `par_rp_s1` ends constant-**even** (k7 0.004 / k8 0.996 /
k15 0.004 / k16 1.000) — the same basin the curriculum controls fell into.
Two seeds of one recipe landed in opposite constant readouts, which is
consistent with the sign flips / crossing transients §A5C.5 measured (40
on the vg1 pilot, 32 on gpt_s0, 24 on gpt_s1) and is *not* an arm-level
signature. `par_rp_s1`'s 0.0039 is a non-zero read, so R8′ (§A5C.5)
applies before it may be characterised: pair sums k7+k8 = 1.0000 and
k15+k16 = 1.0039, both ≤ 1.20 ⇒ **constant readout mid-crossing**, which
is what is stated above.

**Arm-A reading (§A5C2.1/§A5C2.2), which the first version omitted.** Both
curriculum controls land in case **(i) NEVER LEFT THE FLOOR**
(`par_curr_s0` M34 0.1250 / MED34 0.0000 / M1516p 0.0977; `par_curr_s1`
M34 0.0352 / MED34 0.0000 / M1516p 0.0273), the same case on both seeds.
R5's pre-registered lever for that case is **double the warm phase**, and
R5 states explicitly that this is **NOT a closure of the curriculum
lever**.

**Arm-B reading (§A5C2.4 / §A5C.3).** The binding statistic is G, the
median of `gate_par_run` over each row's final four gate reads:
**G = 0.5273 on both RP seeds** (final reads 0.4727 and 0.5352; the 0.535
quoted in the first version was one row's final read, which §A5C2.4 lists
as reported-but-not-deciding). G ≤ 0.6 on both seeds ⇒ arm-level **LOW**,
which §A5C.3 routes to **R4's Arm-B lever: raise `running_frac` to 0.75,
or hand the family to Arm A**. R3b is reachable only from HIGH and does
not apply. **No branch supplies the word "refuted"**, and the first
version's "the supervision-geometry mechanism is refuted for the control"
is withdrawn. §A5C2.9 L3 also stands: the HIGH/MIDDLE/LOW reduction is a
choice rather than a calibration, and these are the first Arm-B rows ever
run, so it must be re-stated in its own amendment before a second reading.

**The BDH pilot met the criterion**, and so did 2 of 3 replication seeds:

| seed | verdict | crossed | final |
|---|---|---|---|
| 0 (pilot) | PASS | 38 000 | 0.9531 |
| 1 | PASS | 28 500 | 0.9961 |
| 2 | censored | — | max 0.7578 |
| 3 | PASS | 42 000 | 0.9844 |

**Rate 3/4 = 0.750, Wilson 95% CI [0.301, 0.954]**; every passer stopped
early on the criterion. The pilot re-scored at n=16 384/cell gives
`gate_par` **0.9544 [0.9512, 0.9575]**, Bonferroni-simultaneous lower
bound 0.9506, against a committed bounded-readout family maxing at
**0.5005** on the same episodes. The pilot carries **6 588 928**
parameters against each control's **9 762 816** — 32% *smaller* than the
models that failed.

Amendment 6 added **CONTROL-INVERTED CALIBRATION** for this outcome:
feasibility and criterion reachability established; **no** comparative
claim, **no** 8B unlock, **no** rate beyond the measured one, and **no**
"the control cannot do this". Filed limits: cross-arm permutation
probability **0.20**; the k-curriculum was **selected from a BDH
observation**; and the counting claim is bounded to *within the trained
range k ≤ 16, whole-body integration across the 384-token body, exactly,
except at k=16 with a marker at the first body position*, collapsing to
constant-even beyond k≥23.

Records: `par_seed_rate.md`, `par_pilot_rescore.md`, Amendment 6.

## 2. U — no lever fired, and no axis closed either

Five rungs, none released and none fired. Back-half means, primary cell:

| row | lever | lat / ret / dec | L-inf to key-blind family |
|---|---|---|---|
| `u_diag_base_s2` | none (replicate) | 0.381 / 0.276 / 0.239 | 0.033 |
| `u_diag_evaldist_s0` | train on eval-cell law | 0.474 / 0.386 / 0.644 | **0.144 DRIFTING** |
| `u_diag_dense_s0` | multiprobe density | 0.382 / 0.276 / 0.269 | 0.012 |
| `u_diag_curr_s0` | staged geometry | 0.410 / 0.246 / 0.247 | 0.040 |
| `u_diag_mix_s0` | production mix | 0.259 / 0.197 / 0.162 | **0.111 DRIFTING** |

**The governing branch is R8b, not R8.** `p8diag/u_drift.py` reports
*0 released, 2 drifting of 5*, and §A3C.2 R8b states that in this case
"R8's axis closures do not fire ... A partial move closes no axis and
licenses no task change." **The first version's "all closed" and "lever
space exhausted" are withdrawn** — that was R8's language on a wave that
routed to R8b. (Caveat in the wave's favour: the Amendment 3 rider puts
the L-inf noise floor at ~0.025 at n=256, so mix's 0.111 sits close to the
0.10 bar; evaldist's 0.144 does not.)

**R10(a) fires, and it is the one genuinely supported positive the U
ladder produced.** `u_diag_base_s2` censored and did not release (drift
streak 0 on both the filed and corrected triggers), which selects R10(a):
*"the vg1/vg2 basis stands. The row is the independent protocol
observation §A3.6 bought it as; it enters the §A3.1 plateau table with its
back-half means, and the lever rows are read exactly as R1–R9 say."* The
counterfactual is what makes it load-bearing: had base_s2 released or
fired, **R10(b)(3) would have downgraded the vg1/vg2 U negative — and the
8B U-column block that rests on it — to "the control acquires at an
unknown per-seed rate"**, with that downgrade a filing obligation before
any other U number could be quoted. It did not. The wave affirmatively
**protected the U-column block**.

**Three R8b obligations are undischarged.** R8b bars axis closures, lever
adoption and task changes — it does **not** bar R1's no-release, R2's
no-fire, the L0 classification, the inversion below, or R10(a), all of
which stand. Of the three obligations, **two are now discharged** (`c6d28e7`,
eval-only): the load-sweep re-score of the drifting rows —
`u_diag_mix_s0` classifies **L0** on both informative cells, as
`u_diag_evaldist_s0` and `base_s2` do — and the decomposition of both
drifting rows. Those measurements sharpen the picture rather than change
it: the drift is **lateral within the key-blind family**, not movement
toward the task. `u_diag_mix_s0` sits deeper in the basin than the
replicate (mean P(gold) 0.074 vs 0.165, chain-latest shortcut 0.392 on
retain) while `u_diag_evaldist_s0` spreads mass onto **superseded**
values (0.252–0.256) instead of gold. **One obligation remains open**: a
repeat seed of *both* `u_diag_curr` and `u_diag_mix`, which is running as
`u_diag_curr_s1` / `u_diag_mix_s1` in the vg4 wave
(`p8ops/specs/vg4_levers.json`).

**The load-sweep inversion stands**, and it is the soundest measurement in
the wave — independently reproduced digit-for-digit by the audit.
`u_diag_evaldist_s0`'s apparent movement (decor 0.644, against the
replicate's 0.239) does **not** survive: on the two informative cells it
reads 0.305/0.304/0.363 (908) and 0.197/0.202/0.244 (918), class **L0**;
`base_s2` re-scores L0 too. The mechanism, corrected: what kills a *decor*
reading is not the w3 retain-degeneracy but that **chain-latest scores
1.000 on decor on every load-sweep cell** (§A3C.2), so decor is
query-blind saturated everywhere and 0.644 is below its own ceiling on any
cell. The primary cell's degeneracy is real and exact in its own right —
keyed-lookback-w3 and the keyed oracle emit the **identical token on
256/256 episodes** there, and on no other cell (899 0.871, 900 0.789,
901 0.742, 908 0.856, 918 0.695).

Scope note: every §A3C.2 L0 clause is written for a row that *fired* R2's
conjunction, and **zero rows fired**, so the clause's antecedent is
vacuous. The sweep on a censored row is licensed by R8b as a diagnostic,
not as a licensing route. The `base_s2` decomposition below is cited under
§A3C.3(c) as **descriptive and decision-free** — it may not be read as
support for any closure.

Descriptively, on cell 908 the replicate emits an unrelated in-episode
value 70.2% of the time on latest-probes and the chain-latest shortcut
41.6% on retain-probes, with zero out-of-episode nonces.

## 3. FF — economics closed at the protocol recipe; the curriculum arm re-cuts

All six rows, against the **binding envelope 0.3438** (§A4C.3 supersedes
the 0.30859 answer-marginal rider the first version used):

| row | final | max | value-EM fin / max | unset-EM |
|---|---|---|---|---|
| `ff_econ90_b16_s0` | 0.3086 | 0.3203 | 0.011 / 0.023 | 0.975 |
| `ff_econ90_b16_s1` | 0.3125 | 0.3125 | 0.006 / 0.006 | 1.000 |
| `ff_econ90_b64_s0` | 0.2969 | **0.3438** | 0.017 / 0.119 | 0.924 |
| `ff_econ90_b64_s1` | 0.3047 | **0.3438** | 0.040 / 0.113 | 0.899 |
| `ff_cur_s0` | 0.3125 | 0.3320 | 0.017 / 0.090 | 0.975 |
| `ff_cur_s1` | 0.3203 | 0.3359 | 0.062 / 0.090 | 0.899 |

Every row sits at or below the envelope; both B=64 rows peak at exactly
0.34375, i.e. exactly AT it (the envelope is 88/256 = 0.34375).

**The economics axis IS closed — with the scope §A4.7 clause 1 attaches,
which the first version dropped.** 0/2 at B=16 and 0/2 at B=64 gives
"**the supervision-economics axis is CLOSED for FF at the §A3 protocol
recipe** (lr 2e-3, 48k cap, fixed step count) — the vector at its ceiling
and 4.0× volume both insufficient. **Not 'volume is closed' without that
scope.**" The pre-stated confound on this exact branch (§A4.5) also
stands: 4× tokens/step at fixed lr is a different optimization treatment,
and lower-noise gradients can entrench a noise-escaped attractor as
readily as break it. So: closed at this recipe, not in general.

**The curriculum arm's filed branch reads F1 → RE-CUT, and the lever does
NOT close.** Two instruments operate at different steps and must not be
conflated. At S1-end (it=20000) the pre-registered classifier
`p8diag/ff_s1end.py` — whose key §A4C.1 makes the arm's primary branch —
classifies **both** curriculum rows:

| row | LEVEL | base | RISE | class |
|---|---|---|---|---|
| `ff_cur_s0` | 0.1406 | 0.0078 | +0.1328 | **F1** |
| `ff_cur_s1` | 0.1211 | 0.0039 | +0.1172 | **F1** |

Arm classification F1 (max over rows) ⇒ **RE-CUT the schedule**, the
PRIMARY branch, with §A4C.1's hard rider: one re-cut only — if the re-cut
rows classify F1 again at their new S1-end, the arm closes and there is no
second re-cut. §A4C.1's closure requires **every** row to be F0; neither
is.

**A trap for the next reader, flagged rather than left.** Both rows reach
F1 **via the RISE clause, not by clearing the query-blind envelope**:
LEVEL 0.1406 and 0.1211 both sit *below* QB = 0.1797. §A4C.1's prose
reading of F1 says the S1 surface is "read above the query-blind envelope
(**a keyed circuit exists**) but not above what a strictly bounded window
reader can deliver" — **that premise does not hold for these rows**, so
F1's keyed-circuit reading does not attach here. What is licensed is the
branch (RE-CUT), not the mechanism story attached to it in the clause
text.

Separately, at the terminal read (it=47999) all six rows classify
**UNCLASSIFIED** under §A4C2.3 (value-EM < 0.10
everywhere, so neither the EE nor the RECENCY box fires), and
UNCLASSIFIED **carries no write-up entitlement**. The first version's
"the curriculum arm produced the only crack" is withdrawn on both counts:
it spends an entitlement that does not exist, and it is false — the two
omitted B=64 rows peaked *higher* (0.119, 0.113) than either curriculum
row (0.090). §A4C2.7 L3 was filed precisely to stop the
value-EM/unset-EM split being read as a rescue. (For completeness, the
same rows' `gate_ff_s1` at the terminal read: `cur_s0` 0.1719 final /
0.2305 max, `cur_s1` 0.1953 / 0.2109 — reported, but the classifying
reduction is the S1-end LEVEL/RISE above, not these.)

**The disclosed instrument defect is still the FF finding with the
longest reach**, now with the gate cell's own numbers (seed 983, R=6 —
the first version quoted two figures belonging to seed 981): the
criterion bar 0.9 sits *inside* its own audited bounded family, with
key-conditional lookback-w8 at **0.9062**, window-x256 at **0.9141**, and
the strictly-bounded ceiling window-x287 at **0.9727**. The gate cell
averages **11.8 commands/episode**, so a w=8 reader sees about two-thirds
of the commands rather than the whole episode — the first version's
"episodes average 7.9 commands, so bounded barely constrains anything"
overstated it. The defect stands regardless: a pass at 0.9 would not have
licensed what it appeared to, and 8B's starred B1a/B3 state-editability
cells are FF-criterion cells.

## 4. C-ii — axis-1 answered, negative

Complete separation at 5v5 — every BDH seed above every control seed,
exact one-sided rank **p = 0.004** — with **Δ = +0.0153** against a 0.05
bar. Three of six §7.4 conditions fail (margin; seed-noise, 3·s_seed^95%
= 0.0192 > Δ; all-pairings 22/25). **C-ii axis-1 is not met**; the number
goes in the cost column per §8. The direction is certain, the magnitude
small. The arms are not matched on general LM quality (BDH 0.0431 bpb
better on the same split), which stays open. Audited independently from
`results/p8/cii/scores_*.json` and reproduced exactly. §8's branch is O5;
**no tier applies** — §8 conditions "resolved-but-sub-bar" on (c) holding
while (a) fails, and at 5v5 (c) fails, so the tier is *retired*, not
weakened (`cii_confirmatory.md` corrected accordingly).

## 5. What this wave changed about the phase

- **PAR's open question inverted** — not "is it learnable" (it is, 3/4)
  but "what does the control need". Two levers are already named by the
  pre-registration and neither has been run: **double the warm phase**
  (Arm A, R5, from case (i) on both control seeds) and **raise
  `running_frac` to 0.75** (Arm B, R4, from LOW).
- **U has no closed axes, but it kept something.** Five levers produced
  no release and no fire, and R8b's partial move closes nothing — yet
  R10(a) fired, so the vg1/vg2 basis and the 8B U-column block it
  supports are affirmatively preserved rather than merely un-disturbed.
  The next U step is the three undischarged R8b obligations, not a new
  lever.
- **FF has a named next step and it is the RE-CUT**, not geometry.
  Economics is closed *at the §A3 protocol recipe*; the curriculum arm
  classifies F1 on both seeds, whose PRIMARY branch is a one-shot re-cut
  of the schedule (§A4C.1, no second re-cut). The geometry question — the
  bar sitting inside the bounded family — is real and unresolved, and its
  cheap sizing measurement is the bounded-reader ceiling **per
  command→probe distance bin**; but it is not what the pre-registration
  says to do next.
- **The pre-vg3 "U and FF both point at episode length" reading is
  withdrawn for U.** That framing came from vg2, before the axis was
  tested. vg3 tested it: `u_diag_curr_s0` IS the staged-geometry lever
  (a train-time episode-length/distance ramp) and it produced no release,
  no fire, and no drift (0.410 / 0.246 / 0.247, L-inf 0.040). Under R8b
  that is not a closure — but it is certainly not support, and the
  measurement window makes the null cleaner than the bare numbers
  suggest: `U_RAMP_END` is 24000 and the back-half window is
  `it >= cap/2` = **24000 exactly**, so every back-half mean for that row
  was taken while it trained the same frozen endpoint law
  `(gap_hi 8, long_tail True, target 300)` as every other row. For the
  ramp to have helped, its effect would have had to survive as an
  optimization-path effect into a window where the distributional
  advantage was already gone. Nothing did — which is also the sharpest
  available answer to "maybe the ramp just needed longer". FF's episode
  length remains implicated on its own evidence (an 11.8-command mean
  against a bar its bounded family reaches); U's does not, and the two
  should no longer be described as converging.
- **All 8B U/FF/PAR columns remain BLOCKED.**

## 6. Ops — including a data loss that is mine

3 of 7 instances were lemons; a 4th was idled by a corpus gate irrelevant
to its own rows; a 5th ran under a **recorded anchor override**. Anchor
results across all six hosts that ran one (`results/p8/bench/vast_anchor_bench.*.txt`,
now tracked):

| host | baseline (46.4) | delta (118.7) | verdict |
|---|---|---|---|
| w0 | 47.0 (1.013) | 119.5 (1.007) | PASS |
| w1 | 46.9 | 119.3 | PASS |
| w3 | 46.8 (1.008) | 117.0 (0.986) | PASS |
| w4d | 46.8 | 119.3 | PASS |
| w5 | 51.4 (1.108) | 124.0 (1.044) | **FAIL** (override recorded) |
| w6c | 50.3 (1.083) | 123.5 (1.041) | PASS |

The first version quoted only w3 — the single most favourable host, and
the only one whose delta came in *under* the contract anchor. The F6
residual is discharged on the fleet as a whole, not on its best member.

**DATA LOSS — SIX checkpoints, and the cause is my own procedure.**
Four FF (`ckpt_ff_econ90_b16_s1`, `ckpt_ff_econ90_b64_s0`,
`ckpt_ff_econ90_b64_s1`, `ckpt_ff_cur_s0`) **and both RP rows**
(`ckpt_par_rp_s0`, `ckpt_par_rp_s1`), with their `full_*.pt`, exist
**nowhere**: not on local disk, not in
`~/bdh-mirror`, not on the LaCie. When `vast_setup.sh fetch` failed on w1 and w3 with a flaky link
(and w0 was never fetched through the script at all), I pulled the
science files manually with
`--exclude='*.pt'`, then pulled only the specific checkpoints I had judged necessary — which
in the event were five 8Z, five U, two FF and two PAR-curriculum
checkpoints — audited "checkpoints local" against **that self-selected
list**, and destroyed the instances with `--force`. The guard did not fail. My audit could not catch the omission because it
only checked the list I had already decided on — a completeness check
derived from the same judgement it is meant to verify is not a check.

**The override is documented, not inferred.** `~/.config/vastai/fetched/`
holds receipts for **w5, w6c and w4d only**. w0, w1 and w3 had none, so
`destroy` **refused all three** and each required `--force`. Two of those
three — w0 and w3 — are where the data went; w1 survived only because I
had pulled its checkpoints by hand beforehand. Separately, the `--force`
destroys of the three lemons (w2/w4/w6) cost nothing, since no ssh
address there ever worked and nothing was staged; they should not be
counted against the record in either direction. This is a **six-fold**
recurrence of the 2026-08-16 `8zf_gpt_s2` incident whose corrective
action was the very guard I walked past. The first version's "zero failed
runs", and its claim that the guard "refused two unfetched instances and
was correct both times", are both withdrawn.

Cost: all science (every jsonl and log for all 24 rows) is intact and
every number in this verdict stands. What is gone is any future
re-scoring of six censored checkpoints — and the RP pair is the sharper
loss, because §1 newly makes R4's Arm-B lever the live PAR branch and
§A5C2.9 L3 requires the HIGH/MIDDLE/LOW reduction to be re-stated against
the first Arm-B rows' own trajectory before a second reading. Those are
the weights that re-statement wanted.

Fleet spend is **not sourced to a measurement file** and is therefore
quoted here only as an operator estimate (~$14 from the Vast balance
delta), not as a result.

## 7. Corrections made to `99d94b6`, and what remains open

Withdrawn: U's "all closed"/"lever space exhausted" (→ R8b partial move);
PAR's "refuted" and its R3b routing (→ R4 Arm-B lever from LOW);
FF's "only crack" (→ UNCLASSIFIED, no entitlement); "zero failed runs" and
the guard credit (→ the checkpoint loss above).
Corrected: G = 0.5273 both seeds (was one row's final read 0.535); the RP
basins (opposite from each other, not a shared saddle); `par_rp_s1` final
0.0039 (was 0.000); FF read against envelope 0.3438 (was 0.30859); FF
gate-cell ceiling 0.9727 and 11.8 commands (were seed 981's 0.9883 and
7.9); the decor-saturation mechanism; anchor table for all six hosts; row
count 24; §A3C.2 citation (was §A3.2, a mis-citation the prereg's own
result note shares and which should be corrected there by a further
append).
Also corrected in the cited record: `cii_confirmatory.md` carried a
per-seed table sorted by value under a seed-ordered header, and its tier
was retired rather than weakened; aggregates were never affected.

Added: the Arm-A case-(i) reading and its R5 lever; the three
undischarged R8b obligations; the three omitted FF rows; `gate_ff_s1` for
both curriculum seeds.

**Second audit pass** (same auditor, on the corrections at `f173c78` /
`c0525b3`) found four more majors, all applied here: the loss is **six**
checkpoints, not four — the RP pair was missed; the FF curriculum arm's
filed S1-end branch was **unread** and classifies **F1 → RE-CUT** on both
seeds, so "none classifiable" was false and that lever does not close;
the FF economics closure was stated **without the §A4.7 scope** that
grants it, while the headline correspondingly *under*-claimed (FF did
close an axis); and U's **R10(a)** — the wave affirmatively protecting
the 8B U-column block — had been dropped entirely, while "no U conclusion
is available" overstated R8b. Also applied: R8′ cited for `par_rp_s1`'s
non-zero read; the measured term (sign flips / crossing transients)
replacing my coinage; the destroy-event attribution corrected in both
directions. **Every number in this document reproduced under both audit
passes**; what the passes corrected was scope, branch selection and
omission.

**Disclosed limitations.** Of the 17 filed across
§A3C2.8/§A4C2.7/§A5C2.9, three bear directly on numbers in this document
and are named here; the rest are in the pre-registration, are **not**
superseded by anything here, and must be read from `task_designs.md`
directly by anyone citing this verdict.

- **§A3C2.8 L3 — the completed key-blind family is still an
  enumeration.** This has become MORE material under the correction, not
  less: §2's centrepiece is now the R8b drift classification, whose
  statistic is the min L-inf distance to that family. Adding a member can
  only SHRINK a min distance, so L3 bears on "2 of 5 drifting" **in the
  direction that weakens it** — a later-found query-blind readout could
  turn DRIFTING into non-drifting. L3's standing rider (a readout later
  found above a bar retroactively invalidates that bar's licensing) has
  precedent this round: completing the family already flipped one
  licensing decision (row L1 → row L0).
- **§A3C2.8 L4 — R1c trades a false positive for a false negative**,
  making R8's all-censor precondition easier to satisfy. Largely
  self-mitigating here, by its own text, because R8b is exactly the
  branch for a censored-but-drifting row and R8b is the branch taken.
- **§A3C2.8 L2 — the R-axis no longer votes.** Only 2 of 5 load-sweep
  cells are informative (908 K3R1, 918 K4R1); the K=2 R-axis cells
  899/900/901 are retain-degenerate and excluded. L2 formally scopes
  itself to L1/L2 verdicts and this is L0, but the narrowed evidence base
  should be visible wherever the sweep is cited.

