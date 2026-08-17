# vg3 verdict — the remedy wave, four families, 21 rows

2026-08-17. Specs `p8ops/specs/{vg3_u,vg3_ff,vg3_par,cii_confirmatory}.json`
plus `par_seed_rate.json`. Pre-registration: `task_designs.md` Amendments
3/4/5 and their corrections §A3C/§A4C/§A5C, Amendment 6, and
`prereg/cii_probe.md`. 21 cloud rows + 3 replication rows, ~$14 on Vast,
zero failed runs after provisioning. Every number below has its
measurement file in `results/p8/`.

**Headline: one family produced a result, three closed levers, and the
one apparent success in the U ladder was killed by its own
pre-registered re-score.**

---

## 1. PAR — the wave's result, and a new H1 state

Both k-curriculum controls and both running-parity controls censored at
`gate_par` 0.000 with the constant-parity signature (curriculum arm
constant-**even**, RP arm constant-**odd** — same saddle, opposite basin).
The RP arm's own diagnostic reads `gate_par_run` 0.535, **LOW** on its
pre-stated threshold, which routes to R3b: the supervision-geometry
mechanism is refuted for the control, not merely unproven.

**The BDH pilot met the criterion**, and so did 2 of 3 replication seeds:

| seed | verdict | crossed | final |
|---|---|---|---|
| 0 (pilot) | PASS | 38 000 | 0.9531 |
| 1 | PASS | 28 500 | 0.9961 |
| 2 | censored | — | max 0.7578 |
| 3 | PASS | 42 000 | 0.9844 |

**Rate 3/4 = 0.750, Wilson 95% CI [0.301, 0.954]**; every passer stopped
early on the criterion. The pilot re-scored at n=16 384/cell (64× the
gate) gives `gate_par` **0.9544 [0.9512, 0.9575]**, Bonferroni-simultaneous
lower bound 0.9506, against a committed bounded-readout family maxing at
**0.5005** on the same episodes — a 0.4539 gap. The pilot carries
**6 588 928** parameters against each control's **9 762 816**: it is 32%
*smaller* than the models that failed.

This outcome had no state in the H1 rule, so Amendment 6 added one:
**CONTROL-INVERTED CALIBRATION** — establishes task feasibility and
criterion reachability, licenses no comparative claim, no 8B unlock, no
rate statement beyond the measured one. Three limits are filed with it:
the cross-arm permutation probability is **0.20** (4 vs 2 runs — the
comparison is weak *by seed count*); the k-curriculum was **selected from
a BDH observation** (Amendment 2 item 3) and no control-favourable recipe
was ever searched for; and the counting claim is bounded — *within the
trained range k ≤ 16, whole-body integration across the 384-token body,
exactly, except at k=16 with a marker at the first body position*, with
extrapolation beyond k≥23 collapsing to constant-even.

Records: `par_seed_rate.md`, `par_pilot_rescore.md`, Amendment 6.

## 2. U — the ladder is a clean sweep of negatives

Five rungs, none fired. Back-half gate means, primary cell:

| row | lever | lat / ret / dec |
|---|---|---|
| `u_diag_base_s2` | none (replicate) | 0.381 / 0.276 / 0.239 |
| `u_diag_evaldist_s0` | train on eval-cell law | 0.474 / 0.386 / 0.644 |
| `u_diag_dense_s0` | multiprobe density | 0.382 / 0.276 / 0.269 |
| `u_diag_curr_s0` | staged geometry | 0.410 / 0.246 / 0.247 |
| `u_diag_mix_s0` | production mix | 0.259 / 0.197 / 0.162 |

`u_diag_evaldist_s0` looked like the one lever that moved (decor 0.644 vs
the replicate's 0.239). **The mandatory §A3C.2 load-sweep re-score kills
it**: on the two informative cells it reads 0.305/0.304/0.363 (908) and
0.197/0.202/0.244 (918) — **class L0, floor-flat**. The apparent movement
lives only on the frozen primary cell, which is w3-degenerate by
construction. §A3.2 pre-classified this row's expected mode as *not
breadth evidence*; the measurement agrees. The replicate re-scores L0 too.

So: budget (vg2), density, staged geometry, mixture and the train/eval
distribution gap are **all closed**, and the third independent replicate
reproduces the plateau. The basin decomposition on the replicate
(cell 908) makes the failure concrete: the model emits an **unrelated
in-episode value 70.2% of the time** on latest-probes and the
chain-latest shortcut 41.6% on retain-probes, with **zero out-of-episode
nonces**. It has learned "emit a value from this episode" and not which
one.

Per §A3C.2, L0 licenses only an **instrument** amendment — a
load-inclusive criterion — never a task change or a U-column unlock.

## 3. FF — the named economics lever closes at the floor

| row | final `gate_ff` | value-EM | unset-EM |
|---|---|---|---|
| `ff_econ90_b16_s0` | 0.3086 | 0.011 | 0.975 |
| `ff_cur_s1` | 0.3203 | 0.062 | 0.899 |
| `ff_econ90_b16_s1` | 0.3125 | 0.006 | 1.000 |

Raising the FF mixture share to 90% did not move the control off the
answer-marginal floor (0.30859 = the `<unset>` mass). The curriculum arm
produced the only crack seen in this family — value-EM 0.062 rather than
exactly zero — and still censored. The B=64 pre-launch smoke showed the
basin forming within **300 steps**, 160× earlier than cap.

**The disclosed instrument defect stands and is the more important FF
finding**: the criterion bar (0.9) sits *inside* its own audited bounded
family — key-conditional lookback-w8 scores 0.9062 and window-x256 scores
0.9141 on the frozen gate cell, and the strictly-bounded ceiling reaches
0.9883. A pass would not have licensed what it appeared to. Since the
episodes average 7.9 commands, "bounded" barely constrains anything; the
task does not force the long-range state tracking it was built to test.
The 8B starred B1a/B3 state-editability cells are FF-criterion cells, so
this is the finding with the longest reach in the wave.

## 4. C-ii — axis-1 answered, negative

Complete separation at 5v5 — every BDH seed above every control seed,
exact one-sided rank **p = 0.004** — with **Δ = +0.0153** against a 0.05
bar. Three of six conditions fail (margin, seed-noise, all-pairings
22/25). **C-ii axis-1 is not met**; the number goes in the cost column per
§8's explicit instruction. The direction is now certain and the magnitude
is small. The arms are not matched on general LM quality (BDH ~0.043 bpb
better on the same split), which stays open.

Record: `cii_confirmatory.md`.

## 5. What this wave changed about the phase

- **PAR's open question inverted.** No longer "is it learnable" (it is,
  3/4) but "what does the control need" — control-specific remedy work.
- **U's lever space is exhausted at the recipe level.** Five closed
  explanations. What remains is the instrument (a load-inclusive
  criterion) or a task redesign, not another recipe knob.
- **FF's next step is geometry, not economics.** Both economics and
  severing are closed; the bar sits inside the bounded family; episodes
  are too short for the distinction the family exists to draw. The
  cheap next measurement is the bounded-reader ceiling **per
  command→probe distance bin**, which sizes the redesign.
- **U and FF converge on the same parameter.** U's surviving axis after
  vg2 was episode length; FF's instrument defect is episode length. Two
  families, independently, point at the same knob.
- **The 8B U/FF/PAR columns all remain BLOCKED.** Nothing in this wave
  unlocks a capability cell, and Amendment 6 is explicit that the PAR
  result does not either.

## 6. Ops

3 of 7 instances were lemons (2 never provisioned, 1 never installed our
ssh key); a 4th was idled by a corpus gate irrelevant to its own rows; a
5th ran under a recorded anchor override at 10.8% slow. The F6 anchor
bench is **discharged on real hardware** (46.8 vs 46.4, 117.0 vs 118.7).
The fetch-before-destroy guard refused two unfetched instances and was
correct both times. Full record: `ops_incidents.md`.

**Two defects found by instrument audit rather than by any run** deserve
carrying forward: the R0 gate returned a **false HALT** that would have
cancelled the U wave (its scorer read one position past the supervised
slot), and the U key-blind envelope omitted a readout whose absence would
have let a purely query-blind reader read as "lever FIRED". Both were
caught before they cost a conclusion.
