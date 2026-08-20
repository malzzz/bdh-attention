# PAR shrink-the-task — verdict

**Phase 8's last named lever is spent, and it did not fail. One matched
transformer control acquired the criterion at `k_hi` = 8 — `1/6`, against
`0/6` at `k_hi` = 16. The frozen rule fires, but it fires on an
*existence* test: the rate difference is p = 0.50 and is not
established.**

Computed by `results/p8/bench/par_shrink_verdict.py`, committed at
`ec4ac23` with four of eight rows still running. Pre-registration:
`results/p8/prereg/par_shrink.md`, committed at `3af3fb4`, 32 minutes
before the first row started.

---

## 1. The rows

| row | pass | at | reached cap | terminal readout |
|---|---|---|---|---|
| `par_shrink_s0` | no | — | yes | constant-even |
| `par_shrink_s1` | no | — | yes | constant-even |
| `par_shrink_s2` | no | — | yes | constant-even |
| `par_shrink_s3` | no | — | yes | constant-even |
| `par_shrink_s4` | no | — | yes | constant-even |
| **`par_shrink_s5`** | **YES** | **35500** | n/a — passed | k3/k4/k7/k8 all 1.000 |
| `par_shrink_bdh_s0` | YES | 17000 | n/a | *non-gating* |
| `par_shrink_bdh_s1` | YES | 17000 | n/a | *non-gating* |

Controls **1/6**. All five failures ran the full 48000 and are
right-censored waiting times, not "did not reach the cap" — the
distinction §4 draws and the scorer reports separately.

The five failures terminate in a **bit-identical** readout —
`k3 = 0.000, k4 = 1.000, k7 = 0.000, k8 = 1.000` — the same constant-even
signature every `k_hi` = 16 control row on disk also terminates in. The
shrink did not change the attractor. It let one seed out of it.

---

## 2. The frozen rule, applied

§4: *"If ≥ 1/6 controls pass … R4(i)'s hypothesis is confirmed."*
**1/6 passed. The rule fires.**

The lever is discharged: all three pre-registered PAR control-remediation
strategies have now been run, and Amendment 9's withdrawal of "the
pre-registered remedy set is spent" is itself now discharged.

## 3. And immediately, what it does not license

Computed **before the final row landed** (`par_shrink_restatement_draft.md`
§3b), exact one-sided against the matched `k_hi` = 16 cell:

| `k_hi`=8 rate | p vs 0/6 |
|---|---:|
| **1/6 (observed)** | **0.5000** |
| 2/6 | 0.2273 |
| 3/6 | 0.0909 |
| 4/6 | 0.0303 — first significant |

**At six seeds per range, no outcome this wave could produce below 4/6
establishes a rate difference.** The evidence, in decreasing strength:

1. **Existence — strong.** A matched control acquired the criterion at
   the shrunk range. Across every `k_hi` = 16 control row on disk — six
   matched, plus two doubled-warm, under three remediation recipes —
   none ever did, at any seed. If range were irrelevant to the control's
   outcome, that asymmetry has no account.
2. **The flipped pair — suggestive, n = 1.** Seed 5 is the only one of
   six matched pairs to flip: fail at 16, pass at 8, identical
   `seed_init`/`seed_data`. Five pairs did not flip. This is consistent
   with a range effect **and** consistent with the acquisition lottery
   this family has documented since vg1.
3. **The rate — not established**, and could not have been.

**The sentence this licenses is that the `k_hi` = 16 contrast is
confounded with task range and that a matched control *can* acquire at
the shrunk range. It does not license "the control's rate is higher at
`k_hi` = 8."**

---

## 4. What the wave found that was not the question

**The failure mode is attractor residence, not capacity.** Five of six
controls end in the constant-even readout. `par_shrink_s4` reached
**1.0000 on every cell individually** during its run and still failed,
because it never held them simultaneously — 87 of 97 gates inside the
basin. This is not a representational threshold.

**Basin residence separates the arms far more sharply than pass/fail
does,** and it does so on a measure available *before* the outcome
exists. Early residence (gates at `it` ≤ 12000, before the ramp completes
and before the earliest first passage anywhere in this family):

| cell | pass@cap | early basin residence |
|---|---|---|
| gptrope, `k_hi`=16 | 0/6 | 0.580 |
| gptrope, `k_hi`=8 | 1/6 | 0.620 |
| BDH, `k_hi`=16 | 3/4 | 0.180 |
| BDH, `k_hi`=8 | 2/2 | 0.160 |

~~And both anomalous rows sit on the correct side of it: the only BDH
failure (`par_curr_bdh_s2`) has the highest early residence of any BDH row
at 0.640, inside the gptrope range; the only control pass
(`par_shrink_s5`) has the lowest of any gptrope row at 0.520.~~

> **CORRECTED by the completed 2×2** (`results/p9/par_basin_2x2_verdict.md`
> §3). That sentence was written on 16 rows and does not survive 24.
> `par_shrink_s5` does not have the *lowest* early residence among
> controls — it is **tied for lowest with three rows that failed** (0.520
> ×4, one pass). And `par_basin_bdh8_s5`, the last row to land, has
> `resid_early` **0.600** — deep in the gptrope range — and passed at
> 17500, near the structural floor: a direct counterexample.
> **What survives:** early residence separates the *architectures*
> sharply (BDH mostly 0.08–0.24, gptrope 0.52–0.72). **What does not:**
> using it to predict which individual run escapes.

Note the direction of the range effect on residence: shrinking the task
made the *failing* controls slightly **more** trapped (0.580 → 0.620
early, 0.753 → 0.851 whole-run), while letting one escape. Whatever the
shrink did, "made the task uniformly easier" is not it.

This is why the follow-up is a 2×2 on basin escape rather than another
pass-rate comparison — `results/p9/prereg_par_basin_2x2.md`, frozen
before its missing cells run.

---

## 5. BDH, reported and not scored

Both BDH rows passed, at **17000**, both seeds, one gate after k = 8
entered the curriculum at 16500. Acquisition at first exposure; the
binding constraint was the schedule, not learning difficulty.

These rows are **non-gating by pre-registration**. They score no
criterion, enter no comparative statistic, and license no architecture
claim. There is no matched BDH-vs-control comparison at `k_hi` = 8, and
this wave does not create one.

---

## 6. Where Phase 8's PAR family now stands

- **All three remediation levers are run.** Doubled warm 0/2; running
  frac 0.75 0/2; shrink-the-task **1/6**.
- **§A9.3's licensed sentence is owed a restatement.** A draft is at
  `results/p8/par_shrink_restatement_draft.md`. It is a **proposal**;
  `P8_DESIGN.md` is frozen and amendments go through the coordinator.
- **The §A6.4 provenance clause survives and gets heavier.** The
  curriculum was selected from a BDH observation; the task range now also
  turns out to matter for the control's outcome. Two independent ways the
  instrument favoured one arm.
- **The R3 trigger ambiguity is unresolved and is the coordinator's
  call** — feasibility reading (lever discharged) or remediation reading
  (exploratory row set, no lever discharged). See
  `prereg/par_shrink.md` §1 and §6. The verdict above holds under either;
  only the bookkeeping differs.
- **The confirmatory comparison is untouched.** BDH 3/4 vs control 0/6 at
  `k_hi` = 16, p = 0.0333, keeps its original numbers. Nothing in this
  wave re-scores it.

## 7. Ops

Eight rows, local RTX 4090, sequential under `.gpu.lock`, ~4.5 h. A
vast.ai attempt was abandoned first: the selected host moved 81 MB of the
1.3 GB repo in 13 minutes (0.1 MB/s), was destroyed with no artifacts
produced, and cost ≈ $0.06. Local is also the reference platform the
`sm_89` lane is defined against. Mirrored to `/home/mallory/bdh-mirror`.
