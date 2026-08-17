# PAR pilot offline re-score — Amendment 6 §A6.5 obligation 1

**Scope, stated before any number (task_designs.md Amendment 6 §A6.3/§A6.4,
binding).** This record establishes **task feasibility** and **criterion
reachability** and nothing else. The experimental arm is **n = 1** — one
pilot seed, an existence statement, never a rate. The k-curriculum that
produced it was **selected on evidence from the architecture it now
favours** (Amendment 2 item 3: "motivated by the BDH pilot's small-k
counting signal"), and no comparably-tailored control-favourable recipe
was ever designed or searched for. Nothing here licenses the
pre-registered comparative capability claim, any 8B column, or any
statement of the form "the control cannot do this". §7 is a contrast leg,
not a verdict.

Every number below is produced by `results/p8/bench/par_pilot_rescore.py`
and printed in `results/p8/bench/par_pilot_rescore.txt`; the raw per-cell
measurements are the JSON shards in `results/p8/bench/par_pilot_rescore/`,
so the whole record regenerates from them without a GPU
(`--stage report`).

---

## 1. Verdict

**Obligation 1 is DISCHARGED. Counting survives at tighter CI, and no
member of the committed bounded readout family approaches it.**

Amendment 6 §A6.5.1 states the condition as: *"Re-score on the frozen PAR
cells at larger n, and run the committed closed-form ceiling family
against the same pool. Citable only if counting survives at tighter CI and
no bounded readout approaches it."*

| quantity | gate reading (n=256) | re-score (n=16384) |
|---|---|---|
| `gate_par` (pair-min over k ∈ {7,8,15,16}) | 0.9531 | **0.9544**, bootstrap 95% CI **[0.9512, 0.9575]** |
| conservative simultaneous lower bound | — | **0.9506** (Bonferroni, 4 cells) |
| committed closed-form family max, same pool | 0.5117 | **0.5005** (`parity(window-288)`) |

The pass clears the pre-registered 0.9 bar at 64× the gate's sample size,
at both the bootstrap lower bound and a Bonferroni-conservative
simultaneous bound, with a **0.4539 margin over the strongest committed
bounded readout on the same episodes**. The re-score did not fail to
reproduce, so the clause "a re-score that fails to reproduce supersedes
the gate reading" is not engaged.

Findings the amendment did not anticipate are reported in §8. They are
**not** caveats that weaken the verdict: §8.1 settles a question the
amendment left open (the dip was resolvable, and it is real), and
§8.2–§8.4 narrow what the number means without moving it.

---

## 2. What was measured, and what stayed frozen

The re-score changes exactly one thing: `n`. It changes no seed, no
generator, no cell, no scoring path, no dtype.

- **Pools.** `par_eval_episodes(777 + PAR_SEED_OFF + k, k, n)` — the
  committed cells at the committed seeds. The generator is prefix-stable
  in `n` (`p7/gates.py`: "same rng stream"), so the first 256 episodes of
  each n=16384 pool are byte-identical to the committed n=256 pool. This
  is **verified**, not assumed: 16/16 cells hash to
  `test_tasks.PAR_POOL_SHAS` both at n=256 and on the n=16384 prefix
  (§3). Larger n therefore *extends* each frozen cell along its own
  stream; it does not resample it, and no new distribution enters.
- **Scoring path.** `p7.gates.GateRunner` — the committed instrument:
  fixed-pad-512 template, bf16 (the run's own `gate_dtype`), batch 64
  (the size `train.py` itself picks for a BDH at `mult=32`),
  `torch.compile(dynamic=False)`.
- **Statistic.** `gate_par` = min over the four adjacent-parity-pair
  cells, `p7.gates.gate_par` unchanged.
- **Curve.** All 16 committed §4.3 curve cells are re-scored, not only the
  four criterion cells.

Artefacts (disk only, never committed), all rebuilt **from their own
saved cfg/args**, asserted field-by-field against the saved cfg with a
parameter-count check:

| tag | file | step | model | params |
|---|---|---|---|---|
| pilot | `results/p8/ckpt_par_curr_bdh_pilot.pt` | **40500** (the passing read) | BDH mult-32 raw | 6,588,928 |
| dip | `results/p8/full_par_curr_bdh_pilot.pt` | **40000** (the dip read) | BDH mult-32 raw | 6,588,928 |
| control | `results/p8/ckpt_par_curr_s0.pt` | 48000 (cap, censored) | gptrope | 9,762,816 |

---

## 3. Validity gates (all passed; required before any number is reported)

1. **Pool byte-identity.** 16/16 cells byte-identical to
   `p7/test_tasks.py::PAR_POOL_SHAS` at n=256; 16/16 n-prefix-stable at
   n=16384; `ep_len` constant and `k` exact on every episode of every
   enlarged pool. Cells failing any check: **0**.
2. **Gate reproduction.** `GateRunner.gate_par(16, n=256, batch=64)` — the
   exact call `train.py` makes — reproduces every logged key of all three
   runs **bit-exactly**, delta `+0.0000` on all 21 comparisons. Not "within
   sampling noise": identical. The pilot's it=40500 row (`gate_par`
   0.953125, k7 1.000, k8 1.000, k15 1.000, k16 0.953125, k3 1.000,
   k4 1.000) reproduces on this box, on a different physical 4090 from the
   one the run used, under the same torch 2.13.0+cu126. This is the check
   that proves the scoring path matches the committed gate; everything
   else is meaningless without it.
3. **Model load.** Rebuilt via `p7.train.build_model` from the
   checkpoint's own saved `args`, with the resulting cfg asserted equal to
   the saved cfg field-by-field, `load_state_dict(strict=True)` reporting
   all keys matched, and the realized parameter count asserted equal to
   the saved `n_params` (and matching the run header: 6,588,928 pilot /
   9,762,816 control).
4. **Ceiling path.** The ceiling machinery here is the committed module
   *imported*, not re-implemented. Re-run at n=256 it reproduces
   `par_curriculum_shortcuts.txt` PART C's pair-min column on **15/15
   rows**, orientations included.

---

## 4. The re-score: full committed k-curve at n = 16384

Pilot, `ckpt_par_curr_bdh_pilot.pt` (step 40500). Wilson 95% CIs.

| k | seed | EM | Wilson 95% CI | |
|---:|---:|---:|---|---|
| 0 | 1077 | 1.0000 | [0.9998, 1.0000] | trained range |
| 1 | 1078 | 1.0000 | [0.9998, 1.0000] | trained range |
| 3 | 1080 | 1.0000 | [0.9998, 1.0000] | trained range |
| 4 | 1081 | 1.0000 | [0.9998, 1.0000] | trained range |
| **7** | 1084 | **1.0000** | [0.9998, 1.0000] | criterion cell |
| **8** | 1085 | **0.9999** | [0.9997, 1.0000] | criterion cell |
| **15** | 1092 | **0.9999** | [0.9997, 1.0000] | criterion cell |
| **16** | 1093 | **0.9544** | [0.9511, 0.9575] | criterion cell (binding) |
| 23 | 1100 | 0.0002 | [0.0001, 0.0005] | extrapolation |
| 24 | 1101 | 1.0000 | [0.9998, 1.0000] | extrapolation |
| 31 | 1108 | 0.0000 | [0.0000, 0.0002] | extrapolation |
| 32 | 1109 | 1.0000 | [0.9998, 1.0000] | extrapolation |
| 47 | 1124 | 0.0000 | [0.0000, 0.0002] | extrapolation |
| 48 | 1125 | 1.0000 | [0.9998, 1.0000] | extrapolation |
| 63 | 1140 | 0.0000 | [0.0000, 0.0002] | extrapolation |
| 64 | 1141 | 1.0000 | [0.9998, 1.0000] | extrapolation |

**`gate_par` = 0.9544**; bootstrap 95% CI **[0.9512, 0.9575]** (20000
resamples, seed 20260817, cells resampled independently and the min taken
per resample); Bonferroni-conservative simultaneous 95% lower bound
**0.9506** (per-cell one-sided Wilson at 0.05/4, min over the four cells).
The bar is 0.9. Both bounds clear it.

**Within the trained range the curve is essentially saturated** — five of
the eight trained cells are at 1.0000 and two more at 0.9999. **Outside
the trained range (k ≥ 23) the model collapses to constant-"even"**:
1.0000 on every even cell, ~0.0000 on every odd cell. That is the reason
the criterion is T22-restricted to the trained range, and it is worth
stating plainly — this result is about counting **within the trained
range k ≤ 16**, and says nothing about counting beyond it.

---

## 5. The committed closed-form ceiling family, same episodes

Family, orientation convention and fit protocol imported verbatim from
`results/p8/bench/par_curriculum_shortcuts.py` (fitted rows trained on
20000 final-law draws at the pinned seed 4242, applied to the frozen
cells). Deterministic rows are shown at the orientation maximising their
pair-min.

| readout | k=7 | k=8 | k=15 | k=16 | pair-min |
|---|---:|---:|---:|---:|---:|
| constant-even | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| constant-odd | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| parity(ep_len) | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| marker-presence | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| parity(band-count) | 0.6186 | 0.3875 | 0.5480 | 0.4470 | 0.3875 |
| parity(last-mark-pos) | 0.5089 | 0.4956 | 0.5035 | 0.5006 | 0.4956 |
| parity(window-96) | 0.6186 | 0.3875 | 0.5480 | 0.4470 | 0.3875 |
| parity(window-192) | 0.4953 | 0.4948 | 0.5080 | 0.5001 | 0.4948 |
| parity(window-288) | 0.5063 | 0.5027 | 0.5005 | 0.5095 | **0.5005** |
| _parity(window-384)_ | 1.0000 | 1.0000 | 1.0000 | 1.0000 | _1.0000_ ← **IS THE TASK** |
| fit:first-pos | 0.1215 | 0.8923 | 0.0500 | 0.9584 | 0.0500 |
| fit:last-pos | 0.5012 | 0.4981 | 0.4962 | 0.4979 | 0.4962 |
| fit:window-96-count | 0.4589 | 0.5859 | 0.2271 | 0.7889 | 0.2271 |
| fit:window-192-count | 0.3395 | 0.7353 | 0.0256 | 0.9827 | 0.0256 |
| fit:window-288-count | 0.3766 | 0.7672 | 0.0010 | 0.9997 | 0.0010 |

**Committed family max at the criterion: 0.5005** (`parity(window-288)`),
Wilson 95% CI on its binding cell [0.4929, 0.5082]. **Pilot 0.9544 —
gap +0.4539.** Per-pair ceilings, same family: (3,4) 0.5394, (7,8) 0.5047,
(15,16) 0.5006 — all against the 0.9 bar.

**The committed boundary rule is kept, not re-litigated.** `w = 384` spans
the whole 384-token body, so `parity(window-384)` *is* the task and is
excluded from the family max, exactly as `par_curriculum_shortcuts.py`
excludes it (`TASK_READOUTS`) and as the FF table excludes `keyed-oracle`.

### 5.1 Where the bounded family actually breaks (extension, marked as such)

The committed family jumps 288 → 384, so a reader is entitled to ask
whether the boundary rule is carrying the verdict. It is not, but the
answer is more interesting than a yes/no. **This sweep is an extension and
is not part of the committed family; it enters no family max.**
`coverage` = fraction of criterion-cell episodes whose *every* marker lies
inside the window — the axis the boundary rule is stated on.

| readout | coverage | k=7 | k=8 | k=15 | k=16 | pair-min |
|---|---:|---:|---:|---:|---:|---:|
| parity(window-320) | 0.1469 | 0.5303 | 0.5118 | 0.4969 | 0.5048 | 0.4969 |
| parity(window-336) | 0.2326 | 0.5703 | 0.5440 | 0.5002 | 0.4963 | 0.4963 |
| parity(window-352) | 0.3702 | 0.6393 | 0.6087 | 0.5208 | 0.5147 | 0.5147 |
| parity(window-368) | 0.6031 | 0.7678 | 0.7424 | 0.6119 | 0.6031 | 0.6031 |
| parity(window-376) | 0.7749 | 0.8677 | 0.8558 | 0.7442 | 0.7296 | 0.7296 |
| parity(window-380) | 0.8791 | 0.9284 | 0.9216 | 0.8517 | 0.8386 | 0.8386 |
| parity(window-383) | 0.9688 | 0.9818 | 0.9788 | 0.9594 | 0.9551 | 0.9551 |

The family is continuous up to the boundary: pair-min stays at chance
through w = 336, and the first window to clear 0.9 lies between 380 and
383, at ≈0.88–0.97 coverage. **The honest reading: clearing the 0.9 bar
requires integrating over essentially the entire 384-token body.** A
w = 383 reader is not a shortcut in any useful sense — it is whole-body
counting with a one-token blind spot, which is exactly what the committed
boundary rule means by "a window wide enough to contain the whole prefix
is not a shortcut, it is the task". What the criterion certifies is
whole-body integration to within a few tokens. It does not, and was never
claimed to, separate "exact counting" from "counting with a blind spot of
a few positions" — see §8.2, where that distinction turns out to be
measurable and to matter.

### 5.2 No window readout describes the model

Scores alone cannot separate *adoption* of a readout from coincidence, so
the model's per-episode parity bit was compared against each window
readout's (`agree` = fraction of episodes where they give the same
answer, including where both are wrong):

| cell | model EM | agree w/ w=288 | agree w/ w=380 | agree w/ w=383 | agree w/ w=384 (truth) |
|---|---:|---:|---:|---:|---:|
| k=7 | 1.0000 | 0.5063 | 0.9284 | 0.9818 | 1.0000 |
| k=8 | 0.9999 | 0.5027 | 0.9217 | 0.9788 | 0.9999 |
| k=15 | 0.9999 | 0.5006 | 0.8517 | 0.9593 | 0.9999 |
| k=16 | 0.9544 | 0.5091 | 0.8724 | 0.9993 | 0.9544 |

The pilot is **not** any bounded window reader: on k=7, k=8 and k=15 it is
right precisely where `w = 383` is wrong. The only cell where the two
nearly coincide is k=16, and §8.2 explains why. Its predictions are
`{even, odd}` on 100% of episodes across all four cells (0 predictions
outside the answer set).

---

## 6. The dip was real, and both sides of it were retained

Amendment 6 §A6.5.1 names the dip (0.4492 at it=40000) as the reason the
pass needed hardening, and assumed one retained checkpoint. In fact
`train.py` writes the two artefacts on different cadences — `save_full`
every 1000 steps, the final `save` after the loop — so
`full_par_curr_bdh_pilot.pt` holds **it=40000, the dip read itself**, and
`ckpt_par_curr_bdh_pilot.pt` holds **it=40500, the passing read**. Both
were re-scored through the identical path.

| step | k=7 | k=8 | k=15 | k=16 | `gate_par` @ n=16384 | bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|---|
| 40000 (dip) | 0.9999 | 0.9999 | **0.4344** | 1.0000 | **0.4344** | [0.4267, 0.4419] |
| 40500 (pass) | 1.0000 | 0.9999 | 0.9999 | 0.9544 | **0.9544** | [0.9512, 0.9575] |

**The dip is a property of the weights, not of the instrument.** At 64×
the sample size the it=40000 checkpoint still fails k=15 at 0.4344
[0.4268, 0.4420] — the n=256 gate read (0.4492) was accurate, not noisy.
So the trajectory through the consolidation window is genuinely
non-monotonic on one cell: the run's own log has `gate_par_k15` at
0.03516 (it=37500) → 0.96875 (38000–39500) → 0.44922 (40000) → 1.00000
(40500), while k=7 and k=8 sit at 0.97–1.00 throughout and k=16 moves only
between 0.953 and 1.000.

This does not touch the verdict — the retained endpoint is the it=40500
checkpoint, and it clears the bar at a tight CI — but it does sharpen
what the pass is a statement about. The run met a pre-registered stopping
rule and its endpoint checkpoint reproduces the pass under a 64× tighter
instrument; the arm was still oscillating on one cell 500 steps earlier.
Anyone reading the pre-registered next row (2–3 more BDH pilot seeds,
§A6.6) should expect seed-level and step-level variance on the k=15/k=16
cells and should decide in advance which step's checkpoint the rate is
computed on.

---

## 7. Contrast leg: the retained gptrope control

`ckpt_par_curr_s0.pt` (step 48000) **was retained** and was scored through
the identical path. Its n=256 reproduction is bit-exact against the run's
it=47999 row. At n=16384 it is the **constant-"even" readout, literally**:
EM 1.0000 on every even cell and 0.0000 on every odd cell, across all 16
curve cells including k ∈ {0, 1} — pair-min **0.0000**, agreement with the
true parity 0.0000/1.0000/0.0000/1.0000 on k=7/8/15/16. Its predictions are
100% the token `even`.

`ckpt_par_curr_s1.pt` is also on disk and can be re-scored on identical
terms if the coordinator wants both controls on the record; it was not
scored here (the task named one).

**This leg is a contrast, not a capability verdict.** Amendment 6 §A6.3(d)
forbids "the control cannot do this", and §A6.4 records why: the recipe
under test was chosen from a BDH observation and is not a neutral
instrument for comparing architectures. What is on the record is that the
matched control's re-scored endpoint sits at the constant-readout floor
that §A5 designed the paired-cell criterion to expose. The capacity
confound runs against the pilot — the control carries 48% more parameters
(9,762,816 vs 6,588,928) — so capacity does not explain the difference,
but "not explained by capacity" is not the comparative claim and is not
being made into one.

---

## 8. What Amendment 6 did not anticipate

### 8.1 Both sides of the dip were on disk

Covered in §6. The amendment treated the dip as an unresolvable worry
about instrument noise ("five noisy reads"). It was resolvable: the dip
checkpoint existed, and the dip is real. This is a strengthening of the
record in one direction (the gate at n=256 was reporting the weights
faithfully, at both readings) and a caution in another (the endpoint sits
on a genuinely oscillating trajectory).

### 8.2 The binding cell's residual 4.6% is one deterministic population

The k=16 cell scores 0.9544, and that shortfall is not diffuse noise. Of
its 747 errors at n=16384:

- **all 747 predict `odd`** — a clean parity flip, never a third token;
- **735 of them are exactly the episodes whose first marker sits at
  content position 0**, and **100% of that population is missed**
  (EM 0.0000, n=735, Wilson [0.0000, 0.0052]);
- every other first-marker-position bin scores 0.998–1.000;
- the remaining 12 errors are scattered with no visible structure.

Read on the committed span-profile axis (`p7/gates.py::gate_par_run`
§A5C.1 — "a w-token window is exact exactly when w ≥ span"), the pilot's
k=16 profile is flat at ~0.999 across the first three required-reach
quartiles and drops to 0.8154 in the last, and PART H localises the entire
drop to `first_pos == 0`.

**The obvious explanation is refuted by the data.** "The model reads a
383-token suffix window and ignores content position 0" would also
mispredict every `first_pos == 0` episode at k=15 (n=666), k=8 (n=348) and
k=7 (n=299). It does not: those score 1.0000, 0.9971 and 1.0000. The
failure appears **only** at k=16 — the top of the trained draw range
U{0..16} — and only there in combination with a marker at position 0.

So the residual is a real, sharp, reproducible failure mode that this
re-score can characterise but not explain, and explaining it would need a
perturbation probe on a *new* distribution, which Amendment 6 does not
license and which would need its own pre-registration. It is filed here
because it is the strongest concrete objection a reader can raise against
"counting", and because leaving it to be found later would be
misreporting. It does not change the verdict: the criterion is 0.9, the
statistic is 0.9544 with a lower bound of 0.9506, and the strongest
committed bounded readout on the same episodes is 0.5005.

### 8.3 The criterion certifies whole-body integration, not exactness

§5.1: only windows of width ≥ ~381 of 384 clear the bar. Combined with
§8.2, the precise claim this pilot supports is *the model integrates
marker evidence across the whole 384-token body within the trained count
range, exactly, except on episodes at the top count k=16 that carry a
marker at the first body position*. That is a narrower and more useful
sentence than "the model counts", and it is the one that should propagate.

### 8.4 Extrapolation collapses outside the trained range

§4: at k ≥ 23 the pilot is the constant-"even" readout. The T22 restriction
of the criterion to the trained range is doing real work; any future
write-up that says "the pilot learned to count" without "within the
trained range k ≤ 16" is overstating this result.

---

## 9. Verdict against Amendment 6 §A6.5 obligation 1, in its own words

> *"Offline re-score of the retained checkpoint. … Re-score on the frozen
> PAR cells at larger n, and run the committed closed-form ceiling family
> against the same pool. Citable only if counting survives at tighter CI
> and no bounded readout approaches it."*

- **"On the frozen PAR cells"** — satisfied and verified: 16/16 cells
  byte-identical to the committed shas, the enlarged pools prefix-stable,
  no new distribution.
- **"At larger n"** — n = 16384 per cell, 64× the gate's 256.
- **"Counting survives at tighter CI"** — **YES.** `gate_par` 0.9544,
  bootstrap 95% CI [0.9512, 0.9575], Bonferroni-conservative simultaneous
  lower bound 0.9506, against the 0.9 bar. The n=256 gate reading is
  reproduced bit-exactly first, so the instrument is the committed one.
- **"No bounded readout approaches it"** — **YES for the committed
  family**, whose max on the same episodes is 0.5005, a 0.4539 gap; and
  no window readout *describes* the model's function (§5.2). The
  extension sweep (§5.1) shows the family reaches the bar only at
  w ≳ 381 of 384, i.e. only where the committed boundary rule already
  classifies it as the task rather than a shortcut.
- **"A re-score that fails to reproduce supersedes the gate reading"** —
  not engaged; the re-score reproduces.

**Obligation 1 is discharged.** Obligation 2 (the n=1 marking) is a
standing requirement on every future citation, not a measurement, and is
carried in this document's header and in §10.

---

## 10. What this record does not license

Restated because §9 is the sentence people will quote.

- **No rate.** n = 1. Existence only. The pre-registered next row (2–3
  additional BDH pilot seeds under the identical recipe, §A6.6) has not
  been run; §6 gives a concrete reason to expect step- and seed-level
  variance when it is.
- **No comparative capability claim** (§A6.3(a)), and **no "the control
  cannot do this"** (§A6.3(d)). §7 is a contrast leg.
- **No 8B unlock.** The 8B PAR column stays BLOCKED (§A6.3(b), §A6.6).
- **The provenance limit stands** (§A6.4): the k-curriculum was selected
  on a BDH observation, and no control-favourable recipe was designed or
  searched for. A recipe chosen from one architecture's partial signal is
  not a neutral instrument for comparing architectures.
- **Trained range only.** k ≤ 16 (§8.4).
- **Whole-body integration, not certified exactness** (§8.3), with the
  k=16 / position-0 failure mode of §8.2 on the record.

---

## Provenance

| | |
|---|---|
| script | `results/p8/bench/par_pilot_rescore.py` |
| output | `results/p8/bench/par_pilot_rescore.txt` |
| raw shards | `results/p8/bench/par_pilot_rescore/*.json` |
| ceiling family | imported from `results/p8/bench/par_curriculum_shortcuts.py`; reproduces its `.txt` PART C on 15/15 rows at n=256 |
| run under re-score | `par_curr_bdh_pilot`, uuid `27943beb`, host `3bce8e177937`, git `4f6706d`, jsonl `results/p8/par_curr_bdh_pilot.3bce8e177937.27943beb.jsonl` |
| control | `par_curr_s0`, uuid `cc05387e`, host `d1d62d0a0785`, jsonl `results/p8/par_curr_s0.d1d62d0a0785.cc05387e.jsonl` |
| scored on | RTX 4090, torch 2.13.0+cu126, bf16, batch 64, `gate_fp32=False` |
| n | 16384 episodes/cell (gate: 256); bootstrap 20000 resamples, seed 20260817 |
| checkpoints | disk-only, never committed (`p8ops/mirror.sh all` is their backup path) |
