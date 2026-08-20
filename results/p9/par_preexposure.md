# PAR pre-exposure: not revelation, not capability — **simultaneity**

**Answer to the pre-exposure question, read off committed logs at zero
GPU cost: BDH does *not* already know k = 8 before it appears in
training. It scores 0.000 at it = 16000 and ~1.000 one gate later. That
is adaptation, not revelation.**

**But the measurement found something better than either hypothesis. At
the first gate after k = 8 enters, *every row in both arms* acquires it —
12/12, to ≥ 0.93. What differs is whether the row can hold k = 7 at the
same time: BDH 4/6, gptrope 0/6.**

The arms do not differ in what they can *reach*. They differ in what they
can hold *simultaneously*.

---

## 1. The re-run was unnecessary

The proposed probe was to retrain to `--cap 16000` (checkpoints are
rolling last-2, so no 16000 checkpoint survives), freeze, and evaluate on
unseen k. **That is already in the data.** `train.py` logs
`gate_par_k3/k4/k7/k8` at *every* gate, every 500 steps, for every row —
and `par_stage_v1` at `k_hi = 8` does not admit k = 8 into the training
window until it > 16000. So **the gate at it = 16000 is a pre-exposure
measurement of k = 8**, taken on the original trajectory, for all twelve
`k_hi = 8` rows.

No re-run. No new seeds. No trajectory-reproduction question. The cost
was one query against committed JSONL.

---

## 2. Pre-exposure: adaptation, decisively

`k = 8` scores at it = 16000, before the model has ever trained on it:

| arm | `k8` @ 16000 |
|---|---|
| BDH ×6 | 0.000, 0.000, 0.000, 0.000, 0.000, **0.359** |
| gptrope ×6 | 0.000, 0.000, 0.000, 0.000, 0.035, **1.000** |

Five of six BDH rows are at exactly zero. **Hypothesis (R), revelation, is
dead** — nothing is being revealed, because nothing is there. The models
that pass at 17000 do so having gone 0.000 → ~1.000 in a single 500-step
gate interval, i.e. roughly 1,100 k = 8 episodes.

*(The one gptrope row at 1.000 pre-exposure, `par_shrink_s0`, is not a
counterexample: it sits in the constant-**even** readout at that moment,
which scores 1.000 on every even cell and 0.000 on every odd one. Its
`k7` is 0.000. That is the shortcut, not counting — and it is exactly why
a single-cell EM cannot be read on its own.)*

---

## 3. The finding: acquisition is universal; simultaneity is not

At it = 16500, the first gate after k = 8 enters the window:

| row | arm | `k7`→ | `k8`→ | held both ≥ 0.9? |
|---|---|---|---|---|
| `par_shrink_s0` | gptrope | 0.000 | 1.000 | no |
| `par_shrink_s1` | gptrope | 0.000 | 1.000 | no |
| `par_shrink_s2` | gptrope | 0.000 | 1.000 | no |
| `par_shrink_s3` | gptrope | 0.000 | 1.000 | no |
| `par_shrink_s4` | gptrope | 0.000 | 1.000 | no |
| `par_shrink_s5` | gptrope | 0.211 | 0.930 | no |
| `par_shrink_bdh_s0` | BDH | 0.988 | 1.000 | **YES** |
| `par_shrink_bdh_s1` | BDH | 1.000 | 0.973 | **YES** |
| `par_basin_bdh8_s2` | BDH | 0.961 | 1.000 | **YES** |
| `par_basin_bdh8_s3` | BDH | 0.000 | 1.000 | no |
| `par_basin_bdh8_s4` | BDH | 0.961 | 1.000 | **YES** |
| `par_basin_bdh8_s5` | BDH | 0.000 | 1.000 | no |

**All 12 rows reach `k8` ≥ 0.93 within one gate of exposure.** Acquiring
a single cell is trivial for both architectures.

**Held both: BDH 4/6, gptrope 0/6.**

And the control's transition is a **parity flip**, not learning: at 16000
it is constant-*odd* (`k7` = 1.000, `k8` = 0.000); at 16500 it is
constant-*even* (`k7` = 0.000, `k8` = 1.000). It switched phase when the
top of the training window moved from an odd k to an even one. It never
counted; it tracked the parity of the most recent load.

The two BDH rows that failed to hold both are exactly the two that passed
latest — `s3` at 22000 and `s5` at 17500 — and the pattern is consistent
rather than coincidental.

---

## 4. Why this reframes the whole PAR family

Three successive framings, each replaced:

1. *"BDH can solve PAR and the matched transformer cannot."* — dead;
   a control passed at `k_hi` = 8.
2. *"Task range explains the contrast."* — dead; range does not move
   basin residence, only speed.
3. *"BDH escapes the shortcut regime and the control does not."* — true
   but unmechanised.

**This is the mechanism, stated concretely: the constant-parity readout
scores 1.000 on one parity class and 0.000 on the other. A criterion that
is a min over adjacent-parity pairs therefore reads 0 for it, by
construction. Both architectures acquire whichever single class the
training distribution currently emphasises, essentially instantly. Only
BDH holds two adjacent classes at once.**

That is why `par_gate_ks` uses adjacent-parity pairs, and this is the
first direct measurement that the instrument is discriminating the thing
it was designed to discriminate — measured at the transition, not
inferred from terminal states.

---

## 5. Scope and non-licences

- **Twelve rows, one task family, `k_hi` = 8 only.** The equivalent
  transition at `k_hi` = 16 (k = 16 entering at the analogous point) is
  not analysed here and should be, since it is free by the same method.
- **"Holding both" is measured at a single gate.** `par_basin_bdh8_s2`
  held both at 16500 and 17000 and then *lost* it at 17500
  (`k7` = 1.000, `k8` = 0.000), so simultaneity is not stable even where
  it occurs. Stability is a separate question and is **not** established
  by this record.
- **This says nothing about counting per se.** "Holds two adjacent
  parity classes" is weaker than "counts", and the shortcut family caps the
  *pair* well above 0 — **0.6138 at the criterion level under the
  enlarged family**, not the 0.5117 originally on record; the committed
  family omitted prefix-window members
  (`results/p8/par_shortcut_family_defect.md`). A pair-min of 1.000 is
  still clear of it. {9,10}, {11,12} and {13,14} have **no audit and no
  pinned eval pool** and must not be read until both exist.
- **No new comparative statistic.** This re-reads committed rows; it
  creates no new arm and re-scores no confirmatory claim.
- The proposed re-run design is **withdrawn as unnecessary**, not
  executed and reported.

---

## 6. Provenance

Read from committed per-gate JSONL in `results/p8/` and `results/p9/`.
No GPU. The design that this supersedes is at
`scratchpad/preexposure_design.md`; an adversarial pass over it was
running concurrently and its fifth lens was pointed at exactly this
possibility.
