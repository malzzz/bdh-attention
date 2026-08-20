> **⚠ SCOPE CORRECTION 2026-08-20 — the headline pooled two laws, one of
> which failed its own launch gate.** `results/p8/par_shortcut_family_defect.md`
> shows the enlarged shortcut family reaching **0.6138** at the `k_hi = 8`
> criterion level, against that wave's own **0.55** launch-block — so the
> k8 rows rest on a task design that **FAILS**. `k_hi = 16` passes at
> **0.5410**.
>
> The published **11/12 vs 1/12** is `(5+6)/12` against `(0+1)/12`, pooling
> both. **Restricted to the certified law it is `BDH 5/6` against
> `gptrope 0/6`** — a smaller n, the same direction, and on ground that
> holds. The k8 half (BDH 6/6, gptrope 1/6) is retained as descriptive and
> may not carry a confirmatory claim.
>
> The architecture conclusion survives the restriction. The pooled
> *fraction* does not, and should not be quoted.

# PAR basin 2×2 — verdict

**The frozen reading order fires READING 1: architecture affects basin
escape. But the sharper result is a dissociation the pass rates hide —
architecture moves whether a run escapes the shortcut attractor; task
range moves how fast, not whether.**

Computed by `p9/par_basin_2x2_score.py`, committed at `4d54717` with 8 of
24 rows unrun, and amended at `b51e2c3` — with one row still running — to
route the decision through the non-circular statistic. Pre-registration:
`results/p9/prereg_par_basin_2x2.md`.

**This is exploratory by construction.** It was designed after observing
`par_shrink_s5`, a matched control, pass at the shrunk range. Every
number here is an estimate, not a test.

---

## 1. The factorial

| cell | pass@cap | early basin residence | median first passage |
|---|---|---|---|
| gptrope, `k_hi`=16 | **0/6** | 0.580 | — (all censored) |
| gptrope, `k_hi`=8 | **1/6** | 0.620 | 35500 |
| BDH, `k_hi`=16 | **5/6** | 0.200 | 38000 |
| BDH, `k_hi`=8 | **6/6** | 0.160 | **17000** |

Architecture: **11/12 versus 1/12**. Range, within architecture: 0/6 → 1/6
and 5/6 → 6/6, neither significant at n = 6 (§4 of the prereg; 1/6 vs 0/6
is p = 0.50).

---

## 2. The dissociation

**Range barely moves basin residence.** `|0.620 − 0.580| = 0.040` for
gptrope and `|0.160 − 0.200| = 0.040` for BDH — both under the frozen
0.10 threshold, so `range_resid` is false and Reading 2 does not fire.

**Range strongly moves acquisition speed.** BDH's median first passage
falls from **38000 to 17000** when the task shrinks — a halving — while
its pass rate barely changes (5/6 → 6/6). And 17000 is the *structural
floor*: the curriculum admits k = 8 at 16500 and the criterion needs two
consecutive gates, so no row can pass earlier. Four of six BDH×8 rows sit
exactly there; the others are 17500 and 22000.

So the two factors act on different things:

| | escape probability | escape speed |
|---|---|---|
| **architecture** | large (11/12 vs 1/12) | large (17000–38000 vs 35500/never) |
| **task range** | small, not significant | **large for BDH (2×)** |

That is a better-posed finding than "BDH solves PAR and the transformer
does not", and it is what the 2×2 was built to look for.

---

## 3. Correction — early residence does NOT predict outcome within an architecture

**I reported the opposite two rows ago and the complete factorial does not
support it.** On 16 rows I wrote that both anomalous rows "sit on the
correct side" of early basin residence. On 24 rows:

| | passers' `resid_early` | failures' `resid_early` | separated? |
|---|---|---|---|
| **within gptrope** | 0.520 (n=1) | 0.520, 0.520, 0.520, 0.560, 0.600, 0.600, 0.640, 0.640, 0.720, 0.720, 0.720 | **no — the passer is TIED with three failures** |
| **within BDH** | 0.080–0.600 (n=11) | 0.640 (n=1) | yes, but on a single failure |
| across all 24 | median 0.180 | median 0.620 | ranges overlap (0.52–0.60) |

The gptrope passer does not have the *lowest* early residence among
controls — it is **tied for lowest with three rows that failed**. And
`par_basin_bdh8_s5`, the final row, has `resid_early` **0.600** — deep in
the gptrope range — and passed at 17500, near the floor. It is a direct
counterexample to the within-architecture story.

**What survives:** early residence separates the *architectures* sharply
(BDH mostly 0.08–0.24, gptrope 0.52–0.72). **What does not:** using it to
predict which individual run escapes. The earlier claim was an artifact of
reading a partial factorial, and the row that broke it was the last one to
land.

---

## 4. What this does not license

- **No pooling into the confirmatory comparison.** BDH×16 is now 5/6, and
  5/6 against 0/6 would give a far smaller p than the phase's 0.0333.
  **Seeds 4–5 were added after seeing results**, so using them to
  strengthen a confirmatory claim is the outcome-selected escalation the
  CII pre-registration names as the M4 error. The confirmatory number
  stays **3/4 vs 0/6, p = 0.0333**. The extended cell is reported
  separately and never merged. The scorer prints this on every run.
- **No interaction test.** n = 6 per cell is badly underpowered for one
  (prereg §4). The dissociation in §2 is an *estimate*.
- **No architecture claim beyond PAR.** One synthetic task family. This
  says nothing about bits-per-byte, C-ii, or anything at 8Z scale.
- **The `k_hi`=16 range effect on BDH speed is confounded with the
  criterion cells changing.** At `k_hi`=8 the criterion reads
  {3,4,7,8}; at 16 it reads {7,8,15,16}. A shorter time-to-pass at
  `k_hi`=8 is partly "the cells are easier", not only "acquisition is
  faster". Separating those needs a run at `k_hi`=16 scored on the
  `k_hi`=8 cells, which is not in this wave.

---

## 5. Where this leaves the question

The question that opened this experiment — *does architecture change the
probability or speed of escaping the parity shortcut basin, and does that
interact with task range?* — has a partial answer. Architecture changes
both. Range changes speed, and its effect on probability is too small to
see at this n. Whether that is an interaction cannot be established here.

The mechanism remains unexplained. `resid_early` measures **time spent in
a hand-specified degenerate readout**, not a property of the loss
landscape, and §3 shows it does not track individual outcomes. Something
about the BDH arm makes the constant-parity solution less attractive early
in training, and this wave measures that it happens without saying why.

---

## 6. Provenance

24 rows: 12 reused from Phase 8 (recipe-verified from committed `args`),
12 new — 6 in the shrink wave, 6 here. All local RTX 4090, sequential
under `.gpu.lock`. Spec `p8ops/specs/par_basin_2x2.json`, manifest
`par_basin_2x2.manifest.jsonl` (immutable, committed pre-launch), rows in
`results/p9/`. Mirrored.
