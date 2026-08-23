# PRE-REGISTRATION — 10.1 lever matrix: curriculum vs curriculum + targeted distillation

**Status: PRE-REGISTRATION ONLY. Committed alone before any 10.1
training run, per convention. Nothing in this document is a result.
Amendments are append-only; the original text stays verbatim.**

## Question

What makes acquisition reliable? Phase 7 showed binding under the
distance curriculum in 3 of 4 seeds; Phase 8 shipped the all-family
`mix` recipe with a pre-registered criterion conjunction but never
measured its lottery rate across seeds. E1b measured the teacher
profile the bars below are derived from. This experiment adjudicates
one hypothesis: **the acquisition lottery is a signal-quality problem,
not an architecture problem** — tested by adding targeted teacher
distillation to the frozen Phase-8 recipe and measuring the lottery
rate with a dual-gate battery.

## Organism and protocol lock (frozen, no changes in-wave)

- Trainer: `p7/train.py` at the commit this preregistration is
  committed with. BDH arm defaults: `--model bdh --mult 32 --nh 8
  --n-layer-bdh 6 --n-embd 256 --norm denom --rope` (the P7/P8
  organism), vocab V3.1.
- Schedule: 48k-step cap, single cosine (`--lr-horizon 0`), batch 16,
  block 512, gate cadence 500, gate-n 256 — the phase-wide protocol.
- **Stage 1:** `--recipe mix` (MixedStreamer REC .375 / U .1875 / FF
  .1875 / LM .25, F3 curriculum on REC). Criterion (Phase-8 SH-U1):
  gate_k4 ∧ gate_u_latest ∧ gate_u_retain ≥ 0.9 twice consecutively →
  +2k consolidation.
- **Stage 2:** `--data par --par-k-hi 16` (ParStreamer PAR .75 / LM
  .25). Criterion: gate_par ≥ 0.9 twice consecutively → +2k. Stage 2
  warm-resumes the Stage-1 checkpoint; both stages count toward the
  seed's wall budget.
- Gate numerics: bf16 autocast fast lane (`p7/gates.py`), unchanged.

## Cells

- **Cell A — curriculum only.** The protocol above, nothing else.
  6 seeds (seed_data 10 000–10 005).
- **Cell B — curriculum + targeted distillation.** The same protocol
  plus a distillation term from the Qwen3.8-27B teacher (local,
  CPU-offloaded; revision `1d4bf0f2…`, identity per E1b provenance):
  - byte-marginal KL to the teacher on **LM-filler rows, REC rows, and
    U-retain probe positions** — the segments where teacher FC is at or
    near ceiling (E1b: rec 1.000, retain 0.976);
  - **task loss only** on U-latest probe positions, FF probes, and all
    PAR rows — the teacher has no parity (FC 0.254 on a balanced read)
    and weak overwrite (0.419), so its signal provably cannot teach
    those; distilling them would inject a wrong teacher.
  - The teacher is never run inside the training loop. The signal is
    precomputed offline over the finite episode/filler streams and
    loaded as targets; the precompute is part of the pilot below.
  - 6 seeds (seed_data 20 000–20 005).

**Pilot obligation (cell B, before the wave):** the distillation
pipeline must pass one implementation check on one seed — the KL term
is finite, nonzero, and produces nonzero finite gradients into student
parameters on the registered segments, and the registered segment mask
is verified against 20 sampled rows per segment type. A failed pilot
abandons cell B (filed as such); 10.1 then proceeds as single-cell A
answering "did the Phase-8 mix recipe already solve the lottery?"

## Endpoints

**Primary: lottery rate** = fraction of seeds that PASS, where PASS =
all of:

1. Stage-1 criterion fired before cap;
2. Stage-2 criterion fired before cap;
3. final-checkpoint dual-gate bars (per family, Wilson 95% CI lower
   bound ≥ bar):

| family / split | gate | bar | rationale (E1b teacher) |
|---|---|---|---|
| rec | FC, E1 pool n=256 | 0.95 | teacher 1.000 — match |
| u retain | FC, E1 pool | 0.90 | teacher 0.976 — match |
| u latest | FC, E1 pool | 0.60 | teacher 0.419 [0.337, 0.505] — beat the CI |
| ff value | FC, E1 pool | 0.60 | teacher 0.661 — match |
| par | FC, P10 battery (6 cells × 32) | 0.90 | teacher floor 0.254; par-trained rows ≈0.98–0.99 |
| par | FC, E1 pool n=256 | 0.90 | out-of-curriculum probe |

FC scoring: `p10/fc_gate.py` at this prereg's commit (E1b formula on
the V3.1 byte vocabulary; episodes byte-identical to E1; battery per
`p10/pool.py`). Generation gates are the training-time criterion
records (they fire or don't — no re-scoring).

**Secondary:** per-family FC and margin distributions per seed;
first-passage step of each criterion; Stage-1/Stage-2 wall steps.
Reported, not adjudicated.

## Decision rules (registered before the wave)

With 6 seeds per cell (granularity 1/6):

- **Teacher signal is the lever:** lottery(B) ≥ lottery(A) + 2/6 AND
  lottery(B) ≥ 3/6 → 10.2 scales the cell-B recipe.
- **No lever effect:** |lottery(B) − lottery(A)| ≤ 1/6 → the direction
  turns to the update-rule axis (P9_REFRAME E5: Hebbian vs gated-decay
  vs delta at matched params) before any scale spend.
- **Lottery already solved:** lottery(A) ≥ 4/6 → the Phase-8 recipe is
  reliable as-is; cell B is moot, 10.2 proceeds with recipe A.
- Anything else is reported as unresolved with the smallest separating
  follow-up priced — no post-hoc re-readings.

## Kill criteria

- Cell-B pilot failure → cell B abandoned, filed; single-cell A run.
- Both cells lottery-bound (lottery ≤ 2/6 each) → the proposal's kill
  fires only after the update-rule axis also fails to separate
  overwrite; until then the claim stands as "recipe problem, open."
- Any gate whose instrument check fails (candidate round-trip, battery
  balance, boundary of pool-vs-training overlap) stops the wave before
  any family number is read.

## Instrument lock and provenance

- Dual-gate harness validated and shown able to fail: notebook entries
  003–004 (par-trained checkpoints ≈0.98–0.99 on par; chance-or-below
  with tie-dominated rows on untrained u/ff/rec; cross-check with the
  training-time generation gate at ceiling).
- Episode pools: E1's frozen pools (seeds per `p7/gates.py`); P10
  battery seeds 2777–2793 (clear of all committed ranges). Training
  streams use seed_data offsets 10 000+/20 000+ — disjoint from every
  eval pool by construction.
- Harness commit, trainer git rev, and GPU/host identity are stamped
  into every run header by the trainer (package T2) and into the FC
  artifact JSONs.

## Scope

One organism scale (the P7/P8 30M-class BDH), one recipe family
(mix + par), two cells. Nothing here licenses a claim about scales,
architectures, or recipes not run. Cell B's result is a statement
about teacher signal at THIS scale, not about distillation in general.
PASS is a conjunction — a seed failing any one bar is a fail, and the
failure is reported per-bar, not pooled away.

---

## Amendment 1 — signal operationalization (2026-08-23, pre-pilot)

Appended per the append-only convention; the original text above stands
verbatim. The registered "byte-marginal KL to the teacher" is refined
per segment to match the registration's own rationale (which cites
teacher FC, a candidate-level instrument):

- **REC rows and U-retain probe positions:** KL(teacher ∥ student) over
  the episode's closed candidate set (the E1b scoring mechanism),
  temperature T = 1.0; teacher targets are candidate log-probs
  normalized over the candidate set. Student side: the same candidate
  log-probs the FC gate scores.
- **LM filler rows:** KL of the teacher's next-byte marginal (teacher
  BPE token mass summed per leading byte, one forward per scored
  position) against the student's V31 next-token distribution
  marginalized to first bytes. Scored positions are subsampled; the
  dosage is fixed by the pilot and registered here by amendment before
  the wave.
- **U-latest probe positions, FF probes, PAR rows:** unchanged — task
  loss only.

Cells, seeds, bars, decision rules, and kill criteria are unchanged.
The wave-integration mechanism (replaying the seeded-deterministic
streamer to align precomputed targets with the exact training horizon)
is registered as the post-pilot design obligation; the pilot validates
the pipeline on generator-equivalent rows without touching `p7/`.
