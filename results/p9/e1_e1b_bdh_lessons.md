# E1/E1b — what the pretrained runs teach the BDH program

**Reference document.** Synthesis of E1 (`e1_pretrained.md`, `837fb12`) and
E1b (`e1b_forced_choice.md`, `9695f4e`) for the BDH campaign. Contains no
new measurements; every number is quoted from those two artifacts or from
`P9_REFRAME.md` / `PHASE9_CLOSE.md`. Written 2026-08-22.

E1/E1b pointed Track-A instruments at the pretrained Qwen3.8-27B — a
hybrid GDN architecture (48 GDN + 16 full-attention layers), the same
family the BDH program builds from scratch. Before these runs, no
Track-A measurement of a pretrained model existed (P9_REFRAME §6.1, E1:
"the single highest-leverage untouched cell in the portfolio").

---

## 1. The outcome was the reframe's third branch

P9_REFRAME §6.1 predicted three possible outcomes for E1: pretrained
models ace the families; they fail like the 10M controls (the families
are structurally strange); or they **split by family**, localizing which
control failures are scale artifacts.

The outcome was the third. Memory-profile of the pretrained teacher, on
the production-controlled forced-choice instrument (Wilson 95% CIs in
`e1b_27b.json`):

| capability | teacher FC | chance | E1 gen-EM |
|---|---|---|---|
| recall (rec) | **1.000** [0.985, 1.000] | 0.25 | 0.641 |
| retained binding (u-retain) | **0.976** [0.933, 0.992] | 1/3 | — |
| flip-flop state (ff value) | **0.661** [0.589, 0.727] | 0.113 | 0.226 |
| updated binding (u-latest) | **0.419** [0.337, 0.505] | 1/3 | — |
| parity (par) | **0.254** [0.204, 0.311] | see §3 | 0.000 |

Consequences for the campaign:

- **The §7 abandonment condition did not fire.** Pretrained models do
  NOT fail the families the way the 10M controls do. The
  instrument-skeptical reading of Phase-8 control failures is not
  vindicated; the scale-artifact reading is.
- **Storage versus selection, seen in the teacher.** The retain/latest
  split mirrors the program's own central dissociation (P7/F2:
  stored_mass 0.797 with query_blind_rate 0.99). The teacher stores
  bindings near-perfectly (0.976) and fails to select the superseding
  value (0.419). Overwrite is a selection problem at 27B too — which is
  exactly where BDH's delta-update mechanics are supposed to earn their
  place.

## 2. Parity competence is curriculum-emergent, not pretrained

Phase 9's PAR result (`PHASE9_CLOSE.md` §1.3): simultaneous mixed-parity
competence at 68–72% for BDH rows against 0% for matched transformers,
6/6 rows vs 0/6 at every threshold.

E1b adds the missing third data point: **the pretrained hybrid-GDN
teacher has no parity memory at all** — FC 0.254 on a pool where a
counting model scores ≈1.000 (see §3), flat across k∈{2,4,8,16}
(0.344/0.203/0.266/0.203), with no count dependence. Parity is not
delivered by pretraining at this scale and data, in either a small
transformer or a frontier GDN hybrid. BDH's curriculum-induced parity
therefore remains a genuine emergence — and the reference for "did the
bdh model learn to count" is now a measured floor, not an assumption.

## 3. Instrument finding: the par pool is all-even — and the teacher's floor is a lexical bias

E1b's audit (`e1b_forced_choice.md`) found that `par_eval_episodes`'
k ∈ {2,4,8,16} are **all even**: every one of 256 episodes has answer
"even". Two consequences carried into any future parity evaluation:

1. **Constant-predictor degeneracy.** Always-even scores 1.000 on this
   pool; the pool cannot separate counting from a prior. The prereg's
   chance=1/2 assumed balanced answers and was wrong for this pool.
   Any future parity battery — for bdh models or anyone else — needs
   mixed-parity k, and its shortcut family certified *before* launch
   (this is `PHASE9_CLOSE.md` §4 item 4, now with a concrete defect
   named).
2. **The teacher's measured floor is an "odd" lexical bias, not
   chance.** 191/191 wrong trials were even-answer episodes ranked
   "odd" above "even"; the teacher picks "odd" almost always
   (65/256 even picks). For bdh models without pretrained lexical
   priors the floor may differ; a no-op/constant control belongs in the
   battery either way.

## 4. Method: the generation gate understates memory — bdh evaluations need both gates

E1's generation-EM ordering (rec 0.641 > u 0.336 > ff 0.226 > par 0.0)
was production-contaminated; the forced-choice readout reordered the
landscape (§1 table). From-scratch bdh models have weaker
production/format behavior than the 27B, so generation-EM alone would
systematically understate what their mechanisms learned.

Both gates are now validated and ready for bdh checkpoints:

- generation gate: Track-A's existing readers (byte-position, per the
  original design);
- forced-choice gate: `p9/e1b_forced_choice.py` — closed-set
  continuation log-prob ranking. For byte-level bdh models the same
  formula applies on the byte vocabulary (candidates are byte
  sequences; no tokenizer needed), which removes the one portability
  concern.

Validation record: 0 boundary anomalies across 1,024 episodes, all
instrument checks green, FF unset-exclusion identical to E1 (79/256),
episode pools byte-identical across gates by construction (imported
frozen builders).

## 5. What this does NOT license

- No bdh capability claim from teacher numbers — these are reference
  values, not bdh measurements.
- The teacher profile is one checkpoint, one architecture instance —
  the same scope clause PHASE9_CLOSE §3 attaches to every Phase-9
  number attaches here.
- Forced-choice measures ranking over episode-internal candidates:
  presence of information, not its usability. Both instruments are
  always reported together.
- The FF metric remains value-trials-only (unset trials have no
  candidate structure).

---

## Provenance

E1: prereg `add2bf7`, adapter+validation `537c2de`, results `837fb12`.
E1b: prereg `8cabd9d`, adapter+validation `c0c7d8f`, results `9695f4e`.
Reframe predictions: `P9_REFRAME.md` §6.1, §7. Phase-9 close:
`PHASE9_CLOSE.md` §1.3, §4.
