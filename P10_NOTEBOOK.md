# P10 — Research notebook: the competence recipe

**Append-only.** Entries are never edited or deleted; corrections get a
new entry that names the one being corrected. Branch `fable-phase10`,
forked from `fable-phase9` @ `335b2f7` (never merged back — genealogy
preserved). Proposal: `PHASE10_PROPOSAL.md`. Evidence base:
`results/p9/e1_e1b_bdh_lessons.md`.

Operating discipline for this phase (carried from `CLAUDE.md`):
`.gpu.lock` for all CUDA work, `.git.lock` flock + explicit paths for
commits, checkpoints disk-only, `results/p7/` frozen, the repo python is
`/data/repos/bdh-poc/.venv/bin/python` with
`PYTHONPATH=/data/repos/bdh-attention`, and `p7/test_harness.py` must
end `ALL HARNESS TESTS PASS` after any trainer-import-touching change.

---

## Entry 000 — phase opened (2026-08-22)

- Coordinator adopted `PHASE10_PROPOSAL.md`; branch `fable-phase10`
  created from `fable-phase9` @ `335b2f7` after pushing fable-phase9
  (`0d1c82f..335b2f7`).
- Phase objective, restated: a single fixed recipe under which ≥3/4
  seeds pass the full dual-gate battery (binding, recall, overwrite,
  parity), with bars pre-registered before the wave.
- Steps as proposed: **10.0** instrument repair (mixed-parity pool with
  pre-launch shortcut certification; dual-gate harness ported to bdh
  checkpoints; smoke on existing par-basin checkpoints) → **10.1** lever
  matrix at P7 scale (cell A curriculum-only vs cell B curriculum +
  targeted distillation, ≥4 seeds/cell, endpoint = lottery rate) →
  **10.2** conditional 150M rung with the winner recipe.
- Standing constraint carried from E1b: distillation in cell B can
  transfer only what the teacher has (recall/retain/production); parity
  and overwrite stay on the task curriculum because the teacher has no
  parity and weak overwrite (FC 0.254 / 0.419).

## Entry 001 — 10.0 work order (2026-08-22)

Sequence for the instrument-repair step, each artifact committed before
the next starts:

1. **Survey the par-basin harness** — the bdh8/bdh16 checkpoints in
   `results/p9/` were trained by Phase-9's PAR-basin code; find that
   trainer and its eval path before touching anything. (Checkpoint sizes
   ≈38 MB per PHASE9_CLOSE §4; training ran on one 4090.)
2. **Mixed-parity pool, new variant** — the frozen `par_eval_episodes`
   (k ∈ {2,4,8,16}, all even) is NOT modified; the redesign ships as a
   new generator with odd-k cells included, in Phase-10 code.
3. **Shortcut certification before launch** — per PHASE9_CLOSE §4 item
   4 and the lessons doc §3: constant-predictor controls, per-cell
   shortcut ceilings audited max-over-family style (with the Phase-9
   lesson that max-over-family audits are monotonically optimistic —
   finding a shortcut falsifies, failing to find one does not certify).
4. **Byte-level FC gate** — port `p9/e1b_forced_choice.py`'s scoring
   formula to bdh checkpoints (byte vocabulary; the formula is
   tokenizer-free by construction). Generation gate: the existing
   Track-A readers.
5. **Smoke both gates** on one bdh8 and one bdh16 par-basin checkpoint.
   Explicit non-goal: no competence claim from this smoke — those
   checkpoints were trained for a different question.

Only after 1–5 land does the 10.1 pre-registration (bars, cells, seeds,
decision rule) get written and committed alone.

## Entry 002 — harness survey, and a correction to 001 (2026-08-22)

Survey of the par-basin machinery (item 1 of entry 001), from the code:

- **Trainer**: `p7/train.py` — `--model bdh|gptrope`, `--data par`,
  `--par-k-hi`, `--par-curriculum`, cap 48000 steps, block 512, batch 16,
  `--gate-every 500`, `--gate-n 256`, `--tag`, `--outdir`. The basin
  rows (`par_curr_bdh_*`, `par_shrink_bdh_*`, `par_basin_bdh{8,16}_s*`)
  were trained through this CLI; recipe args are recorded in
  `p9/par_basin_2x2_score.py`'s header.
- **Generation gate**: `p7/gates.py` — byte-position argmax exact-match
  over the V3.1 byte vocabulary, i.e. the original Track-A gate.
  `gate_par(k_hi)` = **min over adjacent-parity pairs** (k_hi=16 →
  {7,8,15,16}); both parities always present, so a parity-constant
  readout scores 0 *by construction* (gates.py §par_gate_ks). Pool seeds
  are separated by assertion (REC 778-781, U 898-951, FF 980-989,
  PAR 1077-1141, running 1177).
- **Basin scorer**: `p9/par_basin_2x2_score.py` — pass@cap at BAR 0.9,
  early-basin residence, median first passage.
- **Checkpoints**: `results/p9/{ckpt,full}_par_basin_bdh{8,16}_s{2..5}.pt`,
  disk-only per policy; ≈38 MB models, one-4090 trainable.

**Correction to entry 001 item 2.** The campaign's own parity gates are
already parity-balanced by design — the constant-predictor degeneracy
found in E1b lives in the *eval pool E1/E1b selected* (k ∈ {2,4,8,16},
all even), not in the par-basin training/gate machinery, which always
pairs adjacent parities. The 10.0 redesign target is therefore:
(a) a Track-A-style cross-model eval pool with mixed parity (so E1-line
comparisons stop resting on a degenerate pool), aligned with the
adjacent-pair design the gates already use; and (b) the byte-level FC
port. No change to the frozen training-time gate pools — they are
committed Phase-8/9 artifacts.

Next: FC-gate port to bdh checkpoints (item 4), then the mixed-parity
pool variant (item 2), then smoke (item 5).
