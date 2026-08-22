# E1b results — forced-choice readout of the E1 episodes on Qwen3.8-27B

Preregistration: `results/p9/prereg_e1b_forced_choice.md` (committed alone,
`8cabd9d`). Instrument = closed-set continuation log-prob ranking — one
teacher-forced forward per episode, no generation. Purpose: resolve E1's
memory-vs-production ambiguity family by family.

## Setup

- **Model:** Qwen3.8-27B, HF revision `1d4bf0f2…` (identical revision to
  E1), bfloat16, GPU-resident on RunPod A100-80GB PCIe `0xngoykfrinkoj`
  ($1.39/hr). Byte-identity: pod safetensors index sha256
  `77042094076611b6…` == local campaign snapshot
  `/data/repos/qwen38-qua-moe/models/Qwen3.8-27B/` sha256
  `77042094076611b6…`; 1199 tensors, 55,562,855,904 bytes. (E1's doc quoted
  `987cab78…` for the index; that prefix does not reproduce from the flat
  copy's index file — flagged for the record; today's direct pod-vs-local
  comparison plus identical revision and tensor inventory establish identity.)
- **Episodes:** byte-identical to E1 (imported frozen builders, same seeds),
  n=256 per family (par = 64 per k ∈ {2,4,8,16}). Condition: raw only (chat
  excluded per prereg — E1 established chat is uniformly 0.000).
- **Instrument checks (before reading numbers):** candidate round-trip ok
  (all nonces + even/odd); candidate set sizes u=3, ff=6–13 (mean 9.09),
  par=2, rec=4; boundary anomalies **0** across all 1,024 episodes.

## Headline (forced-choice accuracy, Wilson 95% CI), joined to E1

| family | E1 gen-EM | E1b FC [CI] | chance | mean margin |
|---|---|---|---|---|
| u (bind/update) | 0.336 | **0.695** [0.636, 0.748] | 0.333 | +1.505 |
| ff (flip-flop, value) | 0.226 | **0.661** [0.589, 0.727] | 0.113 | +1.203 |
| par (parity) | 0.000 | **0.254** [0.204, 0.311] | (see audit) | −0.420 |
| rec (recall) | 0.641 | **1.000** [0.985, 1.000] | 0.250 | +7.502 |

FF: 79 `<unset>` trials excluded (no answer to rank), 177 value trials
scored — identical split to E1. Ties: 6 (par), 0 elsewhere.

## Pre-registered grid, applied

| family | generation-EM | forced-choice | read |
|---|---|---|---|
| rec | pass (0.641) | 1.000 ≫ | **production-limited** — recall memory at ceiling; generation halved it |
| u | partial (0.336) | 0.695 ≫ | **production-limited** — binding memory present |
| ff | fail (0.226) | 0.661 ≫ chance | **production-limited** — flip-flop state is tracked in memory |
| par | fail (0.000) | not above chance | **memory null** (see audit for the corrected argument) |

**The open question from E1 is resolved:** u/ff/rec generation failures were
dominated by production (retrieve-and-emit), not memory. par=0.000 was NOT a
production artifact — parity counting is genuinely absent.

## Audit finding 1: the par pool is all-even — the chance level in the prereg was wrong for it

`par_eval_episodes` was run at k ∈ {2,4,8,16} — **all even** — so every one
of the 256 par episodes has answer "even". The prereg's chance = 1/2 assumed
balanced answers; on this pool the constant strategies score 1.000
(always-even) and 0.000 (always-odd), so the FC number must be read against
those, not against 1/2.

Observed behavior: the model picks "odd" almost always — **191/191 wrong
trials are even-answer episodes where "odd" out-ranked "even"**; the 65
correct trials are the only even picks. Per-k: k2 0.344, k4 0.203, k8 0.266,
k16 0.203 — flat, no count dependence. A model with parity information would
score ≈ 1.000 here (every answer is "even"); instead the ranking is a
near-constant lexical preference. **Memory null confirmed**, on a sharper
argument than the prereg's chance comparison.

## Audit finding 2: u's split localizes the binding deficit to overwrite

Pre-registered secondary split (probe_kind):

| u probe kind | FC [CI] | n |
|---|---|---|
| retain (undisturbed key) | **0.976** [0.933, 0.992] | 127 |
| latest (updated key) | **0.419** [0.337, 0.505] | 129 |

The pretrained model retrieves single bindings almost perfectly when nothing
overwrote them; the deficit is selecting the *latest* value over the old one
(3-way choice incl. the superseded value — 0.419 is above the 1/3 chance but
far below retain). Binding memory ≠ update memory.

## Interpretation caveats

- Forced-choice measures **ranking over episode-internal candidates** —
  weaker than calibrated retrieval. Above-chance FC establishes presence of
  the information, not its usability; the numbers are never presented as
  "the" capability level for a family, and FC is a different instrument from
  generation-EM (both reported, per prereg).
- The par read depends on the audit's corrected argument (all-even pool);
  the prereg's par chance level is superseded by it and recorded as such.
- FF's honest metric remains value trials only; unset trials have no
  candidate structure and were excluded, count reported (79/256).

## What stands

1. **par = 0.000 survives the production-controlled readout: a memory null.**
   The pretrained 27B does not count marker parity on these episodes at any
   tested k.
2. **E1's family ordering was production-contaminated.** In memory terms:
   recall ≈ ceiling (1.000) > retained binding (0.976) > flip-flop state
   (0.661) > updated binding (0.419) > parity (null). The generation gate
   understated every family except par.
3. Update/overwrite, not binding or production, is the specific locus of
   u's weakness.

## Provenance

- Pod: RunPod A100-80GB PCIe `0xngoykfrinkoj`, $1.39/hr, deleted after the
  run (`runpodctl pod delete`, pod list empty). Note: the first create hung
  in `--wait` because port 22 was not published; fixed via
  `runpodctl pod update --ports 22/tcp`.
- Model: HF `Qwen/Qwen3.8-27B` revision `1d4bf0f2…`; pod-vs-local identity
  per sha256 comparison above.
- Artifacts: `results/p9/e1b_27b.json` (per-episode rows incl. margins,
  probe_kind, k), `results/p9/e1b_27b.log`.
- Adapter: `p9/e1b_forced_choice.py` (committed `c0c7d8f` with the 0.6B
  validation `results/p9/e1b_06b_local.json`).
