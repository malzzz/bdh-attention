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

## Entry 003 — byte-level FC gate ported and smoked (2026-08-22)

`p10/fc_gate.py` ports the E1b formula to the V3.1 byte vocabulary.
Every answer in these families (nonces, "even"/"odd") is a single V3.1
token, so the continuation is exactly one token and FC scoring is a
single gathered log-prob at the answer position — no tokenizer boundary
exists to misalign, unlike the BPE case. Reuses: frozen E1 episode
builders (`p9.e1_pretrained.build_episodes`), E1b candidate logic
(`p9.e1b_forced_choice.candidates_for`), and GateRunner's fast lane
(`p7.gates._pad_tensors`, right-pad exact under strict causality, bf16
autocast unless `--fp32`). Checkpoint loading rebuilds the config
recorded in the `.pt` (never guessed); supports BDH and RoPEGPT.

**Smoke** (work-order item 5), both checkpoints, n=64, all four
families, E1 pool. Instrument checks: 336 candidate strings round-trip
through V3.1. Artifacts `results/p10/fc_smoke_bdh{8_s2,16_s4}.json`.

| family | bdh8_s2 FC | bdh16_s4 FC | chance |
|---|---|---|---|
| par | **0.984** [0.917, 0.997] | **0.984** [0.917, 0.997] | 0.5 |
| u | 0.094 | 0.016 | 1/3 |
| ff (value) | 0.000 | 0.000 | 0.115 |
| rec | 0.047 | 0.016 | 0.25 |

- par per-k, BOTH checkpoints: k2 1.0, k4 0.9375, k8 1.0, k16 1.0.
  bdh8_s2 was trained at k_hi=8 and scores FC 1.0 at k16 — FC
  generalization past the trained range (the generation gate's last
  logged record for that row, it=19000, shows k7 0.0 / k8 1.0; the row
  went on to pass pass@cap in the Phase-9 basin verdict).
- u/ff/rec sit at-or-below chance with margins ≈ 0 and tie-dominated
  rows (45–58 ties of 64) — exactly what a par-only-trained model
  should give on binding families. The gate discriminates the trained
  family from the untrained ones.
- Cross-check against the generation gate: bdh16_s4's training log
  shows gate_par 0.969 at it=35000 (adjacent-pair EM); FC on the
  same checkpoint is 0.984 — the two gates agree at ceiling.

## Entry 004 — mixed-parity battery (2026-08-22)

`p10/pool.py` (work-order item 2): cells {3,4,7,8,15,16}, n per cell,
seeds 777+2000+k — clear of every committed pool range (REC 778-781,
U ≤ 951, FF 977-989, PAR 1077-1141, PAR_RUN 1177, FF_S1 1677+). Frozen
generator, same grammar; only k cells and seeds differ from E1's
selection. Constant-predictor ceiling: always-even and always-odd both
score exactly 0.5 by construction. Wired into fc_gate as
`--par-pool battery`; balance check runs as an instrument check.

Validation on bdh16_s4 (n=32/cell = 192 episodes, artifact
`results/p10/fc_battery_bdh16_s4.json`): balance 96 even / 96 odd, all
answers match parity; FC **0.990** [0.963, 0.997], uniform across cells
(k3 1.0, k4 1.0, k7 1.0, k8 0.969, k15 0.969, k16 1.0) — odd k handled
as well as even k.

**Scope note carried forward:** battery cells are the training-time
curriculum cells for the k_hi=16 rows, so the battery measures trained
capability in-distribution; the E1 pool (k ∈ {2,4,8,16}) remains the
out-of-curriculum probe. Both pools stay in the 10.1 battery for that
reason.

Work-order items 1–5 complete. Next: the 10.1 lever-matrix
pre-registration, committed alone before any training wave.

## Entry 005 — 10.1 pre-registered (2026-08-22)

`results/p10/prereg_lever_matrix.md`, committed alone at `657b2d2`
before any 10.1 training run. Locked, in brief:

- **Protocol:** frozen Phase-8 organism and schedule — `--recipe mix`
  (REC .375 / U .1875 / FF .1875 / LM .25, criterion gate_k4 ∧
  gate_u_latest ∧ gate_u_retain ≥ 0.9 ×2 → +2k), then `--data par
  --par-k-hi 16` warm-resumed (criterion gate_par ≥ 0.9 ×2), 48k cap,
  single cosine, gate cadence 500. No trainer changes in-wave.
- **Cells:** A = protocol only (6 seeds); B = protocol + targeted
  distillation — byte-marginal KL to the 27B teacher on LM/REC/U-retain
  segments (teacher at ceiling there, per E1b), task loss only on
  U-latest/FF/PAR (teacher incompetent there — a wrong teacher is not
  distilled). Teacher signal precomputed offline, never in-loop.
  B carries a registered implementation pilot; pilot failure abandons B
  and 10.1 proceeds single-cell.
- **Primary endpoint:** lottery rate under a conjunction PASS —
  both criteria fired + dual-gate FC bars (rec ≥0.95, u-retain ≥0.90,
  u-latest ≥0.60, ff ≥0.60, par ≥0.90 on battery AND ≥0.90 on the E1
  pool). Bars derived from the E1b teacher profile: match the teacher
  where it is strong, beat its CI where it is weak.
- **Decision rules:** B ≥ A + 2/6 and B ≥ 3/6 → teacher signal is the
  lever; |B − A| ≤ 1/6 → direction turns to the update-rule axis (E5)
  before scale; A ≥ 4/6 → the lottery is already solved by the Phase-8
  recipe and B is moot. No post-hoc re-readings.

Next session work: cell-B pilot (precompute pipeline + implementation
check), then the 12-row wave on the fleet under `.gpu.lock`.

## Entry 006 — cell-B design locked for the pilot (2026-08-23)

Facts gathered before building (sources in-line):

- **Stream structure** (`p7/data_tasks.py::MixedStreamer`,
  `p7/data.py::Streamer`): REC/LM ride a packed (x,y,mask) window
  stream whose `batch()` interface exposes NO row provenance; U/FF
  ride episode-aligned batches — a U batch is all-U by construction,
  so U segments are identified at episode level (`probe_kind`) with
  zero stream changes.
- **LM filler is finite**: filler rows are draws from the
  `n2.data.FILLER` sentence pool (`_filler`, data_tasks.py:395). The
  prereg's "finite episode/filler stream" is literally true for
  filler; episode lanes are seeded-deterministic over the training
  horizon.
- **Frozen-mix guard:** `mix` refuses U-lane knobs — neither cell
  needs any; cell B touches only the loss, never the stream law.
- **Fleet:** `p8ops/` manifest + LPT worker discipline exists
  (fleet_ops.md): one run per pod sequential on cloud, ≤K gated
  concurrent slots locally. The wave goes through a manifest.
- **Teacher:** local snapshot
  `/data/repos/qwen38-qua-moe/models/Qwen3.8-27B` (52G, revision
  `1d4bf0f2…`, identity established in E1b); 237G RAM free for CPU
  offload; local 4090 idle.

**Signal operationalization** (prereg Amendment 1 appended with the
same text — the original's "byte-marginal KL" phrasing is refined to
match its own rationale, which cites teacher FC, a candidate-level
instrument):

| segment | signal | teacher cost |
|---|---|---|
| REC probe positions | KL over the episode's closed candidate set, T=1.0, E1b scoring mechanism | 1 batched forward / episode |
| U-retain probe positions | same | same |
| LM filler rows | KL of teacher next-byte marginal (256-way, from one forward) vs student V31 distribution marginalized to first bytes | 1 forward / scored window, subsampled at the pilot-fixed dosage |
| U-latest / FF / PAR | task CE only — teacher incompetent there (E1b) | none |

**Pilot scope:** equivalent rows from the frozen generators (same
grammar/pools the stream presents), ≥20 rows per segment type, one
seed. Stream-level target alignment (replaying the deterministic
streamer for the wave's exact horizon) is the wave-integration step
and is registered here as the next design obligation after the pilot
passes — the pilot deliberately does NOT touch `p7/`.

**Wave sizing, first estimate** (for the go/no-go before renting):
48k steps × batch 16 × 512 = 393M tokens; REC probes ≈ 0.5–1M
episodes, U episodes ≈ 144k. Teacher precompute at batched A100
forwards ≈ 25–35 GPU-h; 12 training rows ≈ 12 × 13–27 GPU-h on
4090-class. Venue decision (local fleet = free/slow, cloud ≈ $200–300
class) deferred to the pilot report.

## Entry 007 — PILOT PASS, and the dosage decision the pilot surfaced (2026-08-23)

Machinery: `p10/teacher_precompute.py` (27B at 16GiB GPU cap, rest
CPU-offloaded; E1b scorer reused verbatim for REC/U-retain; one forward
per filler boundary for the byte marginal) → `results/p10/cellb_targets.pt`
(disk-only, gitignored like all .pt; sha256 `4d0d40e7f2dc6b56…`).
`p10/distill_pilot.py` (student-side KL, task CE, KL-only backward,
mask verification). Two fixes on the way: teacher tensors load on CPU
(device move), and the byte-marginal map is per-vocab-token, not
per-position.

**Verdict: PILOT PASS** (`results/p10/cellb_pilot.json`):

| obligation | result |
|---|---|
| KL finite + nonzero per segment | rec 1.59, u_retain 0.88, filler 16.44 — all finite, nonzero |
| nonzero finite grads from KL | 5/5 parameter tensors |
| segment mask, 20 rows/type | rec 20/20, u_retain 20/20, filler 20/20, u-latest/FF/PAR negatives 20/20 each, zero teacher targets in task-only lanes |

**What the pilot surfaced — the wave needs a dosage amendment.**
Stream-aligned precompute at full probe coverage is ≈ 870k episodes per
seed (730k REC probes + 144k U) × 6 seeds ≈ 27 A100-GPU-h (~$40);
local CPU-offload is months, not hours. Filler at full position coverage
(98M positions) is infeasible anywhere — filler needs a sampling dose
regardless. Probe coverage at 100% is affordable on cloud and is where
the registered rationale lives (teacher FC at ceiling), so the
pre-wave amendment to register is: **probes 100% coverage, filler
1-in-64 boundary sampling (deterministic, position-congruent), targets
precomputed per seed on cloud A100 before the training wave.** Wave
training itself stays fleet-class (~$10–15). Total cloud ≈ $50–65 —
coordinator go/no-go recorded below when given.

## Entry 008 — provenance replay built; the cost error, corrected (2026-08-23)

Coordinator approved the full plan (go/no-go, 2026-08-23).

**Built:** `p10/prov_stream.py` — ProvMixedStreamer wraps the four
episode builders per-draw (rng consumption and rendering untouched),
carries position-level provenance on the packed buffer and row-level
provenance on the aligned lane. Guard: `p10/test_prov_stream.py` —
byte-identity vs vanilla MixedStreamer on matched seeds + consistency
of every supervised position (answer token == captured episode's
answer) + a negative control (shifted provenance must be detected).

**The census (3000 steps, seed 10001):** 36.06 draws/step — rec 40,732
/ lm 27,136 / u 20,157 / ff 20,147. Extrapolated to the 50k horizon:
≈ 679k REC + 336k U + 452k LM draws per seed.

**The error, recorded:** entry 007's "~$40 precompute at 100% probe
coverage" assumed ~17 draws/step and an optimistic A100 throughput; the
measured census makes 100% coverage ≈ 68 A100-GPU-h per seed (~$570
across six seeds). Amendment 3 supersedes Amendment 2's dosage: probes
at 1/16 draw-index-congruent sampling, filler excluded from the wave.
Revised total ≈ $50–60, inside the approved envelope. The scope clause
(a null at 1/16 dosage cannot rule out higher-dosage effects) is
registered with the amendment.

Next: byte-identity guard green → wave precompute build → train.py
distillation hook with the Amendment-2 byte-identity guard → spec +
manifest → wave.

## Entry 009 — byte-identity guard GREEN; precompute validated e2e (2026-08-23)

**Guard result (`p10/test_prov_stream.py`):** negative control detects a
shifted provenance; seed 10001 (4000 steps) and seed 20001 (12000 steps,
spanning all three REC-curriculum stages) are **byte-identical** to the
vanilla MixedStreamer on x/y/m, with every supervised position's answer
token matching its captured episode's answer — 3,096,812 + 8,433,976
positions checked. `ALL PROVENANCE TESTS PASS`.

**Wave precompute (`p10/wave_precompute.py`) validated end-to-end** on
the local 27B (20GiB cap, CPU offload): the seeded replay collects the
1/16-sampled probe episodes with draw indices (3000-step dry run: 2516
rec + 628 u-retain, ≈ rec_total/16 and u_total/2/16 as registered), and
batched teacher scoring returns well-formed targets — correct answer
ranked first with a wide margin on all six spot-checked probes
(e.g. rec ans `digi` −1.69 vs −4.70; u-retain ans `bise` −0.30 vs
−4.86). Teacher at ceiling, as E1b predicts. Local runs must use
group=1 (24GB card); the cloud A100 precompute uses group=4 with the
model fully resident (75GiB).

Next: train.py distillation hook (--distill-targets flag, Amendment-2
byte-identity guard), then spec + manifest + wave.

## Entry 010 — distillation hook built and smoked; wave plan (2026-08-23)

**Built:** `p10/distill_loss.py` (candidate-set KL gathered from the
training forward's logits — no extra model calls) + guarded
`p7/train.py` hook:
- `--distill-targets <store>` + `--distill-lambda` (default 1.0), both
  in CRITICAL_ARGS; mix-only; **every resume refused** (provenance
  state not checkpointed — Amendment 2); seed and dose (1/16) mismatches
  refused at load.
- Stream swaps to ProvMixedStreamer only with the flag; the flag-off
  path is structurally untouched (vanilla MixedStreamer, identical
  unpacking). `ALL HARNESS TESTS PASS` after the edits.
- One correction during the smoke: the first KL form dropped the
  teacher logsumexp offset and logged negative values; the gradient was
  already correct (per-target constant), fixed to the true KL ≥ 0
  (unit-checked: 1.212 ≥ 0, grads flow).

**Plumbing smoke** (synthetic targets, 300 steps, seed_data 10000,
artifacts `results/p10/p10_distill_smoke*.jsonl`): targets load (323 at
dose 1/16), distill_n ≈ 72–88 per 100-step gate interval (matches the
expected hit rate), distill_kl finite and ≥ 0, run completes to cap.

**Wave plan (next):** one cloud A100 pod per seed, chained on-pod:
(B pods) wave_precompute for seed_data 20000–20005 → stage-1 mix with
--distill-targets → stage-2 par warm-resume; (A pods, seed_data
10000–10005) stage-1 mix → stage-2 par. No cross-pod file movement.
Revised cost measurement from the smoke rate: stage ≈ 1.5–2 GPU-h each
on A100 → 12 rows ≈ 36 GPU-h ≈ $50 training + ~27 GPU-h ≈ $38
precompute ≈ **$85–95 total** — above the $50–60 envelope approved at
the go/no-go (the earlier estimate undercounted per-step wall time).
Coordinator re-confirmation recorded with the next entry.

## Entry 011 — wave launched (2026-08-23)

Coordinator approved the full 6+6 wave at the revised ~$85–95 (and then
explicitly re-approved the rental transaction, YOLO mode).

**Stage-2 checkpoint semantics, corrected at launch** (reads of
`save`/`save_full` in train.py): `full_<tag>.pt` is the ROLLING
checkpoint (written every ckpt_every=1000 steps, first write at step 0),
so at run end it can lag the final state by up to 999 steps. The FINAL
weights are `ckpt_<tag>.pt` (written by the terminal `save(it)`). Stage 2
therefore warm-resumes from `ckpt_<stage1>.pt` — resuming from
`full_<stage1>.pt` would silently train par on stale weights. (The local
2-stage plumbing test had unknowingly resumed from a step-0 `full`
checkpoint; it validated the mechanism, not weight transfer. The wave
script uses the correct file.)

**Wave registry** (RunPod A100-80GB PCIe, $1.39/h, image
runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404, 120GB disk):

| seed | cell | pod id | status at launch |
|---|---|---|---|
| 20000 | B | ibgy1phuadkqfj | pipeline running (teacher sha 77042094076611b6… verified, precompute replaying) |
| 20001–20005 | B | 4yagqbrz2kmb3n, hzvoa9pl6qy8o6, gobtethhwefa6o, kngbk55osd7yfs, zmfo20kbw5o036 | created, staging |
| 10000–10003 | A | tuhrntzjuvmp4u, n0a4mt9540tvi3, 9glkgx17o5ksh2, mx0261scj4eg1z | created, staging |
| 10004, 10005 | A | — | secure-cloud capacity exhausted at creation; retry loop active (10-min cadence) |

Per-pod chain (cell B): teacher download + sha gate → wave_precompute
(horizon 50k, dose 1/16) → stage-1 mix with --distill-targets (cap 48k)
→ stage-2 par --resume-warm from stage-1 ckpt (seed_data + 50 000, cap
48k). Cell A: same without the first two stages. Each pod drains
locally and is destroyed after; scoring + decision rule after all 12
land.

## Entry 012 — staging bugs found and fixed; wave running (2026-08-23)

Two automation bugs caught in the launch, both fixed and all 12 seeds
confirmed running:

1. **Script path:** the bulk stager scp'd `run_wave_seed.sh` to
   `/workspace/` but `bootstrap_pod.sh` invokes it at
   `/workspace/p10/` → exit 127 on all 11 auto-staged pods. Fixed by
   relocating the script and relaunching. (The pilot was staged at the
   correct path manually.)
2. **Missing `review/`:** the code tarball shipped only `p7 p9 p10 n2`,
   but `p7/train.py` imports `review/gpt_rope.py` (RoPEGPT) at module
   level → every stage-1 `ModuleNotFoundError: No module named
   'gpt_rope'`. Fixed by rebuilding the tarball to include `review/`
   and redeploying to all 11; relaunched the 6 A-pods (B-pods kept
   their live precompute, which does not import train.py).

Also: seeds 10004/10005 initially hit "no instances available"
(secure-cloud capacity); a retry loop created both ~10 min later.

**Running state (all 12):** A-pods 10000–10005 in stage-1 training
(e.g. 10000 at it=1000, loss 0.40); B-pods 20000–20005 in teacher
precompute (e.g. pilot 20000 scoring 3604/41832 at ~63 GB GPU, teacher
resident + sha-verified; target count 41 832 < the ~52k early-rate
estimate because the gap_hi/long-tail curriculum lengthens episodes over
the horizon). Precompute ≈ 5 h, then stage-1 + stage-2 ≈ 3.5 h → B-pods
land ~9 h after launch, A-pods ~4 h. Destroy each pod on drain.

## Entry 013 — cell-A results + a design caveat surfaced (2026-08-23)

All 6 A-pods landed (stage-1 mix + stage-2 par). RunPod restarted pods
10001–10004 mid-flight (new SSH ports); on-disk results survived, scoring
was relaunched.

**Cell-A stage-1 generation gates at the 48k cap (all censored, criterion
never fired):** k4 = 0.172–0.211, u_latest = 0.240–0.364, u_retain =
0.165–0.260 — a narrow band, no seed-to-seed spread. Matches the Phase-8
`u_diag_mix` precedent (u_latest 0.403 / u_retain 0.307, also censored at
48k).

**Seed 10000, production-controlled FC:** stage-1 rec 0.212 / u_retain
0.198 / u_latest 0.301 / ff 0.136 (≈ at-or-below chance) → binding is not
acquired under the mix stream within 48k, and it is NOT a production
artifact. Stage-2 then learns parity (FC 0.966) but catastrophically
forgets the binding (rec → 0.002).

**Caveat put to the coordinator:** the pre-registered PASS criterion
(generation gate ≥ 0.9 twice) appears cap-bound — both cells may score
lottery 0/6 by construction, so the discriminative read becomes cell-B vs
cell-A stage-1 binding FC. Coordinator approved proceeding with that read
as primary, criterion-based verdict as secondary (logged deviation).

## Entry 014 — BDH learns by late, sudden grokking (2026-08-23)

Pulled from the Phase-9 PAR-basin trajectories (coordinator's pointer) +
the P10 wave itself. This reframes entry 013's "cap too short":

- `par_basin_bdh16_s4`: gate_par flat 0.000 from it 0→32 000, then a sharp
  phase transition 0.078 → 0.582 (Δ+0.504) → 0.969 (Δ+0.387) by it 35 000.
- P10 seed 10000 stage-2 parity: flat 0→24 000, flickers at 27 000 (0.188)
  and 36 000 (0.047), then grok 0.008 → 0.965 (Δ+0.957) at it 45 000.

BDH does not climb gradually — it plateaus, flickers, then clicks abruptly
(grokking). Two consequences for the wave verdict:

1. The cell-A binding gates (k4 ≈ 0.2 at 48k, with the same flicker
   pattern) are a PRE-grokking plateau, not evidence binding is
   unlearnable. Parity groks at ~45k on a PURE stream — right at the 48k
   cap. Binding under the DILUTED mix stream (rec 37.5% + u 37.5% of
   draws, vs 100% parity) should grok later than 48k.
2. The lever question sharpens to: **does distillation advance the binding
   grokking transition into the 48k window?** A B-seed that jumps k4 to
   ~0.9 within 48k while A-seeds plateau is the clean lever signal.

Follow-up if neither cell groks binding by 48k: extend the horizon
(72–100k) and/or raise the rec/u stream fraction; the flickers suggest
cell-A seeds may be near the transition.

## Entry 015 — INCIDENT: all 12 wave pods lost (2026-08-23)

~05:05 UTC: `runpodctl pod list` returned **0 pods** (raw `[]`, exit 0),
confirmed on retry. All 12 pods (6 A + 6 B) are gone from the account. I
did not destroy them. No delete was ever issued this session.

**Most likely cause:** account credit/balance exhaustion → RunPod
auto-terminated the fleet (the secure-cloud side had already shown "no
instances available" pressure). Coordinator should check the RunPod
billing/credit dashboard to confirm.

**Survived (committed `1ecd279`):** seed 10000's three FC artifacts
(fc_e1, fc_battery, fc_e1_STAGE1) — drained before the loss — and the
local PAR-basin jsonls that ground entry 014.

**Lost:** all 24 checkpoints, all 12 training jsonls (gate
trajectories), FC scoring for A-seeds 10001–10005, and all B-seed
precompute targets + training. The wave must be re-run.

**Scientific record preserved:** the cell-A gate numbers, seed-10000 FC,
and the grokking finding all live in entries 013–014 above, so the
interpretive gains are not lost — only the raw wave artifacts.

**Process lesson (must fix before re-run):** artifacts were left on the
pods until the end and only FC JSONs were drained incrementally. A
pod-death (billing, preemption, host failure) is a real failure mode.
Re-run must drain stage-1/stage-2 checkpoints + jsonls to local/network
storage AS EACH STAGE COMPLETES, not at the end, and keep the verdict
computable from locally-drained files alone.

## Entry 016 — grokking probe: pure-REC extended run (2026-08-23)

Coordinator topped up RunPod ($50) + vast.ai ($70 available), but for a
single small run the local 4090 is fastest end-to-end (no provisioning /
restart risk) and preserves cloud credits for the eventual full wave.

**Arm chosen — the most promising for observing a binding grok:**
`--data episodes --recipe f3` (PURE REC curriculum, criterion gate_k4),
seed_data 10000, cap 100000, gate_every 500, organism = the default
6.6M-param BDH (6 layers, n_embd 256, mult 32). Rationale: parity
grokked at ~45k on a PURE stream (entry 014); the wave's binding
plateaued at 48k only under the DILUTED mix (rec 37.5% of draws). A
pure-binding stream is the highest-probability place to catch a binding
grokking transition, and directly answers "does binding grok, and when?"
— the question left open by entries 013–014.

**Stop rule:** the pre-registered criterion (gate_k4 ≥ 0.9 twice → +2k
consolidation → stop) fires on a grok; otherwise the run goes to the 100k
cap. A watcher reports gate_k4 milestones, any jump ≥ 0.3, and flags a
plateau (gate_k4 < 0.05 for 10k consecutive steps).

**Pre-result expectation (recorded before reading):** if binding groks
like parity, expect a flat plateau (gate_k4 ≈ 0) for tens of thousands of
steps, possible flickers, then an abrupt jump to ≥ 0.9 — most likely
somewhere in the 30k–80k range. If gate_k4 stays < 0.05 to the 100k cap,
the verdict is "binding does not grok on pure REC within 100k" and the
follow-up is to ask whether the f3 curriculum/gap structure is the
bottleneck. Run artifacts: results/p10/grok/gbf3_s10000.*.jsonl +
stage_f3_10000.log.

## Entry 017 — RESULT: binding GROKS on pure REC at ~34–42k (2026-08-23)

The run hit the pre-registered criterion and stopped early
(`censored=False`, it=66 500; criterion fired once at ~64 500, +2k
consolidation). Pre-result expectation (entry 016) is confirmed: binding
does NOT plateau — it undergoes a late phase transition on the pure
stream, on the same timescale as parity (~45k).

**Trajectory (gate_k4, seed 10000, f3 pure REC):**
- it 5k–25k: partial ramp to 0.11–0.16 (weak early learning, NOT zero).
- it 30k: dip to 0.000.
- it 34.5k–40k: transition onset — flicker cluster 0.31–0.54.
- it 42k: **main jump to 0.855**.
- it 42k–64k: noisy consolidation, oscillating 0.6–0.96.
- it ~64.5k: gate_k4 ≥0.9 twice consecutively → criterion fires → stop
  at 66.5k.

**Production-controlled confirmation (final ckpt, n=256):** rec FC =
0.8945 [0.851, 0.926], chance 0.25, margin 7.97, ties 0. The binding
memory is real, not a production artifact. Artifacts
results/p10/grok/{gbf3_s10000.*.jsonl, ckpt/full_gbf3_s10000.pt,
fc_final_gbf3.json}.

**Reading:**
1. Binding groks at ~34–42k on a PURE REC stream. The wave's mix-recipe
   binding plateau (k4 ≈ 0.2 at 48k) was therefore PRE-grokking, not
   unlearnable — the 37.5% dilution pushed the transition past the 48k
   cap. This vindicates the entry-014 reframing with a concrete
   transition time for binding.
2. Binding grokking is NOISIER than parity: parity jumped cleanly to 0.96
   in one gate interval; binding oscillates in 0.6–0.96 for ~20k steps
   before stabilizing. Binding is a harder/more distributed task.
3. The early partial ramp (0.1–0.16) then dip-to-zero then grok is a
   "weak solution → reset → real solution" pattern worth noting for the
   mechanism story.

**Follow-ups this unlocks:** (a) on the mix recipe, predict binding
grokking only well past 48k (dilution ≈ 2.7×, so ~90–120k) — testable;
(b) does teacher distillation (cell B) advance the 34–42k transition
earlier — the original lever question, now with a concrete transition
window to beat; (c) FC-snapshot the transition to watch memory form
during the 34–42k window.

## Entry 018 — PRE-REG: grokking-mechanism wave (train-vs-heldout + state) (2026-08-23)

Adopted from coordinator analysis of entry 017. Two hypotheses to
discriminate:
- **H_grok (classical grokking):** train-pairing competence hits ceiling
  EARLY, held-out pairing catches up LATE.
- **H_late (late-acquisition transition):** train and held-out pairing
  jump TOGETHER (the memory machinery itself snaps into place).

**Reframe under test:** the earlier "lottery" may really be a *censored
phase-transition time* — if seed-to-seed transition time varies ±10–20k,
a fixed 48k cap makes one seed "competent" and another "dead" though both
head to the same attractor.

**Corrections folded in:** (1) F3 is 75% REC / 25% LM (recall_frac=0.75),
not pure REC; mix dilution is ~2×, not 2.67×, so the naive transition
scaling is ~68–84k, not 90–120k. (2) Entry-017's "pure REC" wording
overstated; corrected here.

**Design:**
- Arms: 5 BDH seeds (seed_data 10000–10004) + 2 RoPEGPT controls
  (seed_data 10000–10001), all `--recipe f3 --data episodes`, cap 100000,
  gate_every 500. RoPEGPT is the campaign's width-matched transformer
  control (9.76M params vs BDH 6.58M — noted; if BDH groks and the LARGER
  RoPEGPT does not, that strengthens the BDH-specific reading).
- Dense checkpoints `--dense-ckpt 10000 55000 2000` (23 snapshots/seed,
  model-only) to catch the transition and its pre-phase.
- Per checkpoint: **train-pairing FC** (pool='train', seed 100781) AND
  **held-out-pairing FC** (pool='heldout', seed 781 = gate_k4's grid),
  n=256, K=4 closed candidate set. Held-out FC is comparable to gate_k4.
- Primary T_bind measure: gate_k4 trajectory (every 500 steps, drained in
  the gate jsonl). FC train-vs-heldout is the grok-vs-late discriminator.
- Venue: RunPod (fresh credits), one A100 pod per seed, run to completion
  then score-on-pod then drain small results then destroy (aggressive
  drain; no idle pods).
- Tooling: `--dense-ckpt` flag (train.py, harness-green) +
  `p10/grok_score.py` (committed 3d185ae).

**Decision rule (pre-registered):** for each BDH seed define T_train =
first step train-FC ≥ 0.8 (sustained), T_held = first step heldout-FC ≥
0.8 (sustained). If median(T_held − T_train) ≥ 10k across seeds →
H_grok. If |T_held − T_train| < 5k and both jump within one dense
interval → H_late. Otherwise report the gap distribution and the
transition-time spread (the censored-lottery evidence). RoPEGPT is read
as the architecture control (does a transformer show the same transition
at all?).

**Stretch (if core lands):** BDH state instrumentation through the
transition — same-key vs different-key fact→probe address similarity,
effective rank/participation ratio of the write-address space, retrieval
margin of the stored direction, state/denominator norms, address-code
sparsity, layerwise localization. Hypothesis: the transition is when the
address geometry becomes organized enough for the recurrent memory
operator to work (cf. Phase-9: learned key geometry causal for retention
in 43/48 Qwen GDN layers). Deferred until the core train-vs-heldout
result is in.

## Entry 019 — GPU A/B benchmark for the grok-wave workload (2026-08-23)

Coordinator flagged that A100s ($1.40/h) showed low VRAM utilization.
Measured on-pod: A100 at **94% compute util but only 7.2% VRAM** (5.9 GB
of 80 GB) — the workload trains tiny organisms (BDH 6.6M / RoPEGPT 9.8M),
so the A100's VRAM is ~93% wasted. Ran a standardized benchmark (BDH 6.6M,
f3, batch 16, block 512, 6000 steps, gate_every 1000 — matches the wave
workload) across GPUs:

| GPU | steps/min | $/h | steps/min/$ | note |
|---|---|---|---|---|
| **local 4090** | 1253 | 0.00 (free) | ∞ | entry-017 run, 66.5k steps |
| **cloud A100** | 1358 | 1.39 | 977 | wave pod 10000, 57k steps, incl dense-ckpt |
| **cloud 4090** | 974 | 0.74 | 1316 | fresh 6k-step bench (short-run caveat) |
| cloud 5090 | pending | 0.99 | — | no secure capacity; retry loop active |

**Findings:**
1. **A100 is wasteful for this workload.** It is only ~8% faster than a
   4090 and costs ~88% more. Per dollar, a cloud 4090 delivers ~35% more
   throughput (1316 vs 977 steps/min/$).
2. **The run is NOT GPU-FLOPS-bound.** A100 (312 TFLOPS BF16) barely beats
   a 4090 (165 TFLOPS) — for a 6.6M-param model the bottleneck is
   per-step overhead + CPU-side episode generation, not raw tensor
   throughput. Buying more GPU FLOPS or VRAM does not help.
3. **Cloud 4090 measured slower than the local 4090** (974 vs 1253). Likely
   a slower pod CPU (episode generation is CPU-side) and/or short-run
   warm-up; flagged for re-measurement if 4090s are used at scale.

**Recommendation (for future waves):** use **RTX 4090-class** GPUs when
parallelism is needed (best steps/min/$), and the **free local 4090** for
serial work. Reserve A100/80GB-class cards only for the 27B-teacher
precompute/distillation step that genuinely needs 80 GB. The current grok
wave finishes on its existing A100 pods (don't waste sunk progress); the
switch applies to the next wave. 5090 data point pending capacity.

(Bench artifacts: bench-4090 pod z6e7djad6y33fd destroyed after the run;
local steps/min from results/p10/grok/gbf3_s10000.*.jsonl; A100 steps/min
from wave pod 10000 train log.)

**Addendum (coordinator decision, 2026-08-23):** the 5090 retry was DROPPED
— secure-cloud 5090 never showed capacity, and the finding is already
decisive: the workload is not GPU-FLOPS-bound, so a faster/more-expensive
card buys little. Final guidance stands: local 4090 for serial work, RTX
4090-class for parallel waves, 80GB cards reserved for the 27B-teacher
precompute/distillation step. The 5090 row above is closed as
"not pursued (capacity + no expected gain)".

## Entry 020 — VERDICT: grok-wave complete — late-acquisition, not classical grokking (2026-08-23)

All 7 pods drained and destroyed (manager exited cleanly, no idle billing).
Drained to results/p10/grok_wave/: 5 BDH seeds × 46 FC + gate trajectory,
2 RoPEGPT controls.

**Per-seed results (A100 / torch 2.8, f3, cap 100k):**

| seed | final gate_k4 | status | train-FC vs held-FC (10k–54k window) |
|---|---|---|---|
| 10004 | **0.902 @ it 76.5k** | **criterion fired, stopped early** | mean gap −0.004, max +0.043 |
| 10001 | 0.766 | cap (censored) | mean gap +0.009, max +0.066 |
| 10000 | 0.711 | cap (censored) | mean gap +0.000, max +0.035 |
| 10002 | 0.262 | cap (censored) | mean gap +0.026, max +0.086 |
| 10003 | 0.262 | cap (censored) | mean gap +0.011, max +0.062 |

Seed 10004's gate trajectory is a textbook delayed transition: plateau at
~0.15–0.25 for ~60k steps, then transition 61k→76k climbing to 0.9+
(noisy: 0.598→0.371→0.613→0.723→0.789→0.836→0.926). RoPEGPT controls
reach gate_k4 0.9 by 11.5k/18k, smooth and monotonic.

**VERDICT — three findings:**

1. **No classical-grokking signature.** Classical grokking needs a long
   phase where TRAIN competence is high while HELD stays low, then held
   catches up. Across ALL 5 seeds and ALL measured checkpoints the
   train-FC − held-FC gap is tiny (mean +0.000…+0.026, max ≤ +0.086);
   train-FC never separates from held-FC and never reaches a high
   memorization level. Even seed 10004 (the one that fully grokked) had
   train-FC ≈ held-FC throughout its 60k plateau. → **Not memorize-then-
   generalize.**

2. **H_late (late acquisition) is supported.** The binding machinery is
   weak/non-functional during the plateau (train AND held both low), then
   snaps into a functional organization and serves train and held pairings
   together. This matches the coordinator's "memory machinery self-
   organizes" hypothesis, not classical grokking.

3. **The "censored phase-transition time" reframe is supported.** Large
   seed-to-seed spread in transition timing: 10004 grokked at 76.5k;
   10000/10001 were still rising at the 100k cap (0.71/0.77); 10002/10003
   lagged (0.26). A fixed cap manufactures an apparent "lottery" (10004
   passes, 10002/10003 fail) even though they may share the same
   attractor at different speeds.

**Controls:** RoPEGPT (transformer) learns the same task fast and smoothly
(no delay) → the delayed transition is BDH-specific, not a property of the
task.

**Caveats (honest):** (a) dense checkpoints span 10k–54k, so the train-vs-
held behavior DURING the late transition (54k–100k) is not directly
observed; the anti-grokking conclusion rests on the absence of a high-
train phase during the plateau. A denser-checkpoint run through the
transition would fully close this. (b) A100/torch-2.8 trajectories are
slower/more gradual than the local 4090/torch-2.13 entry-017 run (same
seed 10000 grokked 34–42k locally) — transition timing is hardware/
software-numerics-sensitive. (c) FC absolute values are moderate
(0.18–0.53), tracking gate_k4 at the same step (FC ≥ gate_k4, consistent
with the E1b production-bottleneck direction).

## Entry 021 — state-instrumentation built + validated; preliminary post-transition read (2026-08-23)

Built `p10/grok_state_instr.py` (hooking BDH._level to capture per-level
keys QR + accumulated state S + denominator z). Metrics per level:
state-retrieval margin (read post-fact S with each fact's own key, cosine
to the stored value minus best-other; value reference = captured level-L
x_seq at the value position, NOT model.embed), address participation ratio,
address-code sparsity, state/denominator norms.

**Preliminary read on the entry-017 POST-transition (grokked) ckpt**
(4 held-out episodes, CPU): retrieval margin slightly NEGATIVE at every
level (−0.03…−0.007), participation ratio ~120–215 of N=1024, sparsity
~0.52–0.73, |S| ~46k–91k. The negative per-level retrieval margin means a
single level's state read with the fact key does not by itself separate
the correct value — the competent output likely relies on multi-level /
residual accumulation, so retrieval margin is a secondary signal; PR /
sparsity / norms are the primary address-geometry candidates to track
across the transition. Flagged for refinement (candidate: max-over-heads
or residual-cumulative read).

**Re-run status:** seed 10000 re-run on local 4090 with dense ckpts
(dense-ckpt 20k–50k every 1k) is climbing (gate_k4 0.406 @ 13k) — earlier
than entry-017's 34–42k jump, i.e. transition timing varies run-to-run.
Next: run instrumentation across the dense ckpts to locate the transition
discontinuity in PR/sparsity/norms (and refined retrieval).

## Entry 022 — state-instrumentation verdict across the 20k–50k dense sweep (2026-08-24)

Re-ran seed 10000 (f3, cap 50k, dense ckpts every 1k from 20k) and swept
`p10/grok_state_sweep.py` over all 30 dense checkpoints (16 held-out
episodes each, GPU). Results in results/p10/grok_state/sweep_s10000.json.

**Finding A — run-to-run variance is large.** This re-run of seed 10000
does NOT reproduce entry-017's clean 34–42k grok. gate_k4 here oscillates
0.18–0.48 and never reaches 0.9 within 50k (done censored=True @ 50k).
Same seed, same hardware/software, qualitatively different trajectory.
Grokking is highly run-dependent, not merely seed-dependent. (Config
differences from entry-017 are only cap and the inert dense-ckpt/crit-arm
flags; lr-horizon matched at 100k, so the divergence is run
non-determinism, not a schedule change.)

**Finding B — address geometry tracks binding competence.** Pearson corr
of each state metric with gate_k4 across the 30 ckpts (mean across levels):
participation_ratio **+0.496**, addr_sparsity **−0.479**, retrieval_margin
+0.279, state_norm −0.109, z_norm −0.139. Strongest in middle levels
(L4 PR +0.543 / sparsity −0.590; L3 PR +0.492 / sparsity −0.521; L2
retrieval_margin +0.425). Interpretation: when the model is competent the
write-address code is DISTRIBUTED (high participation, low sparsity); when
incompetent it COLLAPSES onto few addresses.

**Caveat (drift confound):** gate_k4 itself trends with step (+0.582 over
20k–50k), and PR/sparsity also trend with step (+0.442/−0.452), so part of
the metric↔gate_k4 correlation is shared step drift. Partial correlation
controlling for step: participation_ratio **+0.33**, addr_sparsity **−0.30**
— the association survives, moderate. retrieval_margin drops to ~+0.1 partial
(weaker signal, consistent with entry 021).

**Verdict on the transition question:** within this oscillating
partial-competence regime, the write-address participation ratio and
sparsity are the state-geometry quantities that co-vary with binding
competence (independent of step at r≈±0.3). However, because THIS run never
reaches full competence (0.9), this does NOT yet capture a clean
pre→post transition. To answer "what reorganizes AT the transition" we need
a run that actually groks to ≥0.9 and dense ckpts bracketing its jump.

**Next step:** run a seed (or a few) to a higher cap (≥100k) or scan a few
seeds at 50k to find one that groks, then sweep dense ckpts bracketing its
transition to see whether participation ratio / sparsity discontinuously
reorganize at the jump.

---

## Entry 023 — MUON ADOPTED: optimizer is a lever on acquisition reliability (2026-08-28)

Entry 022's "next step" asked for a run that actually groks to ≥0.9.
The optimizer detour (sibling repo `/data/alchemical-rabbit/
bdh-optimizers`, opened 2026-08-26 off this branch's trainer, frozen
at `868b3af`) produced four of them per seed battery — by changing
NOTHING but the update rule.

**Detour result (its NOTEBOOK entry 008, pre-registered battery,
12 runs, vast.ai 4090s, $10.44):** f3 binding, cap 100k, seeds
30000–30003, criterion gate_k4 ≥ 0.9 ×2 + 2k consolidation —
- Muon @ 1e-2 (vendor Emerging-Optimizers @ `83537ba`, per-head
  Newton–Schulz on the 3D encoders + decoder, AdamW sidecar on
  embed/lm_head): **4/4 PASS** (fires at 33k, 60.5k, 66k, 66k; all
  end stable at gate 0.92–0.94);
- AdamW @ 2e-3 (this program's historical recipe): 1/4 PASS (81.5k),
  with two post-transition COLLAPSES (0.94→0.69; 0.70→0.016) —
  acquisition under AdamW is not only unreliable but metastable;
- SOAP @ 4e-3: 0/4, no transition signature (max gate 0.41);
  SGD-momentum: killed in the detour's pilot (diverges / never
  initiates REC).
The sealed reliability-lever rule was satisfied by Muon. One
infra-loss re-run is registered there (entry 007); recipe confounds
(matrix wd, sidecar schedule) are recorded and commissioned for
control in the detour's mechanistic battery (its entry 009).

**Interpretation adopted (coordinator):** BDH's training problem was
basin ACCESS and RETENTION, not capacity or speed — the competence
surface existed; AdamW was an unreliable vehicle. This vindicates the
Phase-8 premise review's suspicion ("SGD finds its basins unreliably
and slowly") with causal evidence.

**What changed in this repo (this entry's commit):**
- `vendor/Emerging-Optimizers/` — the detour's pinned vendor tree,
  copied byte-identical (Apache-2.0; `vendor/PROVENANCE.md`; consumed
  via sys.path, nothing pip-installed beyond the already-recorded
  `absl-py`).
- `p7/optim_heads.py` — the detour's arm constructors (MuonBdh,
  SOAPHeads, CompositeOptimizer, `build_optimizers`), bit-exact
  equivalence obligations against the vendor passed there.
- `p7/train.py` — guarded `--optimizer {adamw,sgdm,muon,soap}`
  (default `adamw` = byte-identical historical behavior); joined to
  CRITICAL_ARGS and POST_HOC_CRITICAL under the existing refusal
  pattern (a checkpoint's optimizer can never change on resume; every
  pre-adoption checkpoint refuses non-adamw resumes); run headers now
  stamp `"optimizer"`. Parse-only contracts verified identical across
  arms; harness gate recorded below.

**Standing recipe for new waves (coordinator-approved):** muon @
1e-2 with the AdamW sidecar (`--optimizer muon --lr 1e-2`), all else
as pre-registered for the wave in question. The 10.1 competence-
recipe wave re-run launches under it at coordinator timing; the
detour's mechanistic battery (recipe-confound controls + survival
tails + geometry logging) runs in parallel in the sibling repo.

**Harness gate:** `p7/test_harness.py` re-run from this branch with
the adoption deltas in place (bdh-poc venv, under `.gpu.lock`,
2026-08-28): **ALL HARNESS TESTS PASS**, exit 0. The default
(`--optimizer adamw`) construction is byte-identical to the line it
replaced (detour equivalence obligations, same vendored pin).
