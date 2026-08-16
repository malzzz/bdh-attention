# Pre-registration: 8Z arm configs, trainer wiring, and pilot protocol

**Scope**: the wiring half of Track 8Z (P8_DESIGN §3), complementing
`results/p8/prereg/bytes_corpus.md` (corpus/loader/ICL-bins half, frozen
there). Committed before any 8Z run launches. Code: `p7/train.py`
(`--data bytes`), specs `p8ops/specs/8z_pilot.json` +
`p8ops/specs/8d1_grid.json`, validation `p7/test_train_bytes.py`.

## 1. Trainer wiring (`--data bytes`), frozen

- `--data {episodes,bytes}`, default `episodes` = byte-identical P7
  behavior (harness-verified). `bytes`: `ByteStreamer(seed_data + 1,
  data_dir=--bytes-dir)` — the `+1` mirrors the episodes Streamer's seed
  convention; vocab 256 for both models; `--block >= 512` enforced (ICL
  bins).
- **Gates**: `gate_k1/gate_k4` and the criterion/consolidation rule are
  skipped entirely — bytes runs train to `--cap`, no early stop (§3:
  fixed-budget calibration; time-to-criterion has no defined criterion on
  natural text). No GateRunner is constructed.
- **Periodic eval** (every `--gate-every` steps, plus the final step):
  under `no_grad` on the same (compiled) forward the trainer uses, over
  the **first `--val-windows` = 1024 sequential val windows** (the prefix
  of the bytes_corpus.md §3 sweep; 1024 = 32 val batches of 32; 524,288
  target bytes at T=512 → bpb SE ≲ 0.003 bits): logs
  `{"it", "loss", "val_bpb", "icl", "lr", "dt"}` — `val_bpb` per §3
  (bits/byte), `icl` per §4 (nats, bins 40–103 / 448–511). Forward is
  bf16-autocast on cuda (matching the training numerics and the
  gate_dtype.md phase policy), CE accumulated fp32 on device, one host
  sync per eval.
- **Final full sweep**: after the last step, the **full** val sweep
  (bytes_corpus.md §3, every val byte scored once — the C-i measurement
  form) is logged as `{"final_val": 1, "step", "val_bpb", "icl",
  "n_win", "dt"}`. It deliberately carries **no `"it"` key**: the last
  periodic record has the same it, and `merge_jsonl.py` dedups on
  (instance, it); final_val rows ride the header path instead.
- **Full resume**: the O8 checkpoint's `stream` entry stores the
  ByteStreamer NumPy PCG64 state (`rng.bit_generator.state`); restore is
  exact (test: resumed run bit-identical to uninterrupted). `"data"`
  joins `CRITICAL_ARGS`, so cross-mode resume is refused;
  `--bytes-dir` is deliberately NOT critical (the path legitimately
  differs across hosts — corpus identity is enforced by the meta.json
  size asserts and recorded sha256, not the path).
- Curriculum flags (`--recipe`, `--k-hi`, `--trunc`, `--gate-n`) are
  inert in bytes mode (`set_stage` is a loader no-op; no gates).

## 2. Arm configs (~30M non-embedding, matched)

**byte-BDH** (B0 form: mult 32, raw norm, RoPE on). BDH is weight-shared
across levels, so params are independent of `n_layer` (6, as P7):
non-emb = encoder + encoder_v + decoder = 3·mult·D² (each nh·D·N with
N = mult·D/nh). Target ≈30M ⇒ D² ≈ 312,500 ⇒ **D = 560** (nh = 8,
N = 2240):

| D | non-emb = 96·D² |
|---|---|
| 544 | 28,409,856 |
| 552 | 29,251,584 |
| **560** | **30,105,600** |
| 568 | 30,971,904 |

**byte-gptrope** (SDPA control, review/gpt_rope.py): non-emb =
n_layer·(12D² + 9D) + 2D (qkv+proj 4D², MLP 8D²+5D, LNs 4D, final LN
2D). Candidates within the 5% matching band (all D divisible by 16 so
hs = D/8 is even for RoPE):

| n_layer | D | non-emb | vs BDH |
|---|---|---|---|
| 12 | 448 | 28,950,656 | −3.84% |
| 12 | 464 | 31,053,664 | +3.15% |
| 10 | 496 | 29,567,552 | −1.79% |
| **8** | **560** | **30,147,040** | **+0.14%** |

**Chosen: n_layer 8, D 560, nh 8 (hs 70)** — the tightest match, at the
same width as the BDH arm. Embedding/unembedding params are *identical*
across arms (untied embed + lm_head, 2·256·560 = 286,720 each side), so
total params also match to +0.14%: **BDH 30,392,320 / gptrope
30,433,760** (counts verified by instantiation; the trainer stamps
`params` in every jsonl header).

Frozen invocations (the specs quote exactly these):

```
--model bdh     --data bytes --mult 32 --norm raw --nh 8 --n-embd 560
--model gptrope --data bytes --n-layer-gpt 8 --n-embd 560
```

remaining flags at trainer defaults (lr 2e-3 cosine, warmup 200,
AdamW(0.9, 0.95, wd 0.1), clip 1.0, bf16 autocast, batch 16, block 512).

## 3. Geometry: B/T default and the pilot freeze (perf_review flag 8)

Default geometry **B = 16, T = 512** (tokens/step 8,192; the
bytes_corpus.md §5 table row). The pilot additionally times the six
geometries **B ∈ {16, 24, 32} × T ∈ {512, 1024}** (short timing runs,
~200 steps each, both arms, one process at a time). Decision rule,
pre-registered: freeze the (B, T) that maximizes measured training
bytes/s **for the slower arm**, subject to fitting one-run-per-pod on
24 GB with ≥4 GB headroom; ties break toward T = 512 (cheaper eval
sweep, same ICL bins either way). One (B, T) for ALL 8Z arms, both
models, frozen before the 6-run fleet; the timing table is committed
with the freeze decision as an append-only amendment here.

## 4. Pilot pair (p8ops/specs/8z_pilot.json)

1 seed (seed 0 = init and data), both arms, default geometry, **cap
48,000** (single cosine, §2.3-consistent; 393.2M train bytes = 0.179
epochs — sub-epoch per bytes_corpus.md §5), `--gate-every 500` default
(97 periodic evals) + final full sweep. The pilot pins: wall-clock/cap
for the fleet (P8_DESIGN §9's "pinned by a 1-seed pilot"), the B/T
freeze (§3 above), the C-i matched-tokens comparison points (bits/byte
at the pilot cap's token count), and lr sanity (2e-3 stands unless the
pilot diverges; any change = append-only amendment before the fleet).
The fleet (3 seeds × 2 arms, the §3 endpoints) launches only after this
document's §3 amendment lands.

## 5. 8D.1 lottery grid (p8ops/specs/8d1_grid.json)

Episodes mode, unchanged P7 semantics (P8_DESIGN §6 8D.1/M17): 3×3
{seed-init 0..2}×{seed-data 0..2} on B0 mult-32 **raw** F3 REC + the
same 3×3 on **denom**, 18 runs, 24k cap, criterion stop as usual,
`--gate-n 256` default. est 40 min, vram_mb 7000, lane sm_89 per row
(§A1 one-run-per-pod; LPT-verified via `manifest_gen.py --simulate`).

## 6. Smoke record (300 steps/arm, local 4090, GPU-locked, 2026-08-16)

Full jsonl records reproduced below (measurement of record for the
throughput/VRAM constants; raw logs in the session scratchpad only —
smoke runs are not results). Both arms: loss falls from ~ln 256 = 5.55
nats, no NaN, val_bpb + icl logging live, full final sweep runs.

byte-BDH (`smoke8z_bdh`, cap 300, `--gate-every 100`, peak nvidia-smi
17,184 MB):

```
{"it": 0,   "loss": 5.7056, "val_bpb": 7.58901, "icl": -0.05520, "dt": 23.9}
{"it": 100, "loss": 1.8253, "val_bpb": 2.58370, "icl": +0.04752, "dt": 40.4}
{"it": 200, "loss": 1.0622, "val_bpb": 1.62334, "icl": -0.00145, "dt": 56.6}
{"it": 299, "loss": 0.9069, "val_bpb": 1.33129, "icl": -0.01323, "dt": 72.6}
{"final_val": 1, "step": 300, "val_bpb": 1.33767, "icl": 0.00265, "n_win": 43302, "dt": 204.8}
```

byte-gptrope (`smoke8z_gpt`, same protocol, peak 2,404 MB):

```
{"it": 0,   "loss": 5.6464, "val_bpb": 7.92689, "icl": +0.00222, "dt": 17.2}
{"it": 100, "loss": 1.5953, "val_bpb": 2.24219, "icl": -0.02644, "dt": 20.0}
{"it": 200, "loss": 1.2014, "val_bpb": 1.80545, "icl": -0.01865, "dt": 22.6}
{"it": 299, "loss": 1.0042, "val_bpb": 1.48788, "icl": -0.03091, "dt": 25.1}
{"final_val": 1, "step": 300, "val_bpb": 1.49304, "icl": -0.00777, "n_win": 43302, "dt": 41.3}
```

Derived planning constants (marginal rates over the 100→299 intervals,
eval cost from the measured full sweep):

| | byte-BDH | byte-gptrope |
|---|---|---|
| train, s/step | 0.131 (7.6 it/s) | 0.022 (45 it/s) |
| periodic eval (1024 win) | ~3.1 s | ~0.4 s |
| final full sweep (43,302 win) | ~132 s | ~16 s |
| peak VRAM (nvidia-smi) | 17,184 MB | 2,404 MB |
| projected 48k-cap wall | ~113 min | ~20 min |
| spec est_minutes / vram_mb | 130 / 18000 | 30 / 3000 |

The ~6× BDH/gptrope throughput gap is the N=2240 latent attention
(T²·N term) vs SDPA — expected, and why the §3 geometry freeze keys on
the slower arm. Note B > 16 or T = 1024 will push the BDH arm past
24 GB without `--grad-ckpt`; infeasible cells are recorded as such in
the geometry table, and a grad-ckpt fallback (math-identical,
harness-covered) is admissible but must then apply to every 8Z BDH run
alike.

**Out of scope, stays with future preregs**: the in-context recall
probe over natural distractors (its episode generator is not yet
designed — it gets its own prereg before any such probe is scored); the
C-i 10% bar recalibration (P8_DESIGN §0, after the pilot).

## 7. Amendments (append-only)

- **2026-08-16 (referee fix pass), §1**: the "curriculum flags inert"
  clause is tightened for the flag that names an experimental arm:
  `--trunc` with `--data bytes` is now **refused at argparse** (a
  silently inert floor-arm flag would train full-context with no
  warning); `--recipe`/`--k-hi` off their defaults now print a warning.
  Wiring otherwise unchanged; covered by
  `p7/test_train_bytes.py::test_data_mode_assert`.
- **2026-08-16, §6**: the smoke measurement-of-record jsonls are now
  committed files —
  `results/p8/bench/smoke8z_bdh.mallory-dev-3.b57ba2db.jsonl` and
  `results/p8/bench/smoke8z_gpt.mallory-dev-3.9ec75a50.jsonl`
  (byte-for-byte the records embedded above), closing the
  every-number-ships-with-its-measurement-file gap; the embedded table
  stays as the human-readable summary.
- **2026-08-16, §5 scope note** (pre-registered before any 8D.1 run):
  the 8D.1 grid measures init-vs-stream variance attribution on the
  **F3 REC mixture** (unchanged P7 semantics, as §5 specifies — the U/FF
  generators do not exist yet). Its transfer to the P8 REC:U:FF 2:1:1
  mixture, whose seed budgets it sets, is an **assumption**, to be
  restated as such in the 8D.1 writeup.
- **2026-08-16, §4/§5 specs**: log redirection in spec cmds changed
  `>` → `>>` (a worker re-run no longer truncates the previous
  attempt's log); no training-semantics change; per-instance jsonls
  were already append-safe.
