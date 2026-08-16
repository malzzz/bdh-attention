# Pre-registration: fleet ops policies (p8ops/) — before any pod is provisioned

2026-08-16 · Package A3 (perf_review items 2/6/13; P8_DESIGN §2.7 as amended
by §A1). Append-only; amendments below the line with dates. Code:
`p8ops/{manifest_gen.py, worker.sh, bootstrap.py, mirror.sh, merge_jsonl.py}`,
tests `p8ops/test_p8ops.py` (all pass, CPU + GPU-lock bootstrap run,
this date).

## 1. Manifest discipline (replaces §2.7's idx%N per §A1)

- Spec rows: `{tag, cmd, est_minutes, vram_mb, lane}`; unique tags; lane ∈
  {sm_89, sm_120}. One manifest = one lane (mixed specs must be split with
  `--lane`) so a manifest never spans toolchain contracts.
- **Assignment: LPT** — runs sorted by (−est_minutes, spec index), each
  assigned to the least-loaded worker, ties to the lowest worker id.
  Deterministic: same spec bytes ⇒ byte-identical manifest (no timestamps;
  git records when). Spec sha256 stamped in the manifest header; explicit
  `worker` column on every row.
- **Immutability by construction**: the manifest is committed before workers
  start and never edited; `worker.sh` reads it exactly once into memory at
  startup and runs entirely from a parsed `main()` (a live file edit cannot
  change a running worker — the phantom-twin lesson). A new wave = a new
  manifest file.
- **Acceptance simulation** (the review's LPT-vs-idx%N test), run on
  `p8ops/example_spec.json` (32 runs, 2520 min: 8Z 6×240/270 + validity gates
  8×45 + 8D.1 18×35 — the Days-0–2 shape), sha256 `2751d90b062bdb1a..`:

  | workers | ideal | LPT makespan | idx%N makespan | ratio |
  |---|---|---|---|---|
  | 3 | 840 | 855 | 855 | 1.000 |
  | 4 | 630 | **650** | 740 | **0.878** |
  | 6 | 420 | 435 | 435 | 1.000 |

  LPT is never worse and is within 3.5% of ideal at every N; idx%N pays +14%
  makespan at N=4 (long 8Z runs landing at the same parity). Skew-dependent:
  worst-case idx%N (all long runs on one parity class) approaches 2× mean
  load, which LPT cannot exhibit (bounded at 4/3 − 1/3N of optimum).

## 2. Worker execution policy

- **Cloud: one run per pod, strictly sequential, foreground** (§A1: measured
  ~−11% aggregate steps/$ under co-scheduling from P7 jsonls; per-second
  billing makes serial free). A failed run is logged and the worker continues;
  the worker exits nonzero listing failed tags.
- **Per-run bootstrap assert** (lane contract, §3 below) — a bootstrap
  failure aborts the *worker*, not just the run: a wrong toolchain invalidates
  every subsequent run identically.
- **Per-run env** (uniform, every run, both modes):
  `TORCHINDUCTOR_CACHE_DIR=<cache-root>/inductor`,
  `TRITON_CACHE_DIR=<cache-root>/triton` (persistent across runs on the pod
  volume — the §A1-adopted env-var fix; cache blob/image machinery stays
  rejected), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Cache root:
  `/workspace/torchcache` on pods, `/data/torchcache` locally.
- **Local co-scheduling** (`--local`): ≤ K concurrent slots; each launch
  gated on `nvidia-smi` free VRAM ≥ row's declared `vram_mb` + margin
  (default 1024 MB), replacing p7's hard-coded `wait_mem` constants; 90 s
  settle after each launch so the next gate sees claimed memory. Declared
  VRAM comes from the manifest row (per-run declaration, §2.7).

## 3. Lane contracts (bootstrap.py; §A1 toolchain pins)

- **sm_89**: `torch.version.cuda == "12.6"`; image pin
  `pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime`; bare `pip install torch`
  banned (PyPI 2.13 default is CUDA-13).
- **sm_120** (only if the 5090 lane is revived): `"sm_120" in
  torch.cuda.get_arch_list()` and driver ≥ 580.65.06; image
  `pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime`.
- **Both**: CUDA available; device sm covered by the wheel arch list under
  the CUDA compatibility rule (SASS: same major, build minor ≤ device minor;
  or PTX ≤ device cc). Measured note: the local cu126 wheel lists
  `[sm_50..sm_86, sm_90]` — no literal `sm_89` — and drives the 4090 via
  sm_86 SASS; an exact-match check would false-fail every sm_89 lane, so the
  compatibility rule is the registered form.
- **Env stamp** (single JSON line on stdout, printed even on violation;
  consumed by the trainer jsonl header per §A1):
  `{"env_stamp": {lane, wheel, cuda, driver, gpu, hostname}}`.
  Verified on this box: wheel 2.13.0+cu126, driver 580.178.04, RTX 4090,
  sm_89 passes / sm_120 correctly refused.

## 4. Log merge rule (§2.7 committed dedup/merge utility)

- Inputs: `{tag}.{host}.{uuid}.jsonl`; instance := `{host}.{uuid}`.
- **Dedup key `(tag, instance, it)`; last-writer rule**: files in
  lexicographic filename order, lines in file order — the last occurrence
  wins (a rewritten/resumed logger's later row supersedes its earlier row;
  the P7 defect this fixes is an interleaved file with 51 rows / 49 unique
  its). Rows from different instances are never collapsed — they are
  different runs, distinguished by the stamped `instance` field.
- Rows without `"it"` (header/env-stamp lines) are preserved verbatim,
  instance-stamped, ahead of the data; data rows sorted by `(it, instance)`;
  merged header records inputs, rule, row and dropped-dup counts.
- Output `{tag}.merged.jsonl`; the tool refuses any `results/p7` path in
  either direction (frozen).

## 5. Mirror policy

- **Targets**: (a) same-host `/home/mallory/bdh-mirror` (the / spindle),
  cadence: after every run; (b) `/mnt/lacie/bdh-mirror` (NFS automount),
  cadence: nightly or on demand.
- **Nothing excluded** — checkpoints are the disk-only artifacts the mirror
  exists for.
- **No `--delete`**: a local deletion must never propagate to the backup.
- **Lacie is never fatal**: automount probe (20 s timeout stat), mountpoint
  check on the `/mnt/*` component (refuses to fill the local disk through an
  unmounted stub), and rsync failure all warn + exit 0 (retry later). The
  same-host mirror failing IS fatal (exit ≠ 0) — it runs on the queue path
  and must be noticed.

---
Amendments (append-only):
