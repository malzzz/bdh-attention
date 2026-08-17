# p8ops — P8 fleet tooling

Implements perf_review items 2/6/13 and P8_DESIGN §2.7 manifest discipline
(as amended by §A1: LPT replaces idx%N, one-run-per-pod). Policies are
pre-registered in `results/p8/prereg/fleet_ops.md`. Tests:
`python p8ops/test_p8ops.py` (CPU) / `... gpu` (adds lane asserts; run under
`.gpu.lock` locally).

## Lifecycle

```
spec.json ──manifest_gen.py──▶ manifest.jsonl ──worker.sh (per pod)──▶ runs
   │        (LPT, immutable,       │                │ per run: bootstrap.py
   │         sha-stamped)          │                │ lane assert + env wrap
   │                               ▼                ▼
   │                        commit to git    {tag}.{host}.{uuid}.jsonl
   │                                                │  + ckpt_/full_{tag}.pt
   │                                                │    ON THE INSTANCE ONLY
   │                        vast_setup.sh fetch ◀───┘
   │                              (pull to local disk — nothing else can)
   │                                                │
   └── mirror.sh local (after every run) ───────────┤
       mirror.sh lacie (nightly / on demand)        ▼
                                     merge_jsonl.py ──▶ {tag}.merged.jsonl
```

**The fetch is not optional.** `vast_setup.sh up` pushes the repo *minus*
`results/`, so every artifact a cloud run produces exists in exactly one
place — that instance's disk — until `fetch` pulls it. `mirror.sh` backs up
local disk; it reports green while a cloud checkpoint is still unreplicated,
and it cannot recover one after teardown. This is not hypothetical:
`8zf_gpt_s2` completed (val_bpb 0.61112), was destroyed unfetched, and cost
the C-ii probe its third control run (`results/p8/ops_incidents.md`).
`destroy` now refuses without a fetch receipt.

1. **Spec**: JSON list of `{tag, cmd, est_minutes, vram_mb, lane}` (lane ∈
   `sm_89|sm_120`). `example_spec.json` is the Days-0–2 shape (8Z + validity
   gates + 8D.1); its 8Z rows quote the frozen 8z_configs.md §2 invocations
   (`p7/train.py --data bytes`, smoke-measured est/vram). Use `>>` for log
   redirection (a re-run must not truncate the previous attempt's log).
2. **Manifest**: `manifest_gen.py spec.json --workers N --out m.jsonl`
   (`--simulate` prints LPT-vs-idx%N makespans; `--lane` splits mixed specs —
   one manifest = one lane). Deterministic bytes; spec sha256 + rows sha256
   in the header; written once (existing path refused), chmod 0444.
   Commit it, then **never edit it** — workers read it once at start and
   verify the rows hash (phantom-twin lesson); a new wave gets a new manifest.
3. **Workers**: `worker.sh m.jsonl <id>` on each pod — verifies the manifest
   rows hash, pins cwd to the repo root (spec cmds are repo-relative), then
   executes only worker `<id>`'s rows, strictly one at a time
   (one-run-per-pod). Per run: `bootstrap.py --lane` assert (violation kills
   the worker, draining any launched local rows first), persistent
   `TORCHINDUCTOR_CACHE_DIR`/`TRITON_CACHE_DIR` under `--cache-root` (default
   `/workspace/torchcache` on pods, `/data/torchcache` locally),
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; an absolute
   `BDH_PY`/venv is prepended to PATH so bare `python` in cmds resolves to
   it. `--dry-run` echoes. `--local --max-concurrent K` (K ≥ 1) allows K
   slots gated on each row's declared `vram_mb` + `--margin-mb` against the
   `CUDA_VISIBLE_DEVICES` target GPU. During the multi-agent dev window,
   wrap local invocations in the repo `.gpu.lock`.
4. **Fetch** (cloud only): `vast_setup.sh fetch <label> [...]` before any
   teardown — rsyncs back `results/p8/**` `ckpt_*.pt` / `full_*.pt` / `*.jsonl`
   / `*.log` / `*.txt` (the anchor record) plus the instance's own
   `/workspace/worker*.log` (→ `results/p8/podlogs/<label>/`). Files an
   incoming copy would overwrite are preserved under
   `results/.overwritten/<UTC stamp>/`, as in `mirror.sh`; `full_*.pt.prev`
   and `*.tmp` are deliberately not pulled. A clean transfer writes a
   receipt at `~/.config/vastai/fetched/<instance id>.done` (keyed by id —
   names are reused across retries); `destroy` refuses any instance without
   one, `--force` overrides. A fetch that matches **zero** artifacts warns
   loudly and still receipts — the receipt records `files`/`checkpoints`
   counts and `destroy` prints it at the moment of no return.
5. **Mirror**: `mirror.sh local` after every run (→ `/home/mallory/bdh-mirror`,
   the / spindle); `mirror.sh lacie` nightly/on-demand (→
   `/mnt/lacie/bdh-mirror`, NFS automount: unreachable ⇒ warn + exit 0,
   never fatal). Nothing excluded — checkpoints are the disk-only artifacts
   the mirror exists for. No `--delete`, ever. Overwritten files are
   preserved under `DEST/.overwritten/<UTC stamp>/`; partial transfers stage
   in `.rsync-partial`. (Trainer side of the same hazard: `train.py` refuses
   tag reuse without `--clobber` and stamps run uuid into checkpoints.)
6. **Merge**: `merge_jsonl.py --dir results/p8 --tag T` dedups
   `(tag, instance, it)`, last writer wins (lexicographic file order, line
   order); host parsed greedily from the right (legacy dotted-FQDN hosts
   merge; the trainer now writes dot-free hosts); unmatched `{tag}.*.jsonl`
   files are WARN-listed, never silently dropped. Refuses any `results/p7`
   path (frozen).

## Lane contracts (bootstrap.py, exit ≠ 0 ⇒ run nothing)

- **sm_89** (all 4090 lanes + local): `torch.version.cuda == "12.6"` —
  toolchain-identical to the local box (2.13.0+cu126, triton 3.7.1) — AND
  device capability exactly (8, 9) (a mislabeled A100/H100/3090 pod fails
  loudly instead of polluting 4090-calibrated est_minutes) AND driver
  ≥ 525.60.13 (cu126 minor-version-compat floor).
- **sm_120** (5090, only if revived): `"sm_120" in torch.cuda.get_arch_list()`
  **and** driver ≥ 580.65.06.
- Both: CUDA available and device sm covered by the wheel's arch list
  (same-major SASS or PTX — the cu126 wheel covers the 4090 via sm_86, and
  nothing covers sm_120: "no kernel image" caught before the run, not 40 min
  into it). Prints a one-line JSON env stamp (wheel/cuda/driver/gpu/hostname)
  for the trainer jsonl header.

## Pod recipe (RunPod default lane / Vast if 5090 revived)

- **sm_89**: image `pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime`
  (RunPod on-demand 4090; any driver ≥ 525.60.13). One run per pod; hold the
  pod and loop the manifest rather than re-provisioning (cold start 2–5 min).
- **sm_120** (decision-pending per §A1; dropped if the delta dtype +
  co-residency benches land): image
  `pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime`, filter offers to driver
  ≥ 580.65.06, per-lane equivalence pass before use.
- **Banned**: bare `pip install torch` (PyPI default 2.13 is a CUDA-13 build
  that hard-fails on common cloud 4090 drivers). Extra deps only via
  `--index-url https://download.pytorch.org/whl/cu126`.

## Anchor bench — a PRE-WORKER step, never a manifest row

perf_review §5 / referee residual F6: a fresh instance measures its own
platform *before* any training row, so the wave's 4090-calibrated
`est_minutes` mean something and a slow or mislabeled host costs ~6 minutes
instead of 40. The runnable form is **`p8ops/anchor_bench.py`** (~6 min
cold; exit 1 if either contract anchor — 46.4 / 118.7 ms — is outside ±10%,
in either direction: FAST means the schedule is mispriced and must be seen).

Run it one of two ways, both of which land the record in
`results/p8/bench/vast_anchor_bench.<label>.<host>.txt` on the instance and
pull it straight back to the repo:

```
vast_setup.sh up --manifest m.jsonl --workers "0 1 2" --anchor
        # per instance: rsync repo -> anchor bench -> worker.sh (detached).
        # A failing anchor BLOCKS that worker's launch (--anchor-advisory
        # records it without blocking).
vast_setup.sh anchor p8vsmoke-w0        # an instance that is already up
```

**Why it cannot be a spec row** (this was tried, and removed from
`specs/vg3_u.json`): `manifest_gen` assigns by LPT sorted on `-est_minutes`,
so the *shortest* row goes to the least-loaded worker *last*. Measured on a
3-worker manifest of the 6-row spec: worker 0 ran `u_diag_mix_s0` (60 min)
and *then* the 6-minute anchor, and workers 1–2 never ran an anchor at all.
There is no pin option, and inflating `est_minutes` to force the sort
corrupts both the schedule and the cost estimate.
`test_p8ops.py::test_no_anchor_row_in_specs` keeps it out of the specs.

`anchor_bench.py` carries a copy of the committed
`results/p8/bench/bench_delta_v2.py` protocol *because the rsync to an
instance excludes `results/`* — the committed script is never present on a
pod, so a row invoking it would have failed instantly;
`test_p8ops.py::test_anchor_bench_copy` asserts the two bodies have not
drifted. Also record, alongside the anchor: a save timed on the instance
volume, and the cold-vs-warm cache dt0 (the anchor's own wall is the cold
figure — it compiles on a fresh cache root).

## Vast.ai lane (`vast_setup.sh`) — UNTESTED pending API key

Vendor decision 2026-08-16: future waves move off RunPod (observed ~40%
lemon rate — pods that die, never expose ssh, or surface the wrong
hardware) onto Vast.ai. `vast_setup.sh` is the fleet adapter, drop-in
identical to the RunPod setup scripts from the worker's perspective: same
rsync of the repo (minus `results/` and lock files), same manifest scp,
same detached launch (`ssh -n` + `(nohup … < /dev/null &)`), same registry
line format `NAME|INSTANCE_ID|IP:PORT`, and `bootstrap.py --lane sm_89`
still gates every run on-instance — Vast hosts carry varied drivers, the
offer query only pre-filters, the assert is the contract. What it adds over
the RunPod scripts: the pre-worker `--anchor` step and the `fetch` /
fetch-gated `destroy` path.

**Transport rule** (it has bitten this program before): `ssh -n` on the
*exec* calls, plain `ssh` in every rsync `-e`. `-n` redirects stdin from
`/dev/null`, which is what a detached launch needs and what an rsync
cannot survive — rsync speaks its protocol over that stdin.
`test_p8ops.py::test_destroy_requires_fetch` asserts no `-n` reaches a
transport string.

**Status (updated 2026-08-16 ~23:00): LIVE.** Key at ~/.config/vastai/api_key
(600) since 21:48Z; pre-adapter authenticated calls by the coordinator:
account verify, SSH-key registration, market searches (search/asks PUT is
the working endpoint). First live use: vg2 wave, instance 47899090
($0.296/h, driver 595.71, bootstrap sm_89 green, worker training). The
pre-registered anchor-bench smoke runs on a dedicated instance (record in
results/p8/bench/ when landed). Historical line follows:
~~Status: no Vast API key exists yet; no authenticated call has ever been
made.** Everything is key-gated on `~/.config/vastai/api_key`
(`VAST_KEY_FILE` overrides) and validated offline only: `bash -n` +
shellcheck 0.11.0 clean; vastai-CLI 1.5.4 syntax checked against
`--help`/`--curl` (search query encoding incl. dotted `driver_version`,
`-o dph` → `dph_total asc`, create/destroy endpoint shapes); dry-run,
destroy, and all three embedded JSON parsers exercised under a stub CLI
(`VAST_BIN` env hook — tests only, the `BDH_BOOTSTRAP` pattern). First
live use follows the checklist below, nothing else.

- **Lifecycle**:
  `vast_setup.sh up --manifest m.jsonl --workers "0 1 2"` `[--name-prefix
  p8vX] [--suffix b] [--corpus] [--anchor|--anchor-advisory] [--dry-run]
  [--registry FILE] [--query Q] [--max-dph X]` · `vast_setup.sh list` ·
  `vast_setup.sh anchor NAME_OR_ID ...` · `vast_setup.sh fetch NAME_OR_ID
  ... [--dest DIR]` · `vast_setup.sh destroy NAME_OR_ID ... [--force]`.
  Per worker id, `up` runs: search offers → cheapest
  fresh offer, one **machine** per invocation (machine diversity is the
  lemon hedge) under the `--max-dph` ceiling (default $0.60/hr) →
  `create instance` with the pinned sm_89 image
  (`pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime`), `--disk 30 --ssh
  --direct --cancel-unavail`, onstart = `~/.no_auto_tmux` + rsync install
  → poll to `running` (≤10 min), resolve the direct `ip:port` from the
  `22/tcp` mapping (proxy `ssh_host:ssh_port` fallback) → **registry
  append, the moment the address is known** (every failure path below it
  must still leave an instance `fetch`/`destroy` can find) → the RunPod
  flow: rsync repo, scp manifest to `/workspace/`, optional
  `--anchor` bench (pre-worker, gating), numpy install, optional corpus
  prep (`--corpus` → `prep_corpus.py`; urllib fallback, no HF token
  needed), detached `worker.sh <manifest> <id> --cache-root
  /workspace/torchcache`. A bootstrap FATAL in the
  launch tail is flagged as a lemon with its fetch-then-destroy hint.
  `--dry-run` stops before `create instance` (selection + exact create
  command printed; ssh-key registration reported, not performed). An
  instance created but never launched is registered as `NAME|ID|-` so
  `destroy NAME` still finds it (last row wins on name reuse; addresses
  are only ever taken from rows belonging to the resolved instance id).
- **Teardown order — `fetch` → `mirror.sh all` → `destroy`.** Teardown is
  per-instance `vastai destroy instance`; destroy promptly, since on Vast
  a *stopped* instance still bills storage — but `destroy` **refuses**
  any instance with no fetch receipt at
  `~/.config/vastai/fetched/<instance id>.done`, and says which command
  to run. `--force` overrides, for an instance that holds nothing or can
  no longer be reached (`never reached running` / `sshd never accepted`
  print that hint themselves); it prints what it is discarding. The two
  cases this guard exists for are both real: the RunPod-era teardown that
  lost `ckpt_8zf_gpt_s2.pt`, and any lemon destroyed before its worker
  log was read.
- **Key file convention**: `~/.config/vastai/api_key`, one line, chmod
  600 (`mkdir -p ~/.config/vastai && (umask 077; cat >
  ~/.config/vastai/api_key)`). Caveat: vastai-CLI 1.5.4's own stored-key
  default is the *different* file `~/.config/vastai/vast_api_key`; the
  script never reads or writes the CLI store — it passes `--api-key` from
  `api_key` explicitly on every call. The CLI itself is auto-installed if
  absent (`pip install vastai` into `VAST_PY`'s env, default the bdh-poc
  venv; installable and `--help`-checkable without any key).
- **Offer query** (override with `--query`): `gpu_name=RTX_4090
  num_gpus=1 verified=True rentable=True reliability>0.98
  driver_version>=525.60.13 inet_down>200 disk_space>=30
  direct_port_count>=2`, ordered `dph` ascending. The driver floor is
  bootstrap's cu126 floor; `disk_space`/`direct_port_count` make
  `--disk 30 --ssh --direct` satisfiable. The query is a pre-filter, not
  a contract — the contract is bootstrap on the instance.
- **First use — one smoke instance before any wave**, mirroring the
  RunPod first-pod smoke: (1) write the key file; (2) `up --workers 0
  --name-prefix p8vsmoke --dry-run` on a 1-row manifest, inspect offer +
  create command; (3) re-run without `--dry-run` **with `--anchor`** —
  ONE instance; the anchor bench runs before the worker (46.4 / 118.7 ms
  within ±10%, ~6 min, its wall is the cold-cache dt0) and blocks the
  launch if the host is off-contract; then confirm the worker log's
  bootstrap env stamp (wheel 2.13.0+cu126, sm_89 pass) and that the run
  completes; (4) `fetch p8vsmoke-w0` — pulls the anchor record, the run
  jsonl/log and any checkpoint; time a save on the instance volume while
  it is still up; (5) `destroy p8vsmoke-w0` (refuses if step 4 was
  skipped), commit the smoke numbers, and only then a full wave —
  itself launched with `--anchor`, since every instance in a wave needs
  its own platform anchor.

## Wave teardown checklist (cloud)

```
vast_setup.sh list                          # what is still up
vast_setup.sh fetch p8v-w0 p8v-w1 p8v-w2    # ckpt_/full_/jsonl/log/anchor
p8ops/mirror.sh all                         # now it can back them up
vast_setup.sh destroy p8v-w0 p8v-w1 p8v-w2  # refuses anything unfetched
```

Run `fetch` again any time mid-wave — it is incremental, and an
overwritten local file is preserved under `results/.overwritten/<stamp>/`.
A long run's `full_{tag}.pt` is worth fetching before the run ends.
