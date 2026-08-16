# P8 performance review — adversarial close-out

**Date**: 2026-08-16 · **Role**: adversarial critic, final pass over 38 candidates from 6 survey agents (level-math, trainer-loop, heavy-paths, lm-scale, fleet-eval, cuda-stack) + the serial 4090 benchmark session.
**Measurement platform**: local RTX 4090, driver 560.35.05, torch 2.13.0+cu126. Credibility check passed: the in-session compiled `_level_fast` baseline reproduced the historical rev_ops number exactly (45.6 ms/step, 5.83–5.84 GB vs historical 45.6 ms / 5.87 GB), every A/B re-measured its baseline in the same process, and all runs were serial. Raw data: `results/p8/perf_review.json`.
**Scope**: P8_DESIGN §9 inventory — ~130–140 runs, ~130–140 GPU-h, $45–65 compute, **engineer-days (28–41) the binding resource**. Delta arms 2.56× / exclusive as planned; 8Z hours-scale and first-launched.

---

## 1. Benchmarked candidates — verification verdicts

Methodology was sound throughout: same-session baselines, 30-step × 3-repeat timing with ≤0.2 ms spread where reported, equivalence numbers wherever math changed. Downgrades below are about *claims*, not measurements.

| # | Candidate | Verdict | Key numbers | Adversarial notes |
|---|---|---|---|---|
| 1+3 | Gate fast lane (fixed-pad 512, compiled, bf16, cached tensors, single-sync) | **Confirmed** | 505.2→131.1 ms (3.85×) mult-32; 1536.4→478.2 ms (3.21×) mult-128; EM 0/64 flips on all ≥0.78-EM ckpts, 2/64 on the 0.22-EM s1 k4 | Results 1 and 3 are **one measurement**, not two (stacked implementation, shared baseline) — merge into one work item. Gaps: **norope checkpoints unswept**; no checkpoint sitting *at* the 0.9 stopping threshold was tested. Both must close before launch. |
| 2 | Per-level grad-ckpt on delta | **Confirmed, VRAM better than claimed** | 156.7 ms (+35%, in band); peak **2.44 GB** vs predicted 4–6 GB (4.6× reduction) | The headline "+40–70% delta-lane aggregate throughput" is **unmeasured** — the 2-process co-residency test was skipped (one-GPU-process rule), and O5's own data says co-scheduling costs ~11% aggregate. Realistic aggregate ≈1.3–1.5×, pending test. The VRAM number alone justifies landing it. |
| 4 | Skip per-save checkpoint reload | **Confirmed (local half)** | 8.1 / 37.9 ms saved per save; ~1.8 s per mult-128 run | Cloud claim (seconds/save on network volumes) is extrapolation — re-time on the first pod. Small; adopt as a free rider on the O9 atomic-save patch. |
| 5 | Delta T20 reassociation | **Confirmed, clean** | 116.4→90.3 ms (1.29×), −1.4 GB; fp32 equivalence 2.92e-6 ≪ 1e-4 gate | Below the predicted 85–95 ms band's optimistic edge — fine. Not measured combined with ckpt or dtype; the combined number is needed before re-planning the delta lane. Declare as fp-order change in the equivalence log. |
| 6 | Chunk-body selective ckpt | **Partial → REJECT** | +18% time (in band) but **8.93 GB, not 5.5–6.5** | VRAM prediction refuted. Strictly dominated by per-level ckpt (2.44 GB) for the un-exclusivity goal. Drop it. |
| 7 | B3 gated-decay fold pre-budget | **Direction confirmed; magnitude refuted upward** | 116.2 ms = **2.55×** baseline, **14.62 GB** — vs the candidate's own 1.2–1.4× / 7–8 GB; fp64 equivalence 2.18e-6/2.98e-6 | B3 is **delta-class in time and near-exclusive in VRAM** (14.62+5.87 = 20.5 GB is marginal for co-scheduling). §9's B3×5 ≈ 7 GPU-h line is undersized ~2×. Bench also found **two real bugs in the candidate's patch sketch** (chunk-boundary rebase double-counts one decay step; S-update applies k̃ scaling twice); the corrected, fp64-validated recurrence in `scratchpad/bench_gla.py` is the only admissible production form. |
| 8 | Variable-L persistent inductor cache | **Confirmed** | 22.2 s → 1.4 s for 3 graphs (~16×); ~5.5 s/graph flat; 59 MB portable artifact | 7-graph ≈ 45 s figure is extrapolation from 3 measured graphs — flagged, acceptable. Validates the **env-var** fix; see the anti-candidate adjudication in §2. |
| 9 | One chunked state-carrying delta eval kernel | **Partial** | 13.5× eager / 15.2× compiled vs per-token twin; equivalence 4.41e-6 | Design decisively supported, but the claimed **50–100× is overstated ~4–7×** at measured scale (B=1, T=304, mult-32). **Chunk-size-invariance test not run** — it is the compensating control for collapsing the fast/stateful redundancy onto one kernel, and it is mandatory before production. |
| 10 | SDPA for ropegpt | **Confirmed; headline downgraded** | 25.9→18.3 ms (**1.41×** vs compiled hand-rolled), 2.88× vs eager; −34% VRAM; equivalence 1.91e-6 | Resolves the open question: inductor's sfdp matcher does **not** rescue the masked_fill form. But the honest 8Z gain is 1.41× (8Z arms compile by default), not the advertised "5–10×" (that was vs the never-compiled P7 eager baseline). Windowed branch implemented but untimed — time before any windowed arm. |

---

## 2. Unbenchmarked candidates — triage

**Adopt on argument alone** (measured-from-logs, source-verified, or pure policy):

- **One-run-per-pod cloud policy** — measured from ten committed P7 jsonls (solo 21.9 it/s vs co-scheduled pair aggregate ~19.6): ~11% steps/$ plus halved per-run wall on per-second billing. Zero cost. Co-scheduling stays local-only.
- **LPT/snake manifest assignment** — bounded-loss scheduling arithmetic over the §9 duration table; worst-case idx%N strands a pod at ~2× mean load. The "bench" is a seconds-long CPU simulation; run it when writing the generator.
- **CUDA toolchain pins** (see §4) — source-verified; enablers, not speedups.
- **8Z geometry: keep single-chunk through T=1024** — crossover arithmetic anchored to two measurements (45.6 ms baseline validates the MAC model; C=64→128 inversion fixes the state-traffic constant). Saves 2–3 engineer-days of negative-value kernel work. Fix T and B at the pilot, freeze across arms.
- **MFU reality check conclusions** — 45% MFU (cross-checked in-session), so: one job per pod at max B, B-sweep in the pilot, and the recorded negatives (fused CE irrelevant at this vocab; keep fp32 master weights + autocast).
- **Memmap uint8 byte loader** — *not a speedup, a missing prerequisite*: the "data-loader swap" P8_DESIGN §3 assumes does not exist anywhere in the repo (n1 generates synthetic episodes). 8Z blocks on it. ~0.5 day, Days 0–2.
- **Negative result on sparsity / triangular QK^T / chunked-training** — accepted; the bounding arithmetic is sound and rev_ops-corroborated. Record in the velocity ledger so it is not re-derived.
- **Inductor-cache adjudication** (three pro-cache candidates vs one anti-candidate): both are right about different things. The anti-candidate's measured ~6.5–18 s/run startup kills the *machinery* (save_cache_artifacts blobs, baked images, per-arch invalidation surface — 0.5–1 engineer-day against ~25 min phase-wide). But result 8 measures the *env-var* version at near-zero cost covering the real exposures: ephemeral pod /tmp and variable-L's 7-graph ~45 s. **Verdict: export `TORCHINDUCTOR_CACHE_DIR`/`TRITON_CACHE_DIR` to persistent paths + the variable-L warmup loop; build nothing else.**

**Needs a benchmark first** (in priority order):

1. **Delta dtype policy** (bf16 matmuls, fp32 solve + S accumulator) — the biggest open lever: alone ~70–90 ms predicted, stacked with T20 ~55–75 ms, turning the phase's 2.56× planning constant into ~1.2–1.7× and deciding the 5090-lane question. Bench with the fp64 sequential check before the week-2 lane commitment.
2. **Combined delta stack** (T20 + per-level ckpt + dtype) and the **2-process co-residency aggregate it/s** — first queue-gap items; they set delta-lane sizing and vendor choice.
3. **Delta chunk-size sweep C=256/512** — admissibility is numerics at trained key statistics; C=512 may legitimately fail the 1e-4 gate (that is a finding).
4. **mult-128 selective ckpt / B=16-accum-1** — the 4-min bench *is* the OOM check; try full-no-ckpt first.
5. **TF32 for eval instruments** — real instrument-numerics change (~1e-3): bench the EM/M* shift, pin `test_harness` at `'highest'` with a comment, pre-register one precision for all of 8A.
6. **Instrument batching family** (battery stateless paths, capacity M-loop hoist, uniform-length stateful batching) — arguments are strong (2M+1→M+2 forwards is inspection, not conjecture) but each defined one-checkpoint A/B is the acceptance test; uniform-length episodes are a distribution change to pre-register. 1–2 days total; worth it for 8A turnaround.
7. **Fused AdamW, pinned double-buffered H2D, compile-mode sweep** — small (≤5% each), cheap benches, queue-gap items. cudagraphs peak-VRAM must be measured before any co-scheduled lane; `test_train_math_parity` per mode; never change mode mid-phase.

**Reject**:

- **Chunk-body ckpt** — refuted by measurement; dominated.
- **Cast/copy hygiene patches** — 0–3% under compile (Inductor absorbs the two big ones); the eager-gate motivation dies once the gate fast lane lands; patch (2) is a math-order change purchasing nothing. Opportunistic only.
- **Cache blob/image machinery** — per adjudication above.
- **CUDA runtime A/B stage-1** (2.11+cu126 vs 2.11+cu128) — confounded by the 2.11-vs-2.13 inductor delta, expected 0–5%; freeze cu126 for sm_89 by policy instead.
- **Pad-to-max-L** — exactness argument accepted (LN∘LN ≠ identity at the 1e-4 margin) plus ~43% wasted compute.
- **Local driver upgrade now** — deferred, see §4.

---

## 3. Ranked survivors — phase-level wall-clock across the §9 inventory

Savings are against the ~130–140 GPU-h / multi-week §9 plan; impl cost in engineer-days (the binding resource). "Flags" = equivalence-gate or pre-registration obligations.

| # | Item | Verdict | Gain (measured → phase) | Regime | Cost | Recommendation |
|---|---|---|---|---|---|---|
| 1 | **Gate fast lane** (merged: fixed-pad-512 + compiled + bf16/fp32-flag + cached tensors + single-sync; template for gate_u/ff/par) | confirmed | 3.85×/3.21× measured → est. **15–40 GPU-h + equal wall** across ~100 gated runs at P8 gate load (5 families × n=256 would otherwise be 45–57% of a solo 48k run's wall) | per-run × phase | 0.5–1 d, inside the O3 gate rewrite | **DO NOW.** Flags: pre-register one gate dtype for ALL arms (bf16 with the A/B on record, or compiled-fp32 at ~2–3×); sweep norope ckpts; never change gate numerics mid-phase. |
| 2 | **One-run-per-pod + LPT manifest** | adopt (measured logs / arithmetic) | ~11% fleet steps/$, per-run wall halved, 2–5 h makespan on the 8Z overnight critical path | cloud phase | 0.25 d | **DO NOW.** No flags. |
| 3 | **SDPA + hoisted RoPE (ropegpt)** | confirmed | 1.41× + 34% VRAM on the transformer lane: 3/6 8Z runs, all 8 task-validity gates, comparative-LM → est. 5–8 GPU-h + first-track wall | per-run, critical path | 0.25 d | **DO BEFORE 8Z**, pre-registered before the task-validity gates; one implementation phase-wide. |
| 4 | **Delta package**: T20 reassoc + per-level ckpt landed; dtype policy benched | conf. / conf. / pending | 1.29× now; 2.44 GB un-exclusives B1; dtype could take 2.56× → ~1.2–1.7× — B1 block (10 runs, ~13 GPU-h, exclusive) roughly halves and the **5090 lane may become unnecessary** | phase | ~1 d + 2 short benches | T20+ckpt **DO NOW**; dtype + combined + 2-proc co-residency benches **before the week-2 lane decision**. Flags: fp-order declaration; ckpt-with-consumed-state assert stays. |
| 5 | **Delta eval chunked kernel** (one kernel, both paths) | partial (13.5–15.2×, not 50–100×) | keeps B1/B3 battery/capacity/erase-mass local on the 4090 eval box; collapses the O6 twin cost | phase | ~1 d incl. harness reference | DO before B1/B3 evals. Flags: token-sequential reference lives in harness only; **chunk-size-invariance test mandatory**; pre-register the redundancy weakening. |
| 6 | **Inductor cache env-var + variable-L warmup** | confirmed (16×) | ~45 s per variable-L run, 30–90 s per pod × graph-family, clean dt0 telemetry | cloud | 0.1 d | **DO NOW** (env var + warmup loop only; machinery rejected). |
| 7 | **Memmap byte loader** | prerequisite | unblocks 8Z (loader does not exist) | phase | 0.5 d | **DO BEFORE 8Z** (Days 0–2). Flags: pre-register sampling distribution, doc-boundary rule, token accounting. |
| 8 | **Instrument batching** (battery / capacity hoist / uniform-length) | needs A/B | est. 5–10 GPU-h eval-box + 8A turnaround latency (the 8B-interpretation gate) | phase | 1–2 d | Implement gated on the defined one-checkpoint A/Bs. Flags: uniform-length pre-registration; state_isolation stays sequential; `state=` must clone. |
| 9 | **B3 budget correction** | measured (2.55× / 14.62 GB) | prevents ~2× undersizing of the B3×5 line and a mid-wave VRAM surprise | planning | 0 d | Adopt the corrected recurrence (bench_gla.py) as the only production form; re-price §9; consider per-level ckpt for B3's VRAM too. |
| 10 | **mult-128 selective ckpt / B=16** | bench-first | ~1.5–2 GPU-h (8E.1 ×3 + capacity-control) | per-run | 0.1 d + 4-min bench | Queue-gap bench, adopt winner. |
| 11 | **Atomic save, no per-save reload** | confirmed local | seconds/run local; possibly minutes/run on cloud volumes (unverified) | per-run | ~0 (O9 rider) | **DO NOW** with O9; re-time on first pod. |
| 12 | **TF32 instruments** | bench-first | ~1.3–1.5× instrument wall if EM/M* shift acceptable | phase (eval box) | 0.25 d | Bench + pre-register; pin harness `'highest'`. |
| 13 | **CUDA pins** (cu126 sm_89 / cu130 5090) | verified | enabler — prevents hard failure + hours-scale rented-box debugging | cloud | 0.1 d | **DO NOW** in manifest/bootstrap (§4). |
| 14 | **Fused AdamW / pinned H2D / compile-mode** | bench-first | ≤5% each; ~1–4 GPU-h combined if they pan out | per-step | 0.1 d each | Queue-gap benches; cudagraphs VRAM measured before co-scheduled lanes. |

**Consolidated equivalence-discipline / pre-registration flags** (anything here that ships without its flag is a protocol violation):
1. Gate dtype (bf16 vs compiled-fp32) feeds the `gate_k4≥0.9 twice` stopping rule — one dtype phase-wide, pre-registered, A/B on record, norope swept.
2. TF32 never leaks into `test_harness` (pin `'highest'`), uniform across all 8A arms.
3. T20 = fp-order change (2.92e-6): declared in the equivalence log.
4. Single delta kernel deliberately weakens dual-path redundancy: harness token-sequential reference + chunk-size invariance + split-read at pos0 are the compensating controls — the invariance test is **not yet written**.
5. SDPA fixed before task-validity gates; one control implementation phase-wide.
6. Uniform-length instrument episodes = distribution change vs P7 baselines: regenerate the P7 side or keep the old loop for that table.
7. B3 production recurrence = the fp64-validated corrected form, not the candidate sketch.
8. Compile-mode changes rerun `test_train_math_parity`; B and T frozen across arms at the pilot.

---

## 4. CUDA stack

**Can torch 2.13.0+cu126 drive RTX 5090 lanes? No — definitively.** The installed wheel ships SASS for sm_50–sm_90 with **no PTX fallback** (verified locally via `torch.cuda.get_arch_list()`); the 5090 is sm_120 (Blackwell), so every kernel dies with "no kernel image is available". There is **no cu128 build of torch 2.13** (the cu128 wheel line ends at 2.11.0; torch 2.13.0 ships cu126/cu130/cu132 only). Finder's sources, accepted after review: local wheel arch-list inspection; download.pytorch.org index enumeration; pytorch dev-discuss t/3337 (cu128 dropped at 2.12; cu13 builds carry sm_100/110/120); pytorch/pytorch#173237 + NVIDIA forum no-kernel-image reports; NVIDIA compatibility docs (CUDA 13.x driver floor **580.65.06**; no GeForce forward-compat package).

**Recommended containers/wheels**:
- **sm_89 (all 4090 lanes + local)**: `pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime` — toolchain-identical to the local box (2.13.0+cu126, triton 3.7.1); runs on any driver ≥525.60.13 via CUDA-12 minor-version compat. Bootstrap assert `torch.version.cuda=='12.6'`. **Ban bare `pip install torch`** — PyPI's default 2.13 build is CUDA-13 and hard-fails init on the r550–r570 drivers common on cloud 4090 hosts; explicit `--index-url .../whl/cu126` only.
- **sm_120 (Vast 5090 lanes, if kept)**: `pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime`; filter offers to driver ≥580.65.06; bootstrap asserts `'sm_120' in torch.cuda.get_arch_list()`; run the fp32 fast-vs-stateful harness once per lane; stamp wheel+driver+GPU into every jsonl header. 570-driver hosts (torch ≤2.11+cu128) are a forbidden default — they fork the torch version across lanes.
- **Cross-lane numerics**: cu130/sm_120 vs cu126/sm_89 is a toolchain+hardware fork on top of seed noise. Keep matched comparisons (each arm vs its B0) within a single lane wherever possible.

**Is the 5090 lane still needed at all?** This session weakened its rationale: per-level ckpt puts delta at 2.44 GB (+35%) and T20 gives 1.29× on 24 GB hardware; if the dtype bench lands, the delta lane rides co-scheduled community 4090s and the 5090 lane — with its cu130 fork, driver filtering, and per-lane equivalence burden — **can be dropped**. Decide after the 2-process co-residency test and the dtype bench (both queue-gap items, both < 10 min GPU).

**Local driver 560→580: WAIT — after the phase's speed-claim runs.** The local 4090 is the phase's measurement platform (every speed table, the entire eval-instrument suite) and the upgrade's expected per-step gain on sm_89 is zero. A mid-phase driver change puts an unquantified platform term under every before/after comparison, purchased as insurance that pays only if 5090 lanes both exist and misbehave. Order of operations: (1) settle the 5090-lane question above — if the lane is dropped, the upgrade loses its purpose; (2) if 5090 lanes stay and a cu130-only failure appears, upgrade in the first queue gap **after the 48k speed-claim baselines are frozen**, acceptance = reproduce 45.6/116.4 ms within noise + one full equivalence-harness pass on the untouched cu126 venv; (3) never mid-wave; never mallory-dev-1. Also skip the runnable-today cu126-vs-cu128 A/B at torch 2.11 (inductor confound, expected 0–5%) — freeze cu126 for sm_89 by policy.

---

## 5. Do these now (this week, before any pod is provisioned)

1. **Gate fast lane** inside the O3 gate rewrite (+ dtype pre-registration + norope EM sweep + `--gate-fp32` fallback).
2. **Delta T20 reassociation + per-level grad-ckpt** into the delta level; declare fp-order change; queue-gap: 2-proc co-residency + dtype + combined benches.
3. **One-run-per-pod worker loop + LPT manifest generator** (worker column explicit, immutable).
4. **Toolchain pins + bootstrap asserts** (cu126 image sm_89; cu130 image + driver≥580.65.06 filter for any 5090 lane; ban bare `pip install torch`; stamp wheel/driver/GPU in jsonl headers).
5. **Persistent `TORCHINDUCTOR_CACHE_DIR`/`TRITON_CACHE_DIR`** in queue scripts + pod volumes; variable-L warmup loop; `cache_size_limit=16`. Nothing fancier.
6. **Atomic save without per-save reload** (O9 rider).
7. **B3 re-pricing in §9** (2.55×, 14.62 GB, near-exclusive) + adopt the corrected recurrence as the only production form.

## Do before 8Z launches

1. **Memmap uint8 byte loader** (+ pre-register sampling/doc-boundary/token accounting) — 8Z cannot start without it.
2. **SDPA ropegpt**, pre-registered before the task-validity gates; time the windowed branch.
3. **8Z pilot bundle**: fix T (512 vs 1024) and B (16/24/32 sweep) once, freeze across BDH and ropegpt arms; no chunked-kernel work at these T.
4. **Gate-dtype pre-registration finalized** (A/B data exists in bench_gate.py output; close the norope gap).
5. **First-pod smoke**: cu126 image reproduces 45.6/116.4 ms within ~10%; save-timing on the network volume; cold-vs-warm cache dt0.

## Bench-first queue (queue gaps, priority order)

delta dtype policy → combined delta stack → 2-proc co-residency → delta chunk-size sweep → mult-128 ckpt config → TF32 instruments → instrument-batching A/Bs → fused AdamW → pinned H2D → compile-mode sweep (cudagraphs VRAM watched).

**Rejected — do not revisit without new evidence**: chunk-body ckpt (measured-dominated), cast/copy hygiene as scheduled work, sparsity/triangular/chunked-training restructuring (bounded), cache blob/image machinery, CUDA runtime A/B stage-1, pad-to-max-L, mid-phase local driver upgrade.
