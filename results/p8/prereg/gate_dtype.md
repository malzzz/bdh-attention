# P8 pre-registration: gate fast lane + gate dtype (perf_review items 1+3)

**Date**: 2026-08-16 · **Code**: `p7/gates.py` (new), `p7/train.py` (gate
path), `p7/test_gates.py` (new), branch `fable-phase8` · **Status**: landed
before any P8 training run. Closes perf_review §3 flag 1 (the two
pre-registration gaps: norope checkpoints unswept; no low-EM coverage
beyond one checkpoint).

## What ships

- **Fast lane** (`p7/gates.py::GateRunner`, from the reviewed reference
  `results/p8/bench/bench_gate.py`): episode tensors cached on device,
  fixed pad T=512 (episodes ≤ 458 tokens; right-padding exact under strict
  causality), one `torch.compile(dynamic=False)` forward per run, **bf16
  autocast default**, device-side hit accumulation, single host sync per
  gate. `--gate-fp32` selects the compiled-fp32 fallback. Off-cuda devices
  run the same fixed-pad math eager fp32.
- **Metric semantics unchanged**: `gate_k1`/`gate_k4` keys, held-out
  pairing pool, `eval_episodes(777 + K, K, n)` seed convention, argmax at
  each row's last real index. The P7 production gate survives verbatim as
  `p7/gates.py::clean_gate_ref` (reference lane, never used in training).
- **Criterion gate n=256** (P8_DESIGN §2.3, rev_methods M16) via
  `--gate-n` default 256. The stopping-rule text is unchanged (gate_k4 ≥
  0.9 twice consecutively → +2k steps → stop). The n=256 draw extends the
  P7 n=64 draw (same rng stream; asserted in `test_gates.py`), so P8 gates
  remain episode-level comparable to P7 on their first 64 episodes.
- **gap_hi/long_tail plumbed** through `GateRunner`/`clean_gate_ref` into
  `eval_episodes` (rev_ops O17, for F4's stage-graded gate). Defaults
  `gap_hi=8, long_tail=True` = hardest stage = P7 behavior; every gate in
  this document and in the trainer runs at the defaults.

## A/B sweep (this session; closes the review's gaps)

Script/output: `results/p8/bench/gate_dtype_sweep.{py,txt}` — all 13 BDH +
5 ropegpt P7 checkpoints, K ∈ {1,4}, n=256 (first 64 = the review's rows),
lanes **A** = P7 eager-fp32 reference, **B** = bf16 fast lane, **C** =
compiled-fp32 fast lane. Platform: torch 2.13.0+cu126, driver 580.178.04,
RTX 4090 (the review's bench ran pre-upgrade on 560.35.05; §A1 rebaseline
applies). Two full runs produced identical tables (deterministic).

Headline results:

1. **Lane C is exact**: compiled-fp32 fast lane = eager-fp32 reference
   with **0/256 argmax flips on every checkpoint, both K** (36/36 rows).
   The restructuring itself (fixed pad 512, batching, compile, single
   sync) changes nothing; every deviation in lane B is bf16 alone.
   `test_gates.py` asserts this exactness (BDH + ropegpt, compiled +
   eager, default + non-default stage) — no tolerance needed.
2. **Review rows reproduced**: s0x fp32 EM k1 0.9844 / k4 0.9531 and the
   s1 k4@64 0.2188→0.1875 (2 EM-affecting of 3 argmax flips) match the
   review's bench exactly; timings 3.81–3.83x mult-32 / 3.21x mult-128
   vs the review's 3.85x / 3.21x (within post-upgrade noise).
3. **Norope gap closed** (3 checkpoints): worst row is
   `bdh32dnorope_f3_s1` K=1 — 23/256 argmax flips but only 2 EM-affecting
   (compensating; EM 0.7969 identical in both lanes). All norope EM deltas
   ≤ 1 episode at n=256.
4. **Low-EM coverage**: worst EM-affecting anywhere is `bdh32d_f3_s1` K=4
   (EM 0.2266): 4/256 = 1.6%, net ΔEM −0.0078 — proportionally at/below
   the review's 2/64 = 3.1% worst case on the same checkpoint. The
   degenerate-EM checkpoints (`gpttrunc_s0`, `bdh32r_s0`, EM ≈ 0) show
   the largest pred churn (up to 57/256) with **zero** EM effect —
   near-uniform logit landscapes, not criterion-relevant.
5. **Criterion-relevant regime** (EM ≥ 0.78): worst |ΔEM| = 1 episode
   (0.0039); most rows exact.

Timing (per K1+K4 gate-pair, `bdh32d_f3_s0x` unless noted):

| lane | n=64 | n=256 | speedup |
|---|---|---|---|
| A ref (P7 eager fp32) | 509.4 ms | 2045.3 ms | 1x |
| B bf16 fast (default) | 133.7 ms | 534.0 ms | **3.81–3.83x** (mult-128: 3.21x) |
| C fp32 fast (`--gate-fp32`) | — | 1389.2 ms | **1.47x** |

Note: the fallback measured 1.47x, not the "~2–3x" assumed in planning —
fp32 exactness costs 2.6x of the fast lane's speed. At n=256 the bf16 gate
costs ~534 ms/pair — comparable to the old n=64 gate (509 ms), i.e. the
M16 4x-n raise ships at zero wall-clock regression.

## Pre-registered decision

- **Phase-wide gate dtype: bf16**, all P8 arms, both model families, and
  the O3 `gate_u`/`gate_ff`/`gate_par` families built on this template.
  Justification against the review's rule ("bf16 unless flips beyond the
  2/64 worst case at low EM"): no checkpoint exceeded that bound; at the
  0.9 stopping threshold the measured bf16 perturbation is ≤ 1–2 episodes
  (≤ 0.008), far below the episode-draw noise at n=256 (binomial sd ≈
  0.019 at EM 0.9), and the two-consecutive rule integrates it out.
- `--gate-fp32` is the pinned fallback (exact, 1.47x). Any P8 run using
  it has gates incomparable to the bf16 fleet: allowed only with a logged
  reason, never mixed within a comparison.
- **Gate numerics never change mid-phase**: dtype (bf16), pad (512),
  n (256), seed convention (777+K), pool (heldout), stage defaults
  (gap_hi=8/long_tail=True), argmax readout are frozen for all of P8 from
  this commit. Any change is an append-only amendment plus a full
  re-sweep of this table.
- n=64→256 is itself a pre-registered criterion change vs P7 (M16): @256
  EMs differ from @64 (e.g. `bdh32d_f3_s2` K=4 0.3281@64 vs 0.2656@256),
  so stopping behavior shifts by design — applied from the first P8 run,
  uniformly, never mid-phase.

## Measurement files

- `results/p8/bench/gate_dtype_sweep.py` + `.txt` (committed output).
- `p7/test_gates.py`: episode-draw semantics, exact fp32 equality, speed
  smoke (>2x asserted; 3.83x measured).
- `p7/test_harness.py`: ALL HARNESS TESTS PASS after the trainer change.
