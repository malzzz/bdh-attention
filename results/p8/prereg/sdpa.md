# Pre-registration: SDPA in the ropegpt control (P8_DESIGN §A1; perf_review §3 item 3, flag 5)

**Date**: 2026-08-16 · **Commit**: `de6ed36` (base `dd5ca28`) · **Platform**:
local RTX 4090, driver 580.178, torch 2.13.0+cu126 (the phase's official
anchor platform per §A1).

## What landed

The transformer control's hand-rolled masked_fill attention
(`review/gpt_rope.py::Attn.forward` — the module `p7/train.py` and
`p7/battery.py` import as the `gptrope` path) is replaced by
`F.scaled_dot_product_attention(is_causal=True)`, with RoPE cos/sin hoisted
out of the per-layer loop (built once per forward in `RoPEGPT.forward`,
fp32, cast to q.dtype per level — value-identical to the old per-layer
build). `build_rope`/`apply_rope` are byte-identical; RoPE application
semantics unchanged. The windowed branch (`window is not None`) uses SDPA
with an explicit boolean `attn_mask`. **The old path is removed, not
flag-gated: one control implementation phase-wide.** The old implementation
survives only as the reference function inside `p7/test_sdpa.py`.
`RoPEGPT.blocks` changed `nn.Sequential` → `nn.ModuleList` to thread
cos/sin; state-dict keys are identical and a trained P7 checkpoint
(`ckpt_ropegpt_f3_s0.pt`) loads and evaluates in the parity test below.

## Parity (p7/test_sdpa.py, fp32, no-grad; assert < 1e-4)

| input | max\|dlogit\| | rel |
|---|---|---|
| random, P7 shape (D=256, L=12, V=573, T=512) | 1.341e-06 | 4.7e-07 |
| random, 8Z-ish (D=512, L=10, V=256, T=512) | 2.086e-06 | 7.6e-07 |
| random, windowed w=64 (P7 shape, T=256) | 2.027e-06 | 7.2e-07 |
| real episodes K=4 n=64, trained ckpt, right-padded as clean_gate | 6.771e-05 | 1.7e-06 |

Argmax flips old-vs-new at the answer position on the trained checkpoint:
**0/64** (EM 0.938 both). Matches the review's measured 1.91e-6; resolves
its open question the same way (inductor's sfdp matcher does not rescue the
masked_fill form — the rewrite is required).

## Bench (results/p8/bench/bench_sdpa_landing.py → sdpa_landing.txt; compiled, bf16 autocast fwd+bwd, B=16, T=512, 30×3 median)

| shape | old (masked_fill) | new (SDPA) | speedup | peak VRAM |
|---|---|---|---|---|
| P7: D=256, L=12, vocab 573 | 18.0 ms/step, 2.71 GB | 9.3 ms/step, 1.25 GB | **1.93×** | −54% |
| 8Z-ish: D=512, L=10, vocab 256 | 25.9 ms/step, 3.15 GB | 18.9 ms/step, 2.05 GB | **1.37×** | −35% |
| windowed w=64 (P7 shape) | 18.0 ms/step, 2.71 GB | 11.9 ms/step, 1.20 GB | **1.51×** | −56% |

The 8Z-shape ratio reproduces the review's 1.41× (25.9→18.3 ms at its
vocab-705 config) within config differences; the smaller P7 shape gains
more because attention is a larger fraction of its step. The windowed
branch is now **timed** (closing the review's "implemented but untimed"
gap): any windowed arm launched this phase uses this SDPA attn_mask form.

## Pre-registered statements

1. **Ordering obligation (perf_review §3 flag 5, §5 "do before 8Z" item 2):
   this change lands before the task-validity gates and before any 8Z
   ropegpt run.** As of this commit no P8 gate arm, 8Z arm, or
   comparative-LM control has been launched; every ropegpt forward pass in
   Phase 8 therefore uses the SDPA implementation. One implementation
   phase-wide; no per-arm or mid-phase switching.
2. **P7 comparability**: all P7 ropegpt numbers were produced by the old
   implementation. The fp32 divergence is ~2e-6 relative with 0/64 argmax
   flips on a trained checkpoint at K=4 — far below every battery/gate bar
   — so P7 control numbers remain quotable next to P8 ones; any table
   mixing them cites this file.
3. **Equivalence discipline**: `p7/test_harness.py` passes post-change
   (ALL HARNESS TESTS PASS, identities ~1e-6 both norms, grad_cos
   0.9998); note the harness itself exercises only the BDH path — the
   control path's coverage is `p7/test_sdpa.py`, which is the standing
   regression for this change. A 300-step compiled gptrope smoke train ran
   end-to-end (loss 6.63→0.43, gate + config round-trip green).
4. **Scope**: no BDH function was touched; `p7/modeling.py` is unchanged
   (the gptrope path lives in `review/gpt_rope.py`, which is where this
   change lands).
