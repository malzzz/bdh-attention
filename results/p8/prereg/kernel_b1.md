# K1 pre-registration — the B1 delta-erase production kernel (frozen contract)

2026-08-16. Code: `p7/modeling.py` (`erase_scan`, `_level_erase`,
`_attend_erase`, `_erase_gate`), wiring `p7/train.py`, tests
`p7/test_harness.py` (erase suite). Measurement files:
`results/p8/bench/kernel_b1_bench.txt` (+ `bench_kernel_b1.py`),
`results/p8/bench/golden_b0_logits.pt`, harness output in the closing
commit. Sources of the pinned decisions: P8_DESIGN §1/§4/§A1-A2,
rev_theory T2/T3/T19/T20/T21, rev_ops O1/O6/O7/O12,
`results/p8/bench/delta_dtype.txt` (D1). This file freezes the kernel;
changes after any B1 arm launches are protocol violations (append-only
amendments below the line).

## 1. Update rule (P8_DESIGN §1 as corrected by review)

Per token, per level, in the repo orientation `S ∈ R^{N×D}` (keys on the
left — rev_theory T20):

    S ← (I − s_t k̂_t k̂_tᵀ) S + k_t v_tᵀ        k̂ = k / ‖k‖

- **k** is the level's rotated sparse code `rope(relu(x·encoder))` — the
  same tied Q=K read key as B0; **v** is the level input `x` (B0's value).
- **Erase direction NORMALIZED** (T2 ≡ O1, option 1): eigenvalue along
  k̂ is exactly `1 − s_t` — Grazzi's spectrum ([0,1] b1a, [−1,1] b1b) at
  any key scale. **Write term keeps RAW k**: the mass-war/ledger
  semantics of the additive channel survive untouched.
- **Gate**: `s_t = σ(w·x_t)` (b1a, s∈(0,1)) or `2σ(w·x_t)` (b1b,
  s∈(0,2)); `w` is per-head `[nh, D]` (`erase_w`), **shared across
  levels** (T21) — each level evaluates it on its own residual input, so
  per-level erase differs with one shared parameter. Gate logits are
  computed **fp32** regardless of autocast. `erase_w` is created after
  every pre-existing parameter: erase='none' models are RNG- and
  state-dict-identical to the pre-kernel BDH, and erase arms share their
  init draws with B0 at matched `--seed-init` (paired analyses).
- **denom `z` stays UN-ERASED** (T19, pre-registered): under
  `norm='denom'` the denominator accumulates raw `k` exactly as B0 —
  only the S numerator is erased; the erased read is scaled down and LN
  restores it. `norm='raw'` (the §2 default for all 8B training arms)
  has no denominator.
- **Runtime invariant (contract check)**: per chunk,
  `assert max s_t < smax − δ`, `smax` = 1 (b1a) / 2 (b1b), `δ = 1e-6`
  (`ERASE_DELTA`), asserted on the fp32 gate via `torch._assert_async`
  inside the compiled graph. Trivially true by construction with the
  normalized direction (σ < 1 in exact arithmetic); a trip means the
  fp32 gate saturated to within δ of the open bound and is the **G2′
  implementation-divergence early-stop event** — the only early stop for
  either arm, never a silent state.

## 2. Fast path (training / gates): chunked WY with the T20 reassociation

`_level_erase` / `erase_scan`, C = `cfg.chunk` = **128 default**. Within
a chunk entered at state S₀, with Kn the normalized keys, c = ‖k‖ raw
norms, and the split rule above:

    W  = (I + tril(diag(s)·KnKnᵀ, −1))⁻¹ (diag(c)·V − diag(s)·Kn S₀)
    o  = diag(c)·(Kn S₀ + tril(KnKnᵀ, −1)·W)     ← the raw strictly-causal read
    S' = S₀ + Knᵀ W
    den = diag(c)·(Kn z₀ + tril(KnKnᵀ,−1)·c)     (denom only; z un-erased)

The **T20 reassociation**: `KK = KnKnᵀ` and the cross-chunk read
`kS = Kn S₀` are computed once and reused by the erase (inside the solve
rhs) and by the output — the erase term IS the strictly-causal read; no
WY W-matrix and no explicit inverse is ever materialized. This is the
measured 1.29× lever, declared fp-order change (perf_review §3 flag 3).
Equivalence with the per-token rule verified three independent ways (§4).
Ragged final chunks are handled (`eye[:L,:L]`); the last-chunk state is
not carried (stateless training path).

**Per-level grad-ckpt** is the config option `erase_ckpt` (train flag
`--erase-ckpt`); `grad_ckpt` also engages it. The non-exclusive form.

## 3. Dtype contract (D1, pinned — not a speedup)

Exactly as `delta_dtype.txt` §5 recommends: **bf16 matmuls, fp32
triangular solve, fp32 S/z accumulators** under the training bf16
autocast, written explicitly (`erase_scan` runs with autocast disabled;
work dtype = bf16 iff cuda autocast is active, else the input dtype —
fp32 in every equivalence lane). D1 established this is **autocast-native
behavior** (autocast already runs the recurrence this way by promotion;
the dtype policy is a ~1% null lever) — it is pinned in code so the fp32
solve is a contract rather than an accident of `eye`/`diag_embed`
promotion. The bf16 S accumulator remains rejected (dominated). `c` and
`s` travel fp32 end-to-end and are cast per-chunk at the matmul boundary;
the normalization `k̂ = K/(‖K‖+1e-6)` is fp32.

## 4. Equivalence and invariance tests (all in `p7/test_harness.py`, GPU lock)

| test | gate | measured (this commit) |
|---|---|---|
| `test_erase_none_golden` — erase='none' bit-identical to pre-kernel BDH (golden logits @ HEAD 2cb774e, both norms, fast+stateful, state-dict keys; `golden_b0_logits.pt` is repo-policy-untracked `*.pt`, pinned by sha256 `fba7366c78fe36fcc083ba5b2957dadd4286139ecb4585a6bc621f7ec1b0c402`, generator `results/p8/bench/gen_golden_b0.py` @ 2cb774e) | `torch.equal` | bitwise PASS |
| `test_erase_fast_vs_stateful` — chunked WY vs token-sequential, fp32, both norms × b1a/b1b + probe surface | rel ≤ 1e-5 | 1.8–4.2e-6 |
| `test_erase_identity` — split-read at pos0, erase on; write=False idempotent | rel ≤ 1e-5 | 0.9–1.1e-6 |
| `test_erase_chunk_invariance` — C∈{64,128,256} pairwise on logits, T=512 (the mandatory §A1/flag-4 compensating control) | rel ≤ 1e-5 | ≤ 3.9e-6 |
| `test_erase_fp64_reference` — production split form vs independent fp64 token-sequential at **trained-key statistics** (`ckpt_bdh32d_f3_s0x`, O1 method), o and S_final, 6 levels × both modes | rel ≤ 1e-4 | ≤ 1.14e-6 |
| `test_erase_grad_ckpt` — erase_ckpt vs plain grads, eager fp32 | rel ≤ 1e-4 | 0.0 |
| `test_erase_compile` — `torch._dynamo.explain` 0 graph breaks (b1a/b1b × ckpt on/off) + fullgraph compiled train step incl. the assert lowering | breaks == 0 | 0 breaks; step OK |

**Deviation, declared**: the O6 boilerplate "fast≡stateful ≤1e-6 fp32" is
not attainable for the T20-reassociated chunk form against the sequential
recurrence — the reassociation itself is a declared fp-order change at
2.92e-6 (perf_review §3 flag 3), and the measured 1.8–4.2e-6 (random-init
keys) sits exactly in that class. The gate is therefore **1e-5** with
measured values printed, and the **binding numerics contract is the fp64
trained-key gate (≤1e-4, measured ≤1.2e-6)** — the same structure D1 used.
Chunk-size invariance is likewise fp-regrouping-bounded (≤3.9e-6), not
bitwise. Pre-registered here, before any B1 arm launches.

## 5. Stateful path and the erase-mass probe (O6 / O7)

`_attend_erase` is the **token-sequential recurrence** — the dual
implementation every eval instrument runs (`battery.py`/`capacity.py`
call signature unchanged: `model(x, state=st, write=False, pos0=…)`).
fp32 throughout; per token the read `a_t = k̂_tᵀS_{t−1}` is computed once
and shared by output (`o_t = ‖k_t‖a_t`), erase
(`S_t = S_{t−1} + k̂_t(‖k_t‖v_t − s_t a_t)ᵀ`) and probe.

**Erase-mass probe** (O7's replacement for the ledger/anti-write
instruments, which are invalid on B1 — the sum decomposition of S is
false under erase): `s_t·‖k̂_tᵀS_{t−1}‖₂`, the Frobenius mass removed by
token t's erase, logged **per token, per head, per level** as a
first-class quantity: `model(x, state=st, erase_mass=probe_list)` fills
the caller's list with one fp32 `[B, nh, T]` tensor per level.
Nonnegative by construction; zero exactly where the state has no mass
along k̂ (e.g. t=0).

## 6. Planning constants and wiring

- **Pinned planning constants stand**: B1 **1.97×** plain, **2.69×**
  non-exclusive ckpt (P8_DESIGN §A1-A2/D1). Measured production kernel
  (kernel_b1_bench.txt, anchors reproduced 46.4 ms exactly): denom lane
  **91.4 ms = the D1 T20+policy number to the decimal** (1.97×); raw
  lanes (the 8B default) 85.1–86.3 ms (**1.84–1.86×**, faster than plan —
  raw computes no denominator); b1b ≡ b1a in cost. Ckpt: bench form
  118.9 ms / **2.32 GB reserved** (vs the ~125/~2.4 target); actual
  trainer path (`--erase-ckpt`, checkpoint inside the fullgraph graph)
  123.6 ms / 6.15 GB reserved — both far below the exclusive regime.
- **`--require-compile`** (O12): `torch.compile(fullgraph=True)`, any
  graph break or backend failure raises at step 1 and kills the run —
  no eager fallback. **Forced on for every `--erase != none` arm**;
  wired but default-off elsewhere. `--erase` requires `--model bdh` and
  `--compile`; `--erase-ckpt` requires `--erase`.
- **Checkpoint compatibility**: pre-kernel checkpoints ARE erase='none'
  models; `train.py` `CFG_COMPAT_DEFAULTS` makes the O8 cfg assert read
  them that way (tested in `test_full_resume`). erase/erase_ckpt live in
  the saved cfg, so any resume-time mismatch is caught by the standing
  assert.
- The pre_launch_obligations rows 1–2 (delta production kernel,
  `--require-compile`) are **closed by this package**; ledger amendment
  is left to the obligations file's owner (it carries concurrent edits).

---
Amendments (append-only) below this line.
