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

**Amendment 1 (2026-08-16, kernel referee fix pass — commit `1478640`;
adopts `results/p8/bench/xcheck_b1_report.md` findings 1/4/5/6).**

1. **§1 runtime invariant superseded (finding 1, MAJOR-OPEN — the
   pre-launch blocker).** The §1 clause "a trip means the fp32 gate
   saturated to within δ of the open bound and is the G2′
   implementation-divergence early-stop event" is WITHDRAWN: gate
   saturation is not divergence. Measured (xcheck §D fp64 gauntlet):
   s = 1.0 is better-conditioned than s = 0.5; s = 2.0 equals s = 2−1e-6
   to four significant figures; divergence begins strictly above 2 — and
   on U/FF the optimal erase policy is complete erase, so a saturated
   gate is a SUCCESSFUL arm. The per-chunk
   `torch._assert_async(max s < smax − δ)` is removed from both paths
   (on CUDA it lowered to a device-side assert: context poisoned,
   message lost). The invariant is now the xcheck recommended fix — on
   the realized eigenvalue scale, tolerance ABOVE the bound:
   `max_t s_t ≤ smax + ERASE_TOL` (1e-3), which the sigmoid
   parameterization cannot violate, so a trip means the implementation
   broke (mis-scaled β, broken ‖k‖ guard — rev_ops O1's actual target).
   Mechanism, HOST-SIDE: `erase_scan` returns realized max s_t as a 5th
   value; both paths fold it into the non-persistent buffer
   `erase_smax_real`; `train.py` reads it at gate cadence (where it
   already syncs), logs it first-class (`erase_smax_real` in every gate
   record) and raises a clean SystemExit on violation AFTER the record
   is written; the sequential path raises a host-side RuntimeError in
   place. G2′'s role is unchanged: this remains the ONLY early stop for
   B1a/B1b — only the trigger is corrected. The executable contract is
   `p7/test_erase_invariant.py`, now TRACKED: 5/5 PASS on CUDA at
   `1478640` (closed bound accepted; algebra exact at s = smax — the
   anti-clamp tripwire; rejection host-observable via the extra return;
   CUDA context alive after the trip). At 92cdf16 tests 1–3 failed;
   that failure was the finding. ERASE_DELTA is retained as the
   historical margin for the contract-test surface only. Pinned note:
   `results/p8/bench/xcheck_b1_fp64.py` §G's trip lanes are written
   against the 92cdf16 assert mechanism and 4-value return — re-run that
   script at 92cdf16, not at HEAD.

2. **§4 fp64 gate row: scope corrected + denom lane covered (finding 4,
   MAJOR).** The §4 row's "6 levels × both modes" means both MODES
   (b1a/b1b), not both norms; as committed the test ran `z=None` — the
   raw lane only. The referee's amendment text is adopted verbatim:

   > The `kernel_b1.md` §4 fp64 token-sequential equivalence gate is
   > scored on the **raw** norm — the P8_DESIGN §2.2 phase default for
   > every 8B/8C training arm — at ≤1e-4; measured 2.1e-07…9.1e-07
   > (read) and 1.7e-07…4.3e-07 (state), three orders inside the bar.
   > For the **denom** secondary spot-check the gate is scored on the
   > **pre-division read and the state** (both ≤4.3e-07); the
   > post-division read is *reported, not gated*, against the **B0
   > control measured on the same stream (6.5e-05)** as its behavioral
   > reference. Rationale: `out/(den+eps)` bottoms out at
   > `min|den+eps| = eps = 1e-3`, a 1000× amplifier the un-mutated
   > architecture already pays 6.5e-05 for; B1's 2.1e-04 is 3.3× that
   > shared instrument term and does not vary with `s`.

   Discharge: `test_erase_fp64_reference` now drives `erase_scan` with
   z and gates `den` and `z_final` pre-division at ≤1e-4 against the
   fp64 sequential reference (K2's §4 deviation-ii structure). Measured
   at `1478640`: den/z **1.54e-07** (both modes); o/S unchanged at
   1.00e-06 / 1.14e-06 (the z0 addition touches none of their ops —
   raw-lane provenance intact).

3. **WY conditioning at C=128 (finding 5, retired) — the "why C=128 is
   safe" record.** rev_ops O1's second face (the `(βκ)^C` inverse
   blow-up in the positive cone) does not materialize at trained keys:
   strictly-lower Gram cosines mean 0.079 / p99 0.540 / max 0.937
   (77.5% positive — the cone is real), yet max|(I+A)⁻¹| = 1.000 /
   1.000 / 1.702 and row-sum norm 4.04 / 6.65 / 19.01 at s = 0.5 / 1.0
   / 2.0, C=128. Normalizing the erase direction fixed both faces of
   O1.

4. **Normalization convention stated (finding 6, MINOR).** The kernel
   computes `k̂ = k/(‖k‖+1e-6)` and writes `‖k‖·k̂` — exactly the
   literal spec applied to the rescaled key `k′ = k·‖k‖/(‖k‖+1e-6)`:
   erase direction exact, all terms shrunk by the shared factor
   `ε/(‖k‖+ε)` ≈ 3.4e-08 at trained scale (‖k‖≈29) but ~1e-6 at
   random-init scale (‖k‖≈3.5). Both production paths share the
   convention (it cancels between them); any independent reference must
   run at trained-key scale or reuse the kernel's kn, else it shows a
   spurious ~1e-6.

5. **Certificates clause discharged.** The production kernel is now
   equivalence-tested against the named pre-registered reference
   `MirrorBDH._delta_read`
   (`p7/certs/test_certs.py::test_production_vs_mirror_delta`: fast +
   sequential + O7 erase-mass probe, b1a/b1b, raw norm, trained-key
   scale, worst rel **3.4e-07** ≤ 1e-4). Cross-reference:
   certificates.md amendment of this date.

All §4 gates re-run in full at `1478640` under the GPU lock: golden
bitwise PASS unchanged, every pinned number reproduced, 0 graph breaks
×4 with the buffer fold, fullgraph step OK (realized max-s 1.5287);
trainer smoke logs `erase_smax_real` 0.627139 at gate cadence. ALL
HARNESS TESTS PASS.

**Amendment 1 (2026-08-16, K-fix pass; code commit `1478640`).** Adopts the
committed referee findings of `results/p8/bench/xcheck_b1_report.md`
(finding 1 MAJOR/F1-BLOCKER, finding 4 MAJOR, findings 5–6) and referee
REF-K12-1. Original text above untouched; where this amendment conflicts
with §1's "Runtime invariant" paragraph or the §4 fp64 row's wording, the
amendment governs. All fixes landed and re-measured before any B1 arm
launch (full harness pass at `1478640`).

1. **Saturation is not divergence — the §1 trip semantics are dropped.**
   Measured (xcheck §D): s = 1.0 is *better*-conditioned than s = 0.5;
   s = 2.0 equals s = 2−1e-6 to four significant figures; divergence
   begins strictly above 2. The trip was reachable by a SUCCESSFUL run
   (complete erase is the U/FF optimum; the fp32 sigmoid saturates at
   w·x ≳ 16.6), and the b1a bound of 1 was an additional constraint the
   spec never stated. s ∈ {1, 2} are stable states.
2. **New invariant + mechanism (the xcheck recommended fix, adopted).**
   Invariant: realized max s_t ≤ smax + `ERASE_TOL` (1e-3) — under this
   parameterization s_t IS β_t‖k_t‖², so a violation is unreachable
   through the sigmoid gate and means the implementation broke
   (mis-scaled β, broken ‖k‖ guard — the rev_ops O1 case). Mechanism
   HOST-SIDE, never `torch._assert_async` (device-side assert: poisons
   the CUDA context, message lost): `erase_scan` returns the realized
   max as a 5th value; both paths fold it into the non-persistent model
   buffer `erase_smax_real`; `train.py` reads it at gate cadence, logs
   it first-class (`erase_smax_real` in every gate record — the
   quantity a B1 arm wants to know about its gate), and raises a clean
   SystemExit on violation, written AFTER the gate record so the trip
   is on the run's own log. Still the ONLY early stop for either arm —
   G2′ semantics preserved, trigger corrected. The sequential path
   additionally raises a host RuntimeError in place (eval-only path).
   `ERASE_DELTA` is retained as the historical margin only. 0 graph
   breaks ×4 and the fullgraph train step re-verified WITH the buffer
   fold (realized max-s 1.5287 at the test gate); trainer smoke logs
   `erase_smax_real` 0.627139 at gate cadence. K2's `GATE_REBASE_MAX`
   rides the same mechanism (kernel_b3.md Amendment 1).
3. **Executable contract tracked.** `p7/test_erase_invariant.py` (the
   referee contract: accept the closed bound, exact algebra at s = smax
   — the anti-clamp tripwire, host-observable rejection at smax+0.5,
   CUDA context alive after a trip) is committed at `1478640` and
   passes 5/5 on CUDA. At `92cdf16` tests 1–3 failed; that failure was
   finding F1.
4. **§4 fp64 row scope + denominator lane (xcheck finding 4, adopted as
   supplied).** The §4 row's "both modes" means both ERASE MODES
   (b1a/b1b); the gate is scored on the **raw** norm — the P8_DESIGN
   §2.2 phase default for every 8B/8C training arm — at ≤1e-4; measured
   2.1e-07…9.1e-07 (read) and 1.7e-07…4.3e-07 (state) by the xcheck,
   ≤1.14e-6 by the harness. For the **denom** secondary spot-check the
   gate is scored on the **pre-division read and the state**; the
   post-division read is *reported, not gated*, against the **B0
   control measured on the same stream (6.5e-05)** as its behavioral
   reference. Rationale: `out/(den+eps)` bottoms out at
   `min|den+eps| = eps = 1e-3`, a 1000× amplifier the un-mutated
   architecture already pays 6.5e-05 for; B1's 2.1e-04 is 3.3× that
   shared instrument term and does not vary with `s`.
   `test_erase_fp64_reference` now exercises the denominator lane
   pre-division: den and z_final vs the fp64 sequential reference on
   the same trained-key stream, measured **1.54e-07 both modes**
   (≤1e-4); the o/S numbers keep their 92cdf16 provenance
   (1.00e-06/1.14e-06 — the added z₀ touches none of their ops).
5. **Conditioning record (xcheck finding 5 — why C=128 is safe).** At
   trained-key geometry (strictly-lower Gram cosines 77.5% positive,
   max 0.937) the WY inverse is bounded: max-norm ≤ 1.702, row-sum
   ≤ 19.01 at the worst admissible s = 2, C = 128 — rev_ops O1's
   conditioning face is closed by measurement, not argument.
6. **Convention line (xcheck finding 6).** `k̂ = k/(‖k‖+1e-6)` —
   exactly the literal spec applied to the rescaled key
   `k' = k·‖k‖/(‖k‖+1e-6)`: erase direction exact, shared shrink
   3.4e-08 at trained scale but ~1e-6 at random-init scale. fp64
   references must run at trained-key scale or reuse the kernel's `kn`
   (as the landed tests and `test_production_vs_mirror_delta` do).
7. **Pinned-script note.** `results/p8/bench/xcheck_b1_fp64.py`'s §G
   trip lanes drive the `92cdf16` 4-tuple/`_assert_async` surface; the
   script remains the measurement record of THAT commit (its header
   pins the modeling.py sha) — re-run it at `92cdf16`, not at HEAD.
