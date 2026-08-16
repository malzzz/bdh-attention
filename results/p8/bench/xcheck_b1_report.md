# K1 referee report — independent cross-check of the B1 delta-erase kernel

2026-08-16. Referee pass on package K1's production kernel, run by a second
agent that did **not** write the kernel.

- **Kernel under test**: commit `92cdf16`, `p7/modeling.py` sha256
  `f6522749d97d55e46b8966a3ad8ce5f7308fb12c45302e04dbce4dab928fc387`
  (`erase_scan` / `_level_erase` / `_attend_erase`). The file was byte-identical
  before and after the commit, so every number here is against landed code.
- **Measurement script**: `results/p8/bench/xcheck_b1_fp64.py`;
  verbatim output `results/p8/bench/xcheck_b1_fp64.txt` (7 s, CPU).
- **Contract reviewed against**: `results/p8/prereg/kernel_b1.md` @ `92cdf16`.

Why a separate pass exists: K1 was accidentally double-assigned. Rather than
have two workers edit `p7/modeling.py` concurrently — the phantom-twin shape
this repo has already paid for once — the second worker was re-tasked as the
package's adversarial referee. This report is that referee's output. The
implementer's own measurements are in `results/p8/bench/kernel_b1_bench.txt`
and are not re-used here except where cited.

**Method.** The reference is written from `P8_DESIGN` §1 alone and shares no
code with the kernel:

    S_t = (I − s_t k̂_t k̂_tᵀ) S_{t−1} + k_t h_tᵀ ,  k̂ = k/‖k‖
    z_t = z_{t−1} + k_t          (UN-erased — rev_theory T19)
    o_t = k_t · S_{t−1}          (strictly causal, raw key — T20)

token-sequential in **fp64**, compared against the kernel's chunked WY form in
fp32. CPU-only by construction: it needs no GPU lock, so it ran while the
implementer's timing bench held the device and could not perturb it. Trained-key
sections drive `results/p7/ckpt_bdh32d_f3_s0x.pt` over a held-out K=4 episode
stream (the rev_ops O1 / `bench_delta_dtype.py` methodology).

## Verdict table

| # | Finding | Severity | State |
|---|---|---|---|
| 1 | The runtime invariant kills **benign** saturated gates and cannot separate them from real divergence | MAJOR | **OPEN — fix before any B1 arm launches** |
| 2 | 0 graph breaks with the contract assert in place; `fullgraph=True` runs | — | **GREEN (verified)** |
| 3 | WY/T20 algebra, T19 denominator, T21 gate: all correct | — | **PASS (verified)** |
| 4 | The `≤1e-4` fp32 gate is scored on a lane that excludes the denominator; on `denom` it is unattainable — for B0 too | MAJOR (pre-registration) | **OPEN — amend `kernel_b1.md` §4** |
| 5 | rev_ops O1's "second face" (WY inverse blow-up in the positive cone) does **not** materialize | — | **RETIRED (measured)** |
| 6 | The `k/(‖k‖+1e-6)` guard is exactly a 3.4e-08 key rescale — but reaches ~1e-6 at random-init key scales | MINOR | note for `kernel_b1.md`; already avoided by the landed test |

---

## Finding 1 — MAJOR, OPEN. The invariant fires on states the design wants

`erase_scan` asserts, per chunk:

```
torch._assert_async(sc.max() < smax - ERASE_DELTA, ...)   # ERASE_DELTA = 1e-6
```

with `smax` = 1.0 (b1a) / 2.0 (b1b), on the fp32 gate. `kernel_b1.md` §1 makes
the semantics explicit: *"a trip means the fp32 gate saturated to within δ of
the open bound and is the **G2′ implementation-divergence early-stop event** —
the only early stop for either arm"*. **That equation — gate saturated ⇒
implementation diverged — is empirically false**, so this is a
pre-registration fix as well as a code fix.

**(a) The states it rejects are benign — measured.** Section D drives 512
tokens at fixed `s`, in two regimes: random keys, and a 4-direction key pool
re-fired ~128× each (rev_theory T2's "template tokens fire on every fact" case,
the worst case for a delta rule). Final state Frobenius norms:

| s | random keys | 4-key pool |
|---|---|---|
| 0.50 | 3.30e+02 | 6.90e+01 |
| **1.00 (b1a bound)** | 2.88e+02 | 5.86e+01 |
| 1.999999 | 6.54e+02 | 7.15e+02 |
| **2.00 (b1b bound)** | 6.54e+02 | 7.15e+02 |
| 2.05 (out of spec) | 7.54e+02 | 1.28e+05 |
| 2.50 (out of spec) | 8.02e+03 | 6.47e+28 |

`s = 1.0` is not merely survivable, it is **better conditioned than `s = 0.5`**
(complete erase is the cleanest write). `s = 2.0` is indistinguishable from
`s = 2 − 1e-6` to four significant figures — the margin `δ` buys nothing.
Divergence begins strictly *above* 2, exactly as rev_ops O1 predicts, and there
it is violent (6.5e+28 by token 512). So the bound that matters is `s ≤ 2`, and
with the normalized erase direction that bound holds **by construction**
(`s = 2σ(·) ≤ 2`).

**(b) It cannot separate the benign case from the divergent one.** Section G
trips `erase_scan` deliberately: at `s = 2.0` (benign) and at `s = 2.5`
(6.5e+28 divergent) it raises the *same* error, eager and compiled. An
invariant that fires identically on the in-spec bound and on genuine divergence
carries no information.

**(c) The cost of a false trip is an arm.** P8_DESIGN G2′ makes this invariant
*the only* early-stop for B1a/B1b. And the trip is reachable by a *successful*
run, not a broken one: it needs `σ(w·x) ≥ 1 − 1e-6`, i.e. `w·x ≳ 13.8`. `x` is
LayerNormed with `elementwise_affine=False`, so `‖x‖₂ = √D = 16` exactly; a
per-head gate row of norm ≳ 0.86 with good alignment suffices. Init is 0.32 and
the arm trains 48k steps at lr 2e-3. Worse, the *task* pushes that way: on U
(rebind = overwrite) and FF (SET/RESET) the optimal erase policy is complete
erase, i.e. `s → 1` for b1a. **The gate saturating is the arm working.**

**(d) On CUDA the failure mode is worse than an exception.**
`torch._assert_async` with a device tensor enqueues a *device-side* assert: it
does not raise at the call site, it poisons the CUDA context, and the run dies
with `CUDA error: device-side assert triggered` — unrecoverable in process, and
the message the kernel carefully wrote is not what the operator sees. (Verified
on CPU, where `_assert_async` is synchronous and raises cleanly — section G.
The CUDA half is documented PyTorch semantics; I did not verify it by
deliberately crashing a context on the shared box while three packages ran.)

**Recommended fix** (faithful to rev_ops O1's actual intent — O1 asked for a
guard against `β‖k‖² ≥ 2`, i.e. against a *mis-scaled β*, not a saturated gate):

1. Assert on the realized eigenvalue scale with a tolerance **above** the
   bound: `max_t β_t‖k_t‖² ≤ smax + tol`. Under this parameterization that
   quantity *is* `s_t`, so a violation means the implementation broke (bad
   `‖k‖` guard, mis-scaled β) — the only thing an assert can usefully catch.
2. Prefer a **host-side** check to `_assert_async`: accumulate the per-chunk max
   into a non-persistent buffer and have `train.py` read it at gate cadence (it
   already syncs there). A trip becomes a clean `SystemExit` with a diagnosable
   message, and realized max-`s` becomes a **logged first-class quantity** —
   which is what a B1 arm actually wants to know about its gate.
3. If the literal `< smax − δ` is kept, `δ` must be set from where the fp32
   sigmoid saturates, and note that **the b1a bound of 1 is an additional
   constraint the spec never stated** — P8_DESIGN §1 states the invariant only
   as `max s_t < 2 − δ`, for b1b.
4. Amend `kernel_b1.md` §1 to stop equating gate saturation with
   implementation divergence, and to record that `s ∈ {1, 2}` are stable states
   (measured above).

The kernel is *right* to compute the gate in fp32 (`_erase_gate` disables
autocast): in bf16, `2σ` saturates to exactly 2.0 by `w·x ≈ 5.5`, which would
fire far sooner still.

## Finding 2 — GREEN. Zero graph breaks, with the assert in place

`torch._dynamo.explain`, both arms (section G):

| arm | `_level_erase` | full `forward(need_state=False)` | `fullgraph=True` |
|---|---|---|---|
| b1a | 0 breaks (1 graph, 91 ops) | 0 breaks | compiles + runs |
| b1b | 0 breaks (1 graph, 92 ops) | 0 breaks | compiles + runs |

The `torch._assert_async` does not break the graph — the specific risk I raised
before reading the kernel is **not** present. Corroborated on CUDA by the
implementer's own bench lanes (e)/(f), whole-model `fullgraph=True` at
85.1 / 123.6 ms, and by `test_erase_compile`. The spec's 0-graph-break
requirement is met.

## Finding 3 — PASS. The algebra is correct

Re-derived independently, then checked numerically (sections A/B). With
`u_t = c_t v_t − s_t a_t`, `a_t = k̂_t·S_{t−1}`, `c = ‖k‖`:

    U = (I + tril(diag(s) K̂K̂ᵀ, −1))⁻¹ (diag(c)V − diag(s) K̂ S₀)
    o = diag(c)(K̂ S₀ + tril(K̂K̂ᵀ, −1) U)
    S = S₀ + K̂ᵀ U

which is `erase_scan` exactly. Measured against the fp64 sequential reference
over b1a/b1b × {raw, denom} × C ∈ {64,128,256}, with a ragged final chunk
(T=192, C=128):

- **state `S`: ≤ 4.3e-07** — fp32 round-off, in every cell;
- **read `o`, raw norm: ≤ 9.1e-07** (trained keys) / ≤ 5.4e-07 (synthetic);
- **chunk-size invariance, raw norm: ≤ 6.1e-07** across C ∈ {64,128,256}.

Confirmations worth recording as pre-registration evidence:

- **T20 satisfied twice over**: the erase term *is* the strictly-causal read
  (`kS` is computed once and consumed by both the erase RHS and the output),
  and the state keeps the repo's `S ∈ R^{N×D}` orientation.
- **T19 satisfied**: `z` accumulates `Σ c_t k̂_t = Σ k_t` — the raw, un-erased
  key sum — and `den_t = c_t[k̂_t·z₀ + Σ_{j<t}(k̂_t·k̂_j)c_j]`, which is
  `k_t·z_{t−1}` exactly. The delta rule touches `S` only.
- **T21 satisfied**: one `erase_w [n_head, n_embd]`, shared across levels,
  taking a per-level value through each level's own residual.
- **Golden provenance is sound.** `erase_w` is created after every pre-existing
  parameter, so `erase='none'` stays RNG- and state-dict-identical. The only
  non-additive diffs vs pre-kernel commit `2cb774e` are signature extensions and
  moving the `attend()` call into an `else` branch. `golden_b0_logits.pt` was
  captured at 14:46:27 from pre-kernel code, four minutes before the kernel
  landed at 14:50:23; I re-verified its sha256 equals the value pinned in
  `kernel_b1.md` (`fba7366c…b1c0f402`). The `*.pt`-untracked + sha-pinned +
  generator-committed arrangement is the right handling of a golden.
- **Independently corroborated through a second instrument.** The trainer
  package re-ran `p7/test_gates.py` in full on `92cdf16` and reproduced every
  pre-kernel EM exactly on real P7 checkpoints rather than golden hashes:
  `bdh32d_f3_s0x` fp32-eager K=1/K=4 EM 0.9844/0.9531 with 0/64 prediction
  flips, fp32-compiled stage(2,False) 1.0000/0.9688 at 0/64, `ropegpt_f3_s0`
  0.9922/0.9570 at 0/256 — all identical to the values measured at `9208d9c`,
  before the kernel existed. `test_tasks.py` mix-stream golden hashes also
  unchanged. So `erase='none'` bit-identity is now witnessed by three
  independent routes: golden logits, the gate lane on trained checkpoints, and
  the textual diff.

## Finding 4 — MAJOR (pre-registration). The fp64 gate never exercises `denom`

`test_erase_fp64_reference` calls `erase_scan(..., z=None, ...)` — it runs the
**raw lane only**. Its `kernel_b1.md` §4 row reads as if it covers the arm
("6 levels × both modes"), but "both modes" is b1a/b1b, not both norms. The
denominator lane's numerics are therefore **unmeasured** by the harness. When
measured (sections E/F), the spec's `≤1e-4` gate is not attainable there — **and
not because of the erase kernel**:

| lane | denom | raw |
|---|---|---|
| B1 erase, fp32 WY C=128 vs fp64 seq (`o`) | **2.1e-04** (over) | 2.1e-07 – 9.1e-07 |
| B0 `erase='none'`, `attend()` fp32 vs fp64 seq (`o`) | 6.5e-05 (inside, 1.5× margin) | 1.6e-07 |
| B1 state `S`, either arm | 1.7e-07 – 4.3e-07 | 1.7e-07 – 4.3e-07 |

B1's `denom` number is flat at 2.1e-4 across `s` ∈ {seed-0 gate, 0.9, 1.9, 2.0}
— it does not scale with the erase at all. Cause: `out/(den+eps)` with
`min|den+eps| = 1.000e-03`, i.e. the divisor bottoms out exactly at `cfg.eps`, a
1000× amplifier on a handful of tokens. B0 already pays 6.5e-05 for it — 400× its
own raw-norm number. The `1/eps` amplifier is **shared with B0**, so the flat
2.1e-4 is an **instrument property, not a kernel defect**. But as written the
gate would be failed by a correct kernel the moment anyone extends it to
`denom`, so it needs a **pre-registration amendment**, stated here for adoption:

> The `kernel_b1.md` §4 fp64 token-sequential equivalence gate is scored on the
> **raw** norm — the P8_DESIGN §2.2 phase default for every 8B/8C training arm —
> at ≤1e-4; measured 2.1e-07…9.1e-07 (read) and 1.7e-07…4.3e-07 (state), three
> orders inside the bar. For the **denom** secondary spot-check the gate is
> scored on the **pre-division read and the state** (both ≤4.3e-07); the
> post-division read is *reported, not gated*, against the **B0 control measured
> on the same stream (6.5e-05)** as its behavioral reference. Rationale:
> `out/(den+eps)` bottoms out at `min|den+eps| = eps = 1e-3`, a 1000×
> amplifier the un-mutated architecture already pays 6.5e-05 for; B1's 2.1e-04
> is 3.3× that shared instrument term and does not vary with `s`.

## Finding 5 — RETIRED. O1's second face does not materialize

rev_ops O1 warned that the chunked form inverts `I + tril(diag(β)KKᵀ, −1)` and
that with non-negative codes "its inverse grows like `(βκ)^C`". Measured at
trained keys, C=128 (section E): the normalized Gram's strictly-lower cosines
are mean 0.079, p99 0.540, max 0.937, **77.5% positive** — the positive cone is
real. But the inverse is tame:

| s | max\|(I+A)⁻¹\| | row-sum norm |
|---|---|---|
| 0.5 | 1.000 | 4.04 |
| 1.0 | 1.000 | 6.65 |
| 2.0 | 1.702 | 19.01 |

Normalizing the erase direction (the T2/O1 fix) fixes **both** faces of O1, not
just the eigenvalue one. **This belongs in `kernel_b1.md` as its "why C=128 is
safe" line** — O1 left the conditioning face open, and these three numbers close
it: the WY inverse is bounded by 1.7 in max-norm and 19 in row-sum norm at the
worst admissible `s`, at trained-key geometry, at the production chunk size.

Trained-key context for the same stream: level-0 raw `‖k‖²` med 862.1, p90
2093.5, max 7017.0 — the same regime as O1's table (690.9 / 1700 / 12271), so
the arm is checked at realistic key scale.

## Finding 6 — MINOR. What the `‖k‖+1e-6` guard actually is

The kernel uses `k̂ = k/(‖k‖+ε)` and writes `‖k‖·k̂` rather than the spec's
`k̂ = k/‖k‖` and raw `k`. This is **exactly the literal spec applied to a
rescaled key** `k' = k·‖k‖/(‖k‖+ε)`: the erase direction `k'/‖k'‖ = k/‖k‖` is
*exact*, and read, write and denominator all shrink by the same factor
`ε/(‖k‖+ε)`. At trained scale (`‖k‖ ≈ 29`) that is **3.4e-08** — immaterial, and
self-consistent across both implementations.

One trap for whoever next re-derives the reference: the shrink is `ε/‖k‖`, so at
**random-init** key scales (section A's synthetic has `‖k‖ ≈ 3.5`) it reaches
6.2e-07, and measured spec-vs-kernel deviation is 7.9e-07 (section C) — right at
the O6 `≤1e-6` class. Both production paths share the convention so it cancels
exactly between them, but **an fp64 reference written from the spec text
(`k/‖k‖`, raw `k`) will show ~1e-6 at random init and look like a marginal
failure.** Two cheap recommendations:

1. **Run the fp64 reference at trained-key scale, explicitly.** The landed
   `test_erase_fp64_reference` already does both correct things (it reuses the
   kernel's `kn` and runs on `ckpt_bdh32d_f3_s0x` codes), so this is a note to
   keep it that way, not a defect.
2. State the convention in `kernel_b1.md` §1 (one line: `k̂ = k/(‖k‖+1e-6)`,
   equivalently the literal spec on `k' = k·‖k‖/(‖k‖+1e-6)`; erase direction
   exact; 3.4e-08 at trained scale).

## Coverage — what this pass did and did not check

Checked beyond the numerics above (read-only review of the landed commit):

- `train.py` wiring: the erase guards sit **above** the `--parse-only` early
  return, so a dry run reports the same contract the real run uses;
  `CFG_COMPAT_DEFAULTS` backfills only keys the current cfg has, so pre-kernel
  checkpoints compare as `erase='none'` and a gptrope cfg gains nothing;
  `--require-compile` is forced on for erase arms and compiles `fullgraph=True`.
  `CRITICAL_ARGS` needs no new entries: `erase`/`erase_ckpt` are `BDHConfig`
  fields and are already covered by `check_cfg`'s cfg comparison.

Not checked here:

- **No GPU numbers**: no timing, no bf16-lane numerics, no CUDA `_assert_async`
  trip. Timing/VRAM are covered by `kernel_b1_bench.txt`.
- The **erase-mass probe** is checked only for *definition* (it computes
  `s_t·‖k̂ᵀS_{t−1}‖`, the O7 quantity). It exists only on the sequential path, so
  there is no fast-path equivalent to cross-check it against.
- `_attend_erase`'s state persistence into `BDHState` across a split, beyond
  what `test_erase_identity` covers.

---

## Addendum (2026-08-16, post K-fix) — referee verification, round 2

Verification of the F1/F4 fix phase: code `1478640` (K-fix 1/2), prereg
`527862d` (K-fix 2/2, kernel_b1.md Amendment 1). Verdict up front:
**fix verified — F1 and F4 are CLOSED faithfully; B1 arms are clear to
launch from this referee's side.**

### What the fix is, and that it matches the recommendation

`1478640` implements the report's recommended shape exactly: the per-chunk
`torch._assert_async` is removed from both paths; `erase_scan` computes
`s_real = s.detach().max()` and returns it as a first-class 5th value; both
paths fold it into the non-persistent buffer `erase_smax_real` (created
conditionally and after `erase_w` — state-dict and RNG identity preserved);
`train.py` reads the buffer at gate cadence, logs it into every gate record,
and raises a clean `SystemExit` on `s_real > smax + ERASE_TOL` (1e-3,
tolerance **above** the bound) *after* the record is written; the sequential
path checks host-side in place with a catchable `RuntimeError`. Amendment 1
(`527862d`) withdraws the §1 saturation=divergence clause, adopts the F4
denom-lane amendment **verbatim**, records F5's conditioning numbers as the
"why C=128 is safe" line, states F6's normalization convention, and
discharges the certificates clause against `MirrorBDH._delta_read`
(3.4e-07). The F4 discharge is real, not just textual:
`test_erase_fp64_reference` now drives `erase_scan` with `z` and gates
`den`/`z_final` pre-division (measured 1.54e-07 at `1478640`).

### Independent re-verification (this referee, at `1478640`+`527862d`)

- **The fix changes no numerics — proven by A/A control.** The re-run
  cross-check's §A/B values differ from the committed baseline
  `xcheck_b1_fp64.txt` in the third digit on the ragged/multi-chunk lanes
  (C=128/256) while C=64 is identical. Attribution was settled by running
  the **unfixed 92cdf16 kernel in a worktree under today's conditions**: it
  reproduces today's numbers, not the baseline's — and its full §A–F output
  is **byte-identical** to the fixed kernel's at matched environment. The
  drift is environmental (CPU GEMM scheduling between the two days), the
  code contribution is exactly zero, and every value remains in its
  original class (raw ≤ 6.1e-07, denom 1e-5 eps-amplifier class), so no
  conclusion moves.
- **`p7/test_erase_invariant.py`: 5/5 PASS on CUDA, under the GPU lock,
  re-run by the referee** — closed bound accepted on both paths; algebra at
  s = smax exact to ≤1e-7 (the anti-clamp tripwire: b1a complete-erase row
  is exactly zero, b1b reflection exact, chunked and cross-chunk);
  rejection at smax+0.5 host-observable via the extra return, eager and
  compiled; **CUDA context alive after the trip** — the measured
  context-death of the pre-fix kernel (device-side assert at
  `TensorCompare.cu:109`, then `AcceleratorError` on a trivial matmul) is
  gone. At 92cdf16 this file was 4-FAIL/1-PASS; that baseline was the
  finding.
- **Full harness re-run by the referee under the lock: ALL HARNESS TESTS
  PASS**, independently confirming the fixers' own run (golden bitwise
  identity, fp64 gates incl. the new den/z lane, 0 graph breaks with the
  buffer fold, fullgraph step).
- **Ownership protocol note, for the record.** The fix agent committed the
  referee's then-uncommitted test file inside `1478640`, applying the
  5-tuple unpack under the file's reserved-ownership clause and adding a
  docstring paragraph asserting 5/5 PASS. Diff review: the five test
  bodies, tolerances, and violation-signal contract are **byte-identical**
  to the referee's version — the judge was not weakened — and the claimed
  result is now independently reproduced above. Accepted post-hoc; the
  cleaner order next time is fixer-proposes/referee-commits.
- **`xcheck_b1_fp64.py` disposal (referee's file, referee's call):
  adapted to HEAD**, superseding Amendment 1's pinned "re-run at 92cdf16"
  note — the referee instrument should verify the kernel that ships. Two
  changes: the 5-tuple unpack, and §G rewritten from "demonstrate the
  assert cannot separate bound from divergence" to "report the host-side
  separation": s=1.5/2.0 → in-spec, s=2.5 → `HOST FLAGS (G2' stop)`, eager
  and fullgraph-compiled both. §A–F are untouched.
  `xcheck_b1_fp64.txt` is regenerated at `1478640` alongside; the 92cdf16
  original remains retrievable at `07cf722`.

### Carried nits and scoping (with wire-umix corrections adopted)

- **F1 scope, bounded.** Every current validity-gates row resolves to
  `erase='none'`, `require_compile=0` — no running lane could ever reach
  the old assert; F1 was a defect of the *first B1a/B1b arm of the 8B
  wave*, fixed before any such arm launched. The measured CUDA face made
  this scoping more load-bearing, not less: context death with the
  diagnostic lost is exactly the failure a scheduler cannot debug after
  the fact (wire-umix, concurring, with the nine-row evidence). Three
  independent routes now witness `erase='none'` bit-identity: golden
  logits, the trainer package's full `test_gates.py` EM reproduction at
  zero flips, and the textual diff.
- **`require_compile` resume nit, corrected downward.** A full `--resume`
  re-derives `require_compile` from `--erase` in argparse, and `erase` is
  cfg-covered — the flag self-heals for erase arms; no O12 gap. Residual:
  a non-erase arm explicitly hardened with `--require-compile` then
  resumed bare silently loses the hardening. One optional `CRITICAL_ARGS`
  entry; fix-phase fodder.
- **GPU-lock discoverability, adopted mid-window.** The convention was
  documented (`p8ops/README.md`, `test_gates.py`, `test_p8ops.py`) but not
  at the point of use; a sweep (wire-umix, verified here) found exactly
  two CUDA-using test files missing it: `p7/test_harness.py` and
  `p7/test_sdpa.py` — the concrete hazard being spurious reds on
  timing-asserting instruments (`test_speed_smoke`'s >2× bar), not memory.
  Repo-root `CLAUDE.md` (`c579d12`) has since made the convention travel
  by repo — the fix, since only a root pointer covers files not yet
  written; the two per-file docstring lines remain as backstop for
  whoever owns those files next. `p7/test_erase_invariant.py` carries the
  pointer in its run instructions.

**Referee sign-off**: findings 1, 4, 5, 6 closed (2 fixed and verified, 2
adopted into the pre-registration); finding 2 was green at review; finding
3 was a confirmation. No findings remain open against the B1 kernel.
