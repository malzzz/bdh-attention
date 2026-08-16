# K2 pre-registration — the B3 diagonal-gated production kernel (frozen contract)

2026-08-16. Code: `p7/modeling.py` (`gla_scan`, `_level_gated`,
`_attend_gated`, `_gate_lgamma`, `GATE_REBASE_MAX`), wiring
`p7/train.py`, tests `p7/test_harness.py` (gated suite). Measurement
files: `results/p8/bench/kernel_b3_bench.txt` (+ `bench_kernel_b3.py`),
harness output in the closing commit. Sources of the pinned decisions:
P8_DESIGN §1/§4 B3/§A1, rev_theory T10/T21, rev_ops O6/O7/O10/O12,
`results/p8/bench/bench_gla.py` (the fp64-validated corrected
recurrence — §A1: **the only admissible production form**),
`results/p8/perf_review.md` item 7. This file freezes the kernel;
changes after any B3 arm launches are protocol violations (append-only
amendments below the line).

## 1. Update rule (P8_DESIGN §1/§4 B3 as corrected by review)

Per token, per level, in the repo orientation `S ∈ R^{N×D}`:

    S ← diag(γ_t) S + k_t v_tᵀ        γ_t = σ(U x_t + b) ∈ (0,1)^N

- **Per-address diagonal** (the rev_theory T10 promotion: scalar-per-head
  buys only n_head=8 registers and is indistinguishable from B1a on the
  §4 tasks; diagonal is what Sarrof requires, and in BDH the address
  index IS the concept index — content-selective forgetting). The
  scalar variant **is not built** (B3s remains a §4 "optional if
  budget" arm with no landed owner).
- **k** is the level's rotated sparse code `rope(relu(x·encoder))` — the
  same tied Q=K key as B0, **unnormalized** (B3 has no erase direction;
  the write channel is B0's); **v** is the level input `x`.
- **Gate**: `U` is per-head `[nh, D, N]` (`gate_u`), **shared across
  levels** (the T21 discipline: one parameter, per-level γ via each
  level's residual input). Gate logits and log-decay are computed
  **fp32 regardless of autocast** (O10). `gate_u` is created after
  every pre-existing parameter: gated=False models are RNG- and
  state-dict-identical to the pre-kernel BDH, and gated arms share
  their init draws with B0 at matched `--seed-init` (paired analyses).
- **Bias b = `cfg.gated_bias`, fixed scalar, default 2.2** (train flag
  `--gated-bias`). Declared deviation from the §4 row's bare
  `γ = σ(Ux)`: the admissible reference form (`bench_gla.py`) carries
  the bias, the 2.55× planning constant was measured at b=2.2
  (γ_init ≈ 0.9), and the O10 acceptance regimes are bias-selected
  (b = logit(0.9), logit(0.7)). A zero-bias init sits at γ ≈ 0.5 —
  state half-life ~1 token, a dead arm at initialization. b is a
  cfg-saved hyperparameter (resume-asserted); changing it mid-phase is
  a protocol violation.
- **denom `z` DECAYS with the state** (pre-registered here; the
  deliberate contrast with B1's un-erased z, T19): `z ← γ_t ⊙ z + k_t`,
  so the read normalizes by the **decayed** score mass — rev_ops O10's
  ordering note ("decay applied to scores BEFORE the denominator sum"),
  realized in the fold as the ones-column of an augmented value (§2)
  and tested directly (`test_gated_denom_ordering`). O10's eps note
  restated: under heavy decay the denominator shrinks toward the
  few-token window mass (~1e3 at trained key scale), still ≫ eps=1e-3.
  `norm='raw'` (the §2 default for all 8B training arms) has no
  denominator and no augmented column.
- **B1 × B3 composition is REFUSED in code** (model assert + trainer
  guard): the combined transition was never pre-registered.
- **No gated mirror exists**: `p7/certs/mirror_ext.MirrorBDH` carries
  the K1 delta rule only, so the certificates.md §4 mirror-equivalence
  clause has no B3 analogue; the O10 acceptance (fp64 sequential
  reference at trained-key statistics, §4 below) is the binding
  numerics contract in its place.

## 2. Fast path (training / gates): the bench_gla.py fold, and its validity envelope

`_level_gated` / `gla_scan`, C = `cfg.chunk` = **128 default**. With
`c_t = Σ_{u≤t} log γ_u` (fp32 `logsigmoid` + `cumsum`, computed inside
an autocast-disabled region — O10: bf16 log-decay is quantized to
integers exactly in the strong-decay regime the arm exists to probe)
and per-chunk rebase at `base` = c of the previous chunk's last token:

    q~_i = k_i · exp(c_i − base)          (≤1 factors, work dtype)
    k~_j = k_j · exp(base − c_j)          (≥1 factors, work dtype)
    o    = q~ S₀ + tril(q~ k~ᵀ, −1) v     (strict read, decay-weighted)
    S    = diag(exp(c_last − base)) (S₀ + k~ᵀ v)      (fp32 fold)

This is the **fp64-validated corrected recurrence of `bench_gla.py`
verbatim** — §A1: the v2 patch sketch's two bugs (chunk-boundary rebase
double-count; double k~ scaling) are fixed in this form and no other
form is admissible. Dtype contract: matmuls in the work dtype (bf16 iff
the cuda autocast is on — the measurement regime; fp32 in every
equivalence lane), c/rebase/exp arithmetic and the S accumulator fp32.
Ragged final chunks are handled by slicing; the training path is
stateless (last-chunk state discarded).

**Fold-validity envelope (contract check — measured, binding).** The
k~ factor `exp(base − c_t)` grows with the per-address cumulative
log-decay inside one chunk; fp32/bf16 overflow at exp(~88.7), and the
largest intermediate carrying the factor (the `k~ᵀv` write path) adds
the key×value magnitude (measured ≤ ~26 × ~16 at trained scale, ~e^6).
Per chunk, `torch._assert_async(max(base − c) < GATE_REBASE_MAX)` with
**GATE_REBASE_MAX = 80.0** — exp(88.7−80) ≈ 6000× headroom over the
exponential (~15× over the measured coefficient). Beyond the envelope
the fold's arithmetic genuinely produces inf: a trip marks **invalid
numbers**, the G2′ implementation-divergence early-stop event — unlike
K1's gate-saturation assert (referee finding F1), the tripped state is
never a correct computation, though the *cause* can be a benign
strongly-decaying address; the assert converts silent inf into a stop.

Measured envelope landscape, `max(base − c)` per chunk (random-init
levels 0–5 and trained `ckpt_bdh32d_f3_s0x` level inputs, T=512, the
gate at seed-0 init — the K2 measurement pass, this commit):

| regime | C=64 | C=128 | C=256 |
|---|---|---|---|
| γ~0.9 (b=logit .9) | 13–18 | 25–35 | 48–53 |
| γ~0.7 (b=logit .7) | 27–52 | 53–**100** | 102–140 |

The binding quantity is the **per-address tail, not the mean**: LN'd
residuals share a common direction across tokens, so a tail address's
gate logit is *persistent* in t and its cumulative log-decay runs far
past the mean-γ estimate (mean-γ arithmetic predicts 46 at γ=0.7/C=128;
measured up to 100). Consequences, pre-registered:

- **C=128 (default) covers the γ≈0.9 regime with 2.3× margin** — the
  b=2.2 launch regime.
- **The γ≈0.7 regime is OUT of envelope at C=128** at both random-init
  and trained statistics; its acceptance lane runs at **C=64** (margin
  80/52 ≈ 1.5×). The envelope scales linearly with C.
- A training-time trip's recorded remedy is **halving `cfg.chunk`**
  (cfg-visible, resume-asserted); chunk-size invariance is a standing
  harness test, so the change is equivalence-covered by construction.
- The **sequential path (§3) has no envelope** (it never exponentiates
  a cumsum) and remains the arbiter if a trip needs a post-mortem.

**Per-level grad-ckpt** is the config option `gated_ckpt` (train flag
`--gated-ckpt`); `grad_ckpt` also engages it. The non-exclusive form.

## 3. Stateful path and the decay-weight log (O6 / O7 / surgery preservation)

`_attend_gated` is the **token-sequential recurrence** — the dual
implementation every eval instrument runs (`battery.py`/`capacity.py`
call signature unchanged). fp32 throughout; per token, decay → strict
read → write (the O10 ordering on both S and z):

    S′ = diag(γ_t) S_{t−1}    z′ = γ_t ⊙ z_{t−1}
    o_t = k_tᵀ S′             (/ (k_t·z′ + eps) under denom)
    S_t = S′ + k_t v_tᵀ       z_t = z′ + k_t

γ_t = exp(lg_t) with lg the same fp32 logsigmoid used by the fold
(shared rounding).

**Decay-weight log** (B3's §4 surgery-preservation column entry):
`model(x, state=st, decay_log=log_list)` appends **one fp32
`[B, nh, T, N]` tensor per level per call, in level order**:
`lg[b,h,t,n] = log γ_t^{(n)}` evaluated on that level's residual input.
Because the transition is diagonal, the state stays a
**per-address-reweighted sum of writes**:

    S_T = Σ_s diag(w_{s→T}) k_s v_sᵀ,   w_{s→T} = exp(Σ_{u=s+1..T} lg_u)
    z_T = Σ_s w_{s→T} ⊙ k_s

so ledger decomposition, anti-write probing and write-level surgery
remain **EXACT given the per-step γ log** (contrast B1, where the sum
decomposition is false and O7 replaced the instruments): deleting or
editing write s subtracts/replaces its term with the logged weights;
weights across multiple forward calls compose by summing logs in call
order. The executable witness is `test_gated_decay_ledger`: S and z
reconstructed from the log alone match the recurrence's own final
state at 1.9e-6 (fp32 regrouping). Log size is B·nh·T·N fp32 per level
(~67 MB at the eval geometry B=4, T=512, mult-32) — an eval-instrument
surface, like the K1 erase-mass probe, not a training-time log.

## 4. Equivalence and invariance tests (all in `p7/test_harness.py`, GPU lock)

| test | gate | measured (this commit) |
|---|---|---|
| gated=False bit-identity — witnessed by `test_erase_none_golden` (the golden config is erase='none' AND gated=False; sd-key check also pins the absence of `gate_u`) | `torch.equal` | bitwise PASS, golden sha unchanged |
| `test_gated_fast_vs_stateful` — GLA fold vs token-sequential, fp32, both norms × γ~{0.9 @ C=128, 0.7 @ C=64} + decay-log surface | rel ≤ 1e-5 | 8.5e-7 – 1.03e-6 |
| `test_gated_identity` — split-read at pos0; write=False idempotent | rel ≤ 1e-5 | 6.3–7.0e-7; bitwise idempotent |
| `test_gated_chunk_invariance` — γ~0.9: C∈{64,128,256}; γ~0.7: C∈{16,32,64} (envelope-admissible sets, §2), T=512, pairwise on logits | rel ≤ 1e-5 | ≤ 1.21e-6 |
| `test_gated_fp64_reference` — production `gla_scan` (fp32) vs INDEPENDENT fp64 sequential (sigmoid-form gate, the bench_gla `gla_seq_fp64` formulation) at **trained-key statistics** (`ckpt_bdh32d_f3_s0x`, O1 method), γ~0.9 @ C=128 and γ~0.7 @ C=64 — **the O10 acceptance**; scored on the PRE-division read (denominator column included) and S_final, 6 levels | rel ≤ 1e-4 | 6.43e-6 / 8.65e-6 |
| `test_gated_denom_ordering` — denominator column vs fp64 rebase-free direct form Σ_{j<i} Σ_n q_i k_j exp(c_i−c_j); teeth: decayed/un-decayed median ratio must be < 0.5 at γ~0.7 | rel ≤ 1e-4 | 6.24e-7; ratio 0.019 |
| `test_gated_decay_ledger` — S and z reconstructed from the decay log alone == recurrence final state (level 0, production shape) | rel ≤ 1e-5 | S 1.85e-6, z 1.92e-6 |
| `test_gated_grad_ckpt` — gated_ckpt vs plain grads (encoder + gate_u), eager fp32 | rel ≤ 1e-4 | 0.0 |
| `test_gated_compile` — `torch._dynamo.explain` 0 graph breaks ({raw, denom} × ckpt on/off) + fullgraph compiled train step incl. the GATE_REBASE_MAX assert lowering, grads finite incl. gate_u | breaks == 0 | 0 breaks; step OK |
| `test_gated_flags` — `--require-compile` forced on for `--gated`; guards refuse --gated×--erase / non-bdh / orphan --gated-ckpt / orphan --gated-bias | — | PASS |

**Deviations, declared** (mirroring kernel_b1.md §4): (i) the O6
boilerplate "fast≡stateful ≤1e-6 fp32" is missed by one cell at 1.03e-6
— the log-domain cumsum/exp vs sequential-multiply regrouping is the
same declared fp-order class as K1's T20 deviation; the gate is
**1e-5** with measured values printed, and the **binding numerics
contract is the fp64 trained-key gate (≤1e-4, measured ≤8.7e-6)**.
(ii) The fp64 gate is scored on the pre-division read and the state —
the K1-referee F4 lesson (out/(den+eps) is a shared instrument
amplifier at min|den| → eps, not kernel numerics); the denominator
itself is covered pre-division (it is a column of o) and by the
dedicated ordering test. (iii) The fp64 measured values (6.4e-6/8.7e-6)
sit above the bench's single-level 2.2–3.0e-6 because they are worst-of
o **and S_final** over 6 trained levels; same class, an order under the
gate.

## 5. Planning constants and wiring

- **Contract reproduced** (`kernel_b3_bench.txt`, baseline anchor
  reproduced 46.3 ms vs §A2's 46.4): gated denom level-compiled
  **120.3 ms = 2.60× / peak 14.94 GB alloc (15.51 reserved)** vs the
  §A1 target 2.55× / 14.62 GB — both inside the pre-stated ±5% bands
  (the production kernel adds the envelope assert and explicit-dtype
  organization to the bench form; +2% time, +2% peak). raw (the 8B
  default norm) 117.8 ms = **2.54×**. Trainer whole-model fullgraph
  form 119.7 ms / 14.54 GB.
- **New constants (this bench)**: per-level-ckpt VRAM form (level
  compiled, checkpoint outside) **165.0 ms = 3.56× at 2.92 GB alloc /
  3.65 GB reserved**; the actual `--gated-ckpt` trainer path
  (checkpoint inside the fullgraph) **149.3 ms = 3.22× at 7.15 GB
  alloc / 7.88 GB reserved** — same inside-fullgraph ckpt pattern as
  K1's lane (f). **Fleet manifest `vram_mb`**: ~15600 (plain, §A1's
  "near-exclusive on 24 GB" confirmed: 14.9 + 5.9 co-resident is
  marginal) or ~8100 (`--gated-ckpt`, co-schedulable) plus margin.
- **`--require-compile`** (O12): FORCED ON for every `--gated` arm
  exactly as for `--erase` arms — the pre_launch_obligations row 2
  wording ("delta/gated") is now fully discharged; with this package
  the restated row 1's B3 clause ("only admissible production form is
  the bench_gla.py recurrence") has its landed owner. `--gated`
  requires `--model bdh` and `--compile`; `--gated-ckpt` and a
  non-default `--gated-bias` require `--gated`; `--gated` ×
  `--erase` is refused.
- **Checkpoint compatibility**: pre-K2 checkpoints ARE gated=False
  models; `CFG_COMPAT_DEFAULTS` extends with
  gated/gated_ckpt/gated_bias (tested in `test_full_resume`).
  gated/gated_ckpt/gated_bias live in the saved cfg, so any
  resume-time mismatch (including a chunk-halving remedy, §2) is
  caught by the standing assert.

---
Amendments (append-only) below this line.
