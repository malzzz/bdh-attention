# rev_ops — adversarial referee report on P8_DESIGN v1

**Lens**: implementation feasibility, run-budget arithmetic, operational risk.
**Referee**: ops/velocity. **Date**: 2026-08-15. **Target**: `P8_DESIGN.md` v1
(commit 36c84d3), against `p7/modeling.py`, `p7/train.py`, `p7/data.py`,
`P7_RESULTS.md` §R5.

All numbers below are measured on this machine (RTX 4090, 23.55 GiB usable,
torch 2.13.0+cu126, triton 3.7.1, venv `/data/repos/bdh-poc/.venv`) or computed
from the committed P7 logs. Benchmark script:
`/tmp/claude-1000/-data-repos-bdh-attention/aa599943-f07d-4f55-95a2-c725f8173e49/scratchpad/bench_delta.py`.

---

## 0. Summary of the referee's position

The design's *velocity* arithmetic is better than I expected and its central
engineering assumption about B1 ("2–4× slower until benchmarked") is **correct** —
I benchmarked it, it is 2.56×. The `fla` dependency is unnecessary. Those are
findings in the design's favour and I record them first (§1) so the rest is read
in proportion.

What the design gets wrong is not the cost of a run; it is (a) a **numerical
impossibility in the B1 arm as parameterized**, (b) a **data-pipeline defect that
makes the PAR row of the unlock matrix unfalsifiable**, (c) a **stopping rule
that is blind to the capability being tested**, and (d) a systematic omission of
**implementation days** and **warm-extension incidence** from a budget that
otherwise only counts GPU-hours. The GPU is not the scarce resource in Phase 8.
Engineer-days are, by roughly an order of magnitude, and the design does not
count them at all.

---

## 1. What benchmarks out fine (recorded so the negatives are calibrated)

**The B1 "2–4× slower" assumption is right.** I implemented a chunked delta-rule
level in the WY/UT form at BDH's shapes (B=16, T=512, D=256, nh=8, N=1024, 6
levels, fwd+bwd, bf16 autocast) and timed it against `_level_fast`:

| path | ms/step | it/s | peak VRAM |
|---|---|---|---|
| `_level_fast`, eager | 120.1 | 8.3 | 6.56 GB |
| `_level_fast`, **compiled** (production) | **45.6** | **21.9** | **5.87 GB** |
| delta chunked C=64, eager | 420.3 | 2.4 | 20.86 GB |
| delta chunked C=128, eager | 346.8 | 2.9 | 17.70 GB |
| delta chunked C=128, **compiled** | **116.6** | **8.6** | **11.28 GB** |

Compiled-vs-compiled, the honest production ratio is **2.56×**, inside the
design's stated band. (Note C=32 OOMs eager; C=128 is both faster *and* smaller
than C=64 — fewer state materializations.)

**`torch.compile` survives the scan.** `torch._dynamo.explain` on the chunked
delta level reports **0 graph breaks, 1 graph, 104 ops**: the chunk loop unrolls
and `torch.linalg.solve_triangular` traces cleanly. Compile is worth 3.0× on this
path (346.8 → 116.6 ms), so it is not optional — but it works.

**`fla` is neither installed nor needed.** It is not in `requirements.txt` and not
in the venv. Adopting it would mean reconciling its packing/varlen conventions,
its L2-normalized-key assumption, and its head-dim tiling with this repo's
episode structure, RoPE-on-codes, denom/raw variants, and the `test_harness.py`
equivalence discipline — and its kernels are tuned for head states of
64×64…128×128, whereas BDH's per-head state is **N×D = 1024×256 = 262,144
elements, 16–64× larger than the regime fla is tuned for**. The ~60-line pure
torch implementation I benchmarked already hits the target speed. **Recommend:
do not adopt fla.** Estimated cost of the pure-torch path: 2 days for the kernel
itself (see O1 and O6 for what makes it 4–6).

**The §9 solo velocity table is accurate.** My compiled baseline (21.9 it/s at
B=16) brackets the quoted 16.5–19.5 it/s once cross-entropy and gate evals are
added. The mult-128 figure (3.9 it/s) matches `bdh128d_f3_s0.jsonl` exactly
(23999 it / 6191 s = 3.88).

---

## 2. Findings

### O1 — BLOCKER — The delta rule is numerically impossible at BDH's key scale as B1 is parameterized

The design specifies `S ← S + β_t (v_t − S k_t) k_tᵀ` with `β_t = σ(w·x_t) ∈
(0,1)` (B1a) and `∈ (0,2)` (B1b, "the negative-eigenvalue regime"). The
transition along `k_t` has eigenvalue `1 − β_t‖k_t‖²`. Contraction requires
`β_t < 2/‖k_t‖²`. **That inequality is stated for unit-norm keys.** DeltaNet
enforces it by L2-normalizing `k`; BDH does not normalize anything — its keys are
`rope(relu(x @ encoder))`, unnormalized, non-negative before rotation.

Measured on the trained checkpoint `ckpt_bdh32d_f3_s0x.pt` over held-out K=4
episodes, per level:

| level | median ‖k‖² | p90 | max | stability bound 2/median‖k‖² | nnz frac |
|---|---|---|---|---|---|
| 0 | 690.9 | 1700 | 12271 | **0.0029** | 0.288 |
| 1 | 790.9 | 3558 | 10113 | **0.0025** | 0.162 |
| 2 | 730.1 | 2189 | 11063 | **0.0027** | 0.185 |
| 3 | 687.7 | 2722 | 11154 | **0.0029** | 0.161 |
| 4 | 673.9 | 2049 | 12028 | **0.0030** | 0.189 |
| 5 | 673.8 | 2437 | 8588 | **0.0030** | 0.181 |

The admissible β is ~0.003. The design's range is 0–2, i.e. **2–3 orders of
magnitude outside it**. At β=0.5 and the median ‖k‖²=691 the eigenvalue along `k`
is **−344**: every write multiplies the state component along its own key by
−344. Over 512 tokens this does not "erase", it detonates. The two parentheticals
in the unlock matrix — "β<1 cannot flip sign" and "β∈(0,2) negative eigenvalues" —
are therefore both false for this architecture, and B1a/B1b are not the two
distinct regimes the matrix claims: at BDH's key scale *both* are in the
same divergent regime.

A second face of the same problem: the chunked form requires inverting
`I + tril(diag(β) K Kᵀ, −1)`. With non-negative pre-rotation codes, key inner
products are systematically positive and O(10²–10³), so the strictly-lower part
has entries O(β·10²) and its inverse grows like `(βκ)^C` across a chunk of C=64–128.
This overflows bf16 regardless of the eigenvalue question. (My benchmark ran only
because I inserted L2 normalization to keep it finite — the timing is valid, the
arm as written is not.)

**Fix and cost.** Three options, in order of my preference:

1. **Reparameterize β to the scale-free form**: `β_t = s_t · 2/‖k_t‖²` with
   `s_t = σ(w·x_t) ∈ (0,1)` (B1a) or `∈ (0,2)`… no — cleanly: `β_t‖k_t‖² = 2·σ(w·x_t)`
   for B1b, `= σ(w·x_t)` for B1a. This preserves the *intended semantics*
   (fraction-of-erase) exactly, keeps the un-normalized key geometry that T-A2's
   mass-war ledger and 8A.1 depend on, and needs no second mutation. **0.5 day
   on top of the kernel.** This is the recommendation.
2. L2-normalize keys as DeltaNet does. **Rejected as the default**: it is a second
   architectural mutation confounded with the erase, it deletes the write-mass
   channel that the entire T-A2 ledger theorem, the 8A.1 mass-war eval, and the
   `denom` normalization are about, and it silently changes what B1-vs-B0 means.
   If it is used at all it must be its own arm (B1n) with B0+norm as its control.
3. Clamp β to a measured safe constant. Cheapest, but makes the "input-dependent
   transition" claim vacuous — the gate would barely move.

Whichever is chosen, **the choice must be pre-registered before launch**, because
it determines whether B1's result speaks about erase or about normalization.
Additionally: the design should state the conditioning guard (chunk-wise, assert
`max β‖k‖² < 2 − δ`) as a run-time invariant, not a hope.

---

### O2 — BLOCKER — The PAR battery cannot falsify anything: 80% of k=64 episodes are mislabeled by the packing pipeline

`Streamer.batch` packs episodes into one contiguous token stream and cuts
fixed 512-token windows (`s = b*T`, no episode alignment), and training runs
stateless per window (`need_state=False`, `pos0=0`). An episode whose loss-bearing
answer token lands in a different window from its start is trained with its
context amputated. Measured incidence over 4000 sampled F3 episodes (median
length 204, p90 342, max 460):

| battery | answer separated from episode start by a window boundary |
|---|---|
| REC (F3, as in P7) | **41.5%** |
| U (4 rebinds, +~60 tok) | **54.0%** |
| PAR (k=64, +~200 tok) | **79.9%** |

For REC this is survivable and P7 survived it: an amputated recall episode has no
recoverable answer, so the model learns to emit the marginal and the gradient is
noise. **For PAR it is not noise, it is systematic label corruption** — the parity
of a truncated marker chain differs from the labeled parity of the full chain
essentially half the time, so ~40% of PAR targets are actively wrong. No
architecture can exceed ~0.6 EM on such a stream. The pre-registered PAR pass bar
is EM ≥ 0.9 at k=64, and B1b's predicted "pass" is the single row that
distinguishes B1b from B1a in the whole matrix. **As designed, that row is
untestable, and its failure would be misread as evidence about negative
eigenvalues.**

**Fix and cost.** Cheapest correct fix: track episode start offsets in
`Streamer._refill` and zero the loss mask for any answer token whose episode
start precedes the window start (~15 lines in `p7/data.py`). Better for PAR/U:
episode-aligned batching (one episode per row, right-padded — the gate already
proves right-padding is exact under strict causality). **1 day.** Note the
consequence to pre-register: this changes the REC training distribution, so B0
under the fix is no longer distribution-identical to the P7 runs and the §4
"P7 runs reused where convention-identical" clause dies (see O4).

---

### O3 — BLOCKER — The stopping rule and the extension-eligibility rule are blind to the capability under test

`train.py::clean_gate` is hard-wired to `eval_episodes(seed+K, K, n,
pool="heldout")` — the F3 *recall* episode, nothing else. Everything downstream
keys off it:

- train-to-criterion: `consec += 1 if g4 >= 0.9`, two consecutive → +2k → stop;
- the §2.1 single step-accounting convention ("criterion-met step");
- §6d warm-extension eligibility ("final gate_k4 > 0.3 and rising");
- B4's adaptive ramp ("advances on gate_k4 ≥ 0.5").

§4 trains U jointly with REC in a fixed mixture. A B0 run that nails REC will hit
`gate_k4 ≥ 0.9` twice, consolidate for 2k steps, and **stop — with U untrained and
unmeasured**. The unlock matrix's central comparison (does B1a pass U where B0
fails?) would then be adjudicated by a stopping rule that never looked at U, and
worse, the arms would receive *systematically different* training budgets
correlated with the very quantity being compared. This is a confound of the same
family as the Phase 1–6 "class placement vs acquisition" confound that §0 exists
to prevent.

**Fix and cost.** Add `gate_u`, `gate_ff`, `gate_par` alongside `gate_k1/k4`;
make the criterion a pre-registered **conjunction** over the batteries present in
the run's mixture, and make extension eligibility likewise. Report all gates in
the jsonl regardless of which gate the criterion uses. **2 days**, and it must
land before any 8B run. Also note the gate cost: three extra gate families at
`--gate-every 500` roughly triples eval overhead (currently ~12% of wall clock,
inferred from `bdh32d_f3_s2` at 51.6 ms/step overall vs my 45.6 ms/step compiled
train step) — budget ~1.25× rather than 1.12× on gated runs.

---

### O4 — MAJOR — The §9 run count is ambiguous by 18 runs, and three of its assumed savings do not exist

Reconstructing from §4 as written:

- Arms: B0, B1a, B1b, B2, B3, B4 = 6 (+B5 optional).
- "3 seeds per claim-bearing arm"; PAR is "separate runs … 2 seeds per arm".

**Reading A** (REC+U+FF are one joint mixture run): 6×3 = 18, plus PAR 6×2 = 12 →
**30**; with B5 (3+2) → **35**. This matches "~30–36".
**Reading B** (FF is its own run family — §4 says FF is "trained as a U variant",
which reads as a separate variant, not a third component of one mixture):
+6×3 = **48**, or 53 with B5.

The document does not disambiguate, and the difference is 60% of the block.
**Fix: state the mixture composition explicitly (which task families share one
run, at what proportions). 0 days, but it must be decided pre-launch.**

Three claimed or implied savings that are not real:

1. **"P7 runs reused where convention-identical"** (B0 row). P7's B0-equivalents
   were trained on REC only. The unlock matrix compares B0 against B1a *on U and
   FF*. A REC-only checkpoint cannot populate those cells. B0 needs its full 3
   seeds on the joint mixture; under O2's fix it needs them regardless. **+0 runs
   vs Reading A's count, but the implied saving is fictitious.**
2. **B4's U/FF/PAR rows.** B4 is a recipe mutation whose entire claim is about
   cold-acquisition rate on REC; its matrix rows for U/FF/PAR all predict "as B0",
   i.e. 5 runs spent confirming a null. **Recommend: run B4 on REC only. −5 runs.**
3. **B4 is underpowered where it does have a claim.** Its bar is "≥3/4 cold vs
   P7's 1/4" (P7_RESULTS line 271; note line 305 of the same file says "1-of-3
   cold" — the design should cite one). Exact binomial, one-sided, H0 p=0.25:

   | seeds | successes needed for p<0.05 | power at true p=0.75 |
   |---|---|---|
   | 3 | 3 | **0.42** |
   | 4 | 4 | 0.32 |
   | 6 | 4 | 0.83 |
   | 8 | 5 | 0.89 |
   | 10 | 6 | 0.92 |

   At 3 seeds the design has a **42% chance of detecting its own effect even if it
   is exactly as large as predicted**. B4 runs are the cheapest in the phase
   (~0.30 GPU-h). **Recommend 8 seeds. +5 runs, +1.5 GPU-h.** Net with (2):
   roughly neutral on count, large gain in inferential value.

Related, for the same reason: the arm-vs-arm unlock claims at 3 seeds are a
3-vs-0 comparison, Fisher exact p = 0.05 — exactly at the line, with no margin
for one flaky seed. Any single censored seed destroys the claim. This is an
argument for making the *seed* budget generous precisely because runs are cheap.

---

### O5 — MAJOR — Warm-extension incidence is omitted from the budget; per-run wall clock in §9 is ~2× optimistic

**Extensions.** §9 counts base runs only. Measured from the P7 logs, among the
BDH rope F3 runs: `bdh32d_f3_s0` (censored @24k, k4 .78), `bdh32d_f3_s2`
(censored, k4 .34), `bdh128d_f3_s0` (censored, k4 .31, extension still pending)
required extensions; `bdh32d_f3_s1`, `bdh32r_f3_s0`, `bdh32r_f3_s1` hit criterion
cold. That is **50% extension incidence**, and P7_RESULTS records the extensions
themselves at **+10.5k and +16.5k steps on a 24k base (44–69%)**. Expected cost
per claim-bearing arm is therefore ≈ 24k + 0.5×13.5k = **33k steps, +38% over the
naive count** — and the U/FF/PAR families are *harder* than REC, so 50% is a floor,
not an estimate.

**Per-run wall clock.** §9's table gives mult-32 F3 as 16.5–19.5 it/s / 20–25 min.
Measured across all ten real mult-32 F3 runs (it/dt from the committed jsonl):

```
bdh32d_f3_s0   9.49   bdh32d_f3_s0x  9.39   bdh32d_f3_s1   9.08
bdh32d_f3_s2  19.37   bdh32d_f3_s2x 20.75   bdh32r_f3_s0  16.46
bdh32r_f3_s1   9.79   norope_s0      8.75   norope_s1     11.66   norope_s1x  9.80
```

**Median 9.8 it/s; only 2 of 10 runs are in the quoted band.** The quoted figure
is solo throughput; the actual queue discipline (`run_queue_local.sh`:
`wait_mem 7000` then launch) deliberately co-schedules 2–3 jobs on the 4090, which
preserves *aggregate* throughput (~20 it/s) but doubles *per-run* wall clock to
28–42 min. So §9's GPU-hour arithmetic is roughly sound and its wall-clock column
is not. This matters specifically for preemptible cloud instances, where the
planning unit is the preemption window, not the GPU-hour — a 42-minute run has
about twice the preemption exposure of a 21-minute one.

**Revised 8B budget** (compiled 2.56× for delta arms; Reading A run count;
including extensions):

| block | runs | GPU-h |
|---|---|---|
| B0/B2/B3/B4 × 3 seeds, joint REC+U+FF | 12 | 3.6 |
| B1a/B1b × 3 seeds | 6 | 4.7 |
| PAR, 6 arms × 2 seeds | 12 | 5.5 |
| subtotal | 30 | 13.8 |
| + warm extensions @ 50% × 0.75 length | — | +5.2 |
| + B5 optional | 5 | +3.9 |
| + task-gate overhead (O3) | — | +2.5 |
| **total 8B** | **30–35** | **~25 GPU-h** |

So **§9's 15–25 GPU-h lands at the top of its own range rather than being wrong** —
a fair verdict. The budget failure is not GPU-hours (§6 below); it is days.

---

### O6 — MAJOR — Every state mutation must be implemented twice, and the design budgets it once

`p7/modeling.py` carries two independent attention implementations: the
single-chunk `_level_fast`/`_forward_fast` (training and gates) and the stateful
`attend`/`_level` with explicit `S`/`z` carry (everything else). P7_RESULTS §R5
is explicit: *"Eval instruments run the original code path unchanged."* Confirmed
by inspection — `battery.py`, `capacity.py`, `surgery.py`, `ledger.py` all call
`model(..., state=st, write=False, pos0=…)`, i.e. `_forward_stateful`.

Therefore B1a, B1b, and B3 each need **two** implementations plus a new
equivalence test in `test_harness.py` (the repo's own standing discipline:
fast≡stateful ≤1e-6 fp32, both norms, plus the split-state read identity at
`pos0`). For the delta rule the stateful path is the easier one (it is a genuine
recurrence) but the **split-read identity is the hard part**: `test_identity`
asserts that a state carried across a split equals a single forward — under a
non-linear state transition this still holds mathematically but the chunked WY
form and the sequential form must be made to agree to 1e-6, which is the actual
engineering.

Unbudgeted in §9. **Cost: +2 days on B1, +1 day on B3**, and it is not optional
unless 8B checkpoints are excluded from every eval instrument the phase depends
on.

---

### O7 — MAJOR — B1 invalidates the ledger instruments, the anti-write probe, and the §7 capstone — on the arm most likely to win

`ledger.py::run_with_ledger` and `surgery.py::build_state` reconstruct a state by
**summing selected per-token rank-1 writes**. That is valid only because
`S = Σ_s k_s v_sᵀ`. Under the delta rule `S` is a product of `(I − β k kᵀ)`
factors interleaved with writes; the sum decomposition is simply false, and with
it go: exact deletion, transplant, channel-split, the M-sweep capacity
instrument's state construction, and §7's capstone demo ("no softmax-attention
model has cleanly editable working memory; this family does").

§4 nonetheless says *"The anti-write probe runs on every U-trained checkpoint:
does the trained update mechanism out-mass, anti-write, or (B1/B3) erase?"* — and
calls it "the single most mechanistically interesting readout of the sub-phase".
**The instrument that probe needs does not exist for B1.**

B3 is fine: `S_t = Σ_s (Π_{u=s+1..t} γ_u) k_s v_sᵀ` is still a weighted sum of
rank-1 writes, so ledger/surgery survive with a per-write decay-weight
bookkeeping change (~0.5 day).

There is also a strategic tension the design should state explicitly: **if B1
wins, the phase has selected the one architecture that destroys its own capstone
pitch.** That is a legitimate outcome, but §7 currently reads as though the
capstone is independent of the 8B verdict, and it is not.

**Fix and cost.** Either (a) build a delta-compatible mechanism probe — track the
per-write erase mass `β_t (S_{t-1}ᵀ k_t)` as a first-class logged quantity during
a stateful eval pass, which is the natural delta analogue of the anti-write
readout (**2–3 days**); or (b) pre-register that the anti-write probe is a
B0/B2/B3-only instrument and say what replaces it for B1. Do not leave it implied.

---

### O8 — MAJOR — The promised resume fix is under-specified, and the existing `--resume` silently accepts config mismatch

§2.4 promises "periodic full-resume checkpoints (model + optimizer + scheduler +
streamer stage)". That list is incomplete in ways that break the phase's own
accounting conventions:

- **Streamer RNG state.** `Streamer` holds a `random.Random` plus `buf_ids`/
  `buf_mask`. Saving only the "stage" (`gap_hi`, `long_tail`) resumes onto a
  *different data stream*. `random.Random.getstate()` is picklable; save it and
  the buffers.
- **Criterion state.** `consec` and `stop_at` live only in `main()`'s locals. A
  preemption immediately after `"criterion met at N; consolidating to N+2000"`
  loses the criterion; the run then trains to the 24k cap and is recorded as
  censored. That directly corrupts §2.1's "single step-accounting convention",
  which is the phase's headline metric.
- **`t0`.** `dt` in the jsonl is `time.time() - t0`; across a resume it becomes
  meaningless, and `dt` is exactly what §R5's velocity numbers are computed from.
  Store cumulative elapsed seconds, not a wall-clock origin.
- **Two incompatible resume semantics.** `--resume` today is the §6d *warm
  extension* (fresh cosine, `it=0`, deliberately). Mid-run preemption resume needs
  the opposite. Collapsing both onto one flag is precisely the shape of the
  phantom-twin class of bug already memorialized in this repo. **Use two flags:
  `--resume-warm` (existing semantics) and `--resume-full` (exact continue), and
  make them mutually exclusive.**

Separately, and independently of the new feature — **a live silent-corruption
hazard**. `--resume` loads only `prev["model"]` and never consults the `cfg` it
saved. Because `norm`, `rope`, and `n_layer` change no parameter shape (levels are
weight-shared; `freqs` is a non-persistent buffer), I verified directly:

```
same keys: True | same shapes: True
load 6-layer/denom/rope ckpt into 12-layer/raw/norope model: SUCCEEDED SILENTLY
```

This is the same family as the two failures P7 already paid for (the n2 trainer
recording n_layer=12 while running 6; the seed-1 depth trap). Phase 8 multiplies
`--resume` usage by design. **Fix: assert `prev["cfg"] == asdict(cfg)` on resume,
with an explicit `--allow-cfg-change` escape hatch that logs the diff. 15 minutes.
Highest value-per-minute item in this report.**

One more, undocumented: **on warm extension the F3 curriculum restarts at gap 0**
(`if it < 2000: set_stage(0, False)` keyed on the reset `it`), so every extension
replays the full easy→hard ramp for its first 10k steps. That may well be *why*
extensions rescue censored runs — but it is un-pre-registered, it means "warm
extension" is really "warm restart with curriculum replay", and its interaction
with B4's adaptive curriculum (does a resumed adaptive run restore its achieved
stage or restart at stage 0?) is undefined. **Decide and pre-register. 0.5 day.**

**Total fix cost for O8: 2–3 days.**

---

### O9 — MAJOR — Checkpoint and log collisions will corrupt results under N workers; one file is already corrupt

- `ckpt_path = outdir/ckpt_{tag}.pt`, a **single path overwritten in place** by a
  non-atomic `torch.save`. A preemption during the save destroys the only
  checkpoint and the whole run. **Fix: save to `.tmp` + `os.replace`, keep a
  rolling last-2.**
- The jsonl is opened `"a"` — append, never truncated, no run-instance identity.
  Two workers on the same tag (a coordinator retry after a preemption it
  mis-declared dead) interleave records into one file. **This has already
  happened in P7**: `results/p7/bdh32dnorope_f3_s1x.jsonl` has **51 rows / 49
  unique `it` values and a non-monotonic `it` sequence**. Every downstream
  "criterion-met step" and it/s computation reads these files.
- Merging from N cloud workers by rsync has no collision discipline at all.

**Fix and cost.** Write `{tag}.{host}.{run_uuid}.jsonl`; dedup at analysis time on
`(tag, instance, it)` with an explicit last-writer rule; make `rsync` target a
per-worker subdirectory and merge as a separate committed step. **1 day**, plus
0.5 day to write the dedup/merge utility that also repairs the existing file.

Also: crash forensics support the urgency. `bdh128d_f3_s0_crashA` lost 6500 steps
(1084 s) and `bdh32r_f3_s1_crashA` lost 9500 steps (866 s) — 2 crashes in 21 runs,
~10% incidence, averaging a third of a run each. And `save()` fires only at
`it % 4000 == 0`, so even *with* the checkpoint, the 128d crash at 6500 lost 2500
steps. At mult-128's 3.9 it/s that is 11 minutes; on a preemptible instance
4000 steps is the wrong granularity. **Recommend checkpoint every 1000 steps
(cost: `torch.save` of 25 MB / 100 MB, negligible).**

---

### O10 — MAJOR — B3's decay fold is mathematically correct but numerically wrong in bf16, worst exactly where the arm's claim lives

The design says input-gated decay is "foldable as a causal decay mask via
log-space cumsum (GLA-style)". **The fold is correct**: with `S_t = γ_t S_{t-1} +
k_t v_tᵀ` and `c_t = Σ_{u≤t} log γ_u`, the survival factor from write `s` to read
`t` is `Π_{u=s+1..t} γ_u = exp(c_t − c_s)`, so `scores *= exp(c_t − c_s)` under the
existing strictly-causal mask is exactly right. It also composes correctly with
`denom`, *provided* the decay is applied to `scores` **before** `scores.sum(-1)` —
the existing line `out = out / (scores.sum(-1, keepdim=True) + cfg.eps)` then
normalizes by the matching decayed mass automatically. The design should say this;
it is the kind of ordering that gets silently wrong.

The problem is dtype. The trainer wraps everything in
`torch.amp.autocast(bfloat16)`, so a naively written cumsum is bf16, and `c_t`
grows without bound over T=512. Measured relative error on the decay factor
(fp64 reference, factors > 1e-6 only):

| mean γ | half-life | c_512 | **max rel. error, bf16 cumsum** | fp32 cumsum |
|---|---|---|---|---|
| 0.99 | 69 tok | −5.6 | **3.3%** | 0.0000% |
| 0.95 | 13.5 tok | −29.6 | **6.3%** | 0.0002% |
| 0.90 | 6.6 tok | −58.5 | **16.8%** | 0.0003% |
| 0.70 | 1.9 tok | −201.4 | **139%** | — |

bf16 carries 8 mantissa bits, so at |c| ≈ 200 the ulp is ~1 and the *difference*
`c_t − c_s` is quantized to integers — the gate stops being a gate. The failure is
worst in the strong-decay regime, which is precisely the regime B3 exists to
probe (it is the arm's proposed route to reset-on-command, and its predicted
signature is "collateral forgetting"). A bf16 implementation would produce
exactly that signature as an artifact.

**Fix and cost.** Force the log-sigmoid and cumsum to fp32
(`with torch.autocast(enabled=False)`), and additionally rebase per chunk
(subtract the chunk-start `c`) as GLA does, so the exponent argument stays small.
**0.5 day**, but it must be pre-registered, and the equivalence test must cover it
(compare against an fp64 sequential reference at γ ≈ 0.9 and 0.7).

Two unspecified items in B3 while we are here: (i) is the gate parameter `u`
shared across levels? BDH shares `encoder`/`decoder` across all levels, so the
default must be "shared" or the arm quietly also becomes an un-tying mutation.
(ii) `cfg.eps = 1e-3` was calibrated for an undecayed denominator of ~1e4–1e5
(sum of ~T positive terms of magnitude ~700); under heavy decay the effective
window shrinks to a handful of tokens and the denominator falls to ~1e3 — still
far above eps, so this is safe, but state it rather than discover it.

---

### O11 — MAJOR — VocabV4 forks the held-out grid and the checkpoint format; the design does not say who uses which

8C.2 requires VocabV4 ("nonces usable as keys, so A→B, B→C chains are
grammatical"). Consequences the design does not address:

- `held_out(key, val)` is `crc32(f"{key}|{val}") % 10 == 0`. Changing which tokens
  can be keys **changes the held-out pairing grid**, so V3 and V4 clean-EM numbers
  are not on the same measurement axis.
- `V.size` changes → `embed`/`lm_head` shapes change → **no checkpoint is
  resumable or comparable across the boundary**, including P7's.
- `p7/data.py`'s own docstring already carries this scar: *"New checkpoints only;
  never mix with n2 vocab checkpoints."*

If 8B runs on V3 and 8C runs on V4, the two sub-phases produce mutually
incomparable artifacts, and 8C.1's variable-R arm cannot be compared to the R4
depth dome measured on V3 checkpoints.

**Fix and cost.** Decide one of: (a) all of Phase 8 on V4 (cleanest; costs a fresh
B0 baseline and forfeits every P7 comparison), or (b) V3 everywhere except 8C.2,
with an explicit compatibility matrix in §2 stating which claims cross the
boundary and which do not. Either way, **build V4 as a superset that preserves V3
token ids** so that at minimum the embedding rows are alignable. **1–2 days.**

---

### O12 — MAJOR — The VRAM gate constants are calibrated for a workload Phase 8 replaces

`run_queue_local.sh` / `run_queue_ext.sh` / `watch_extend.sh` gate on
`nvidia-smi` free memory against hard-coded constants (7000 MiB for mult-32,
18500 for mult-128). Measured peaks: baseline mult-32 **5.87 GB**, delta C=128
**11.28 GB** (and 17.7–20.9 GB uncompiled — if `torch.compile` ever falls back to
eager, which `train.py` explicitly allows via its `except` clause, a delta run
*doubles* its footprint mid-queue). A `wait_mem 7000` gate will cheerfully launch
a third job into an OOM, and two delta runs (22.6 GB) do not co-reside on a 24 GB
card at all.

This also breaks the co-scheduling on which §9's aggregate throughput implicitly
depends (O5): **delta runs are effectively exclusive**, so their wall clock is
their GPU time, not half of it.

The deeper issue: `train.py` has no `torch.compile` success/failure signal in its
telemetry beyond a print. Given the memory cliff, a silent eager fallback is now
a run-killing event.

**Fix and cost.** (a) Have each run *declare* its VRAM requirement (a `--vram-mb`
arg written into the jsonl header) and gate on that, not a constant. (b) Make
compile failure **fatal** for delta/gated arms (`--require-compile`), or at minimum
log it as a first-class field. (c) Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
for the delta arms — my C=32 eager OOM was a fragmentation failure at 130 MiB with
109 MiB free. **0.5 day.**

---

### O13 — MINOR — B2's parameter delta is 32% of the model, and "param-matched B0" is not a free knob

§4 describes B2's cost as "param count rises ~n·d". Measured at mult-32: total
**6.585M** params (`encoder`/`encoder_v`/`decoder` at 2.097M each, embed+head
0.294M). An untied `E_k` adds a fourth 2.097M tensor: **+31.8% of the model**,
+33% of non-embedding parameters. That is not a footnote; it is a third arm's
worth of capacity.

"Param-matched B0" requires widening B0 until it matches. The only knob is `mult`
(`N = mult·D/nh`): mult=42 → N=1344 → 8.55M vs B2's 8.68M; mult=43 → N=1376 →
8.75M. So it is achievable (both N even, as RoPE's pair-quantized `get_freqs`
requires) — but **changing N changes the capacity M\* measurement**, which is one
of the batteries B2 is scored on, so the param-matched control is confounded on a
different axis than the raw control. And it is **an uncounted extra arm: +3 runs,
+0.9 GPU-h**.

**Fix**: name the param-matched arm explicitly (B2m, mult=42), add it to the run
count, and pre-register that M\* comparisons use the raw control while
steps-to-criterion comparisons use the param-matched one.

---

### O14 — MINOR — A `--gate-every` that does not divide 4000 silently disables all mid-run checkpointing

`save(it)` is nested inside the gate branch:

```python
if it % args.gate_every == 0 or it == args.cap - 1 or (stop_at is not None and it >= stop_at):
    ...
    if it % 4000 == 0:
        save(it)
```

With the default 500 this works by coincidence. Set `--gate-every 300` (entirely
plausible for the shorter B4 runs or for a denser adaptive ramp) and **no
checkpoint is ever written** until the final `save(it)` — on a preemptible
instance, that is total loss. **Fix: hoist the checkpoint out of the gate branch
and key it on its own `--ckpt-every`. 15 minutes.**

---

### O15 — MINOR — 8C's "weight-shared, so free" is false for compute, and variable-L multiplies compile graphs

- **Compute.** `L ~ U{4..10}` has mean 7 against a trained depth of 6, so per-step
  cost is 1.17×, not free. (§9's "~1.5× per-step cost" for 8C is therefore
  conservative — the 6 GPU-h estimate holds.)
- **Compile.** `_forward_fast` loops `for _ in range(L)` with `L` a Python int, so
  **each distinct L is a separate compiled graph**. Seven values fits under the
  default `torch._dynamo.config.cache_size_limit = 8` — barely, with zero margin —
  and 8C.2's eval sweep to L=14 blows straight past it into recompile thrash.
  Compile time is also multiplied sevenfold at startup.
- **Fix**: raise `cache_size_limit` explicitly, and confirm the eval sweep runs on
  the uncompiled model (it does today — `battery.py::depth_sweep` calls the raw
  `model`, and `clean_gate` is likewise passed `model` not `fwd_model`; keep it
  that way and say so). **0.25 day.**

---

### O16 — MINOR — 8A's "< 1 GPU-day" is true and misleading; 8A is ~4 engineer-days on the critical path

The GPU claim is right — 8A is eval-only over a few hundred episodes. But 8A is
gate G1 for the entire phase, and its cost is code, not compute:

- 8A.1 mass-war: **a new episode generator** (bind A→B with w template writes, then
  A→C with w′, ratio sweep, positional control). New `data.py` surface, not analysis.
- 8A.2 self-match dilution: **a second new generator** (m bare key mentions vs
  matched filler).
- 8A.3 level-resolved ablation: closest to existing — `surgery.py::build_state`
  already takes `only_level=` and `remove=`. ~1 day.
- 8A.4 ghost-lag scan: new analysis (kernel K(Δ) over Δ≤460 + phase-shuffled null).
  `capacity.py::derotate` and `code_geometry` supply the machinery.
- 8A.5 spectral placement: new band-decomposition analysis against retention
  horizon.

**~3–4 engineer-days**, and nothing in 8B can be interpreted at full weight until
it lands. Say so in §9 so it is scheduled rather than assumed.

---

### O17 — MINOR — B4's adaptive rule is not measurable with the gate it names

B4 advances the ramp on "gate_k4 ≥ 0.5 **at current stage**". But `clean_gate`
calls `eval_episodes(seed+K, K, n, pool="heldout")`, which takes the module
defaults `gap_hi=8, long_tail=True` — **the gate always evaluates at the hardest
stage**, never at the current one. As written, B4's trigger cannot fire as
described (early in training the model is at stage 0 but graded at stage 8, so the
ramp stalls).

Two further specification gaps: the gate is n=64, so its binomial standard error
at p=0.5 is **0.0625** — a bare threshold crossing will oscillate; and the gate
fires only every 500 steps, so the 8-stage ramp has a hard floor of 4000 steps
(vs F3's 10000 — a large, unremarked change to the recipe being compared).

**Fix**: add a `gap_hi` parameter to `clean_gate`/`eval_episodes` plumbing, grade
at the current stage, require 2 consecutive crossings (hysteresis), and
pre-register the resulting minimum ramp length. **1 day** (folds into O3's gate work).

---

## 3. Total implementation surface

§9 budgets GPU-hours and is roughly right about them (~25 for 8B, ~6 for 8C, ~3
for 8D.1, <1 for 8A). It budgets **zero engineer-days**, which is the resource
that actually gates this phase:

| item | days |
|---|---|
| Delta kernel: fast + stateful + β reparameterization (O1) + equivalence tests (O6) | 4–6 |
| Gated decay B3: fast + stateful + fp32 cumsum (O10) + tests | 2–3 |
| Untied Q/K (B2) + param-matched arm (O13) | 0.5 |
| U/FF/PAR generators + curriculum clauses + episode-straddle fix (O2) | 4–5 |
| Task-specific gates + criterion/eligibility generalization (O3, O17) | 2–3 |
| Full-resume + atomic save + cfg assert + run-instance logging (O8, O9, O14) | 2–3 |
| VocabV4 + compatibility matrix (O11) | 1–2 |
| 8A instruments: 2 generators + 3 analyses (O16) | 3–4 |
| Delta-compatible mechanism/anti-write probe (O7) | 2–3 |
| Expressibility certificates on the bdh-investigation mirror, extended with two mutations (§0, §4) | 5–8 |
| Cloud queue / worker leases / rsync merge (O9, O12) | 2–3 |
| **Total** | **28–41 days** |

Roughly **6–8 weeks of solo engineering** against ~35 GPU-hours of compute. The
single largest line is the expressibility-certificate harness — hand-constructing
U and FF solutions in *two mutated architectures* on a collaborator's codebase,
which §0 makes a precondition for every 8B unlock claim and §9 does not mention
at all. If the phase is time-boxed, that is the item to descope first (run 8B
without certificates and accept that failed unlocks are uninterpretable), or to
negotiate as genuine parallel work with the bdh-investigation side.

**Recommended sequencing given the above**: land O8's `cfg` assert and O14 today
(30 minutes, prevents the recurring silent-corruption class); then O2 + O3 (the
two blockers that would invalidate results already collected); then O1's
reparameterization decision, since it determines what B1 means; then the kernels.
8A can proceed in parallel on existing checkpoints throughout, since it touches
none of this.

---

## 4. Ops risks not covered above

**Preemptible-instance sizing.** With per-run wall clock at 28–42 min for mult-32
(O5) and ~2× that for delta arms once exclusivity is forced (O12), a run spans
multiple typical preemption windows. Combined with a 4000-step checkpoint
interval (O9), expected loss per preemption is ~15–20% of a run. At 1000-step
checkpoints and working full-resume it drops to ~4%. **The resume work pays for
itself at roughly 6 preemptions.**

**Heterogeneous queue.** The current mechanism is bash polling
(`until grep -q "^done tag=..."`) plus `nvidia-smi` thresholds. There is no lease,
no idempotency, no work-stealing — and the repo's own memorialized lesson is that
editing a live queue script spawns a phantom twin, which is *exactly* what happens
when N cloud workers pull an updated queue script from git and one of them
restarts. **Recommendation for N ≤ 4: static disjoint assignment (worker i takes
run specs where `i == idx % N`) from a committed, immutable run-manifest JSONL —
no coordinator, no leases, no live edits, trivially auditable.** Only build a
`flock`-based claim protocol if N grows past that. **1 day, and it removes the
phantom-twin failure mode by construction rather than by discipline.**

**Local power constraint.** §2.5 keeps local training on the 4090 only. Nothing in
8B needs more than that — but note that delta arms are exclusive (O12), so the
4090's effective run-slot count drops from ~3 to 1 whenever a B1 run is resident.
If the phase is wall-clock-sensitive, that is the argument for cloud, and it is a
stronger one than 8D.2's per-run size.
