# Brief: make PC-1 lose

**Task.** Construct a plausible world, consistent with **every**
measurement below, in which *provenance* is the wrong explanatory
abstraction. Then name the cheapest measurement on which your account and
PC-1 make **opposite** predictions.

This is not "find errors in E0a". The measurements are probably fine. The
question is whether the *frame* built on them is doing scientific work or
is flexible enough to redescribe any result.

**Why this brief exists.** The provenance frame has now survived four
positions while every quantitative dressing on it has been replaced:

> §4.2 *the delta rule destroys the event basis* → Amendment 1 *it cannot,
> both gates are strictly in (0,1)* → E0 *it does, rarely, with dramatic
> per-layer structure* → E0a *it does, rarely, with almost no per-layer
> structure, and 7× faster than E0 said*.

Two readings of that pattern, and they have opposite implications:

1. **The frame is locating an invariant.** Increasingly accurate
   measurements keep changing the mechanism while converging on the same
   underlying constraint. This is what a good abstraction looks like.
2. **"Provenance" is unfalsifiable here.** It is elastic enough to absorb
   any outcome, which means it is not constraining anything.

Nobody in this program has tried to establish (2). That is the job.

**Read this too:** `P9_REFRAME.md` §3 assumption 7 — *adversarial review
by the same collective is sufficient external validity* — is on the
program's own list of untested load-bearing assumptions. An adversarial
pass run by the author of these measurements inherits the author's
premises and cannot discharge it. That is the reason this brief is being
handed out rather than executed in-house.

---

## 1. PC-1, stated precisely enough to attack

> **PC-1.** A recurrent state's `O(1)` advantage over attention is bought,
> to within a small constant, precisely by **discarding event
> provenance**; retaining it re-derives the KV cache.

And the surrounding frame:

> **The provenance frame.** Architectures differ in what it costs to say
> *which events built the current state*. That cost is a real, measurable
> quantity with units — a retention horizon, an annihilation rate, a
> transport complexity — and it trades against what the architecture buys
> (memory quality, compression, interference correction).

Attack either or both. Note that PC-1 is an *arithmetic* claim (log size
versus state size) while the frame is an *explanatory* claim; they can
fail independently.

**Separate these two before attacking — they are hiding together, and the
coordinator's framing is the sharp one:**

1. **The near-tautological claim.** A bounded state cannot retain
   arbitrarily detailed event lineage without paying growing storage.
   This may be true almost by counting, in which case establishing it
   buys nothing.
2. **The explanatory claim.** Provenance loss is *the useful lens* for
   understanding why these architectures behave differently.

Claim 1 can be true while claim 2 is scientifically empty. **The most
valuable submission is one that shows exactly that**: concedes 1,
demolishes 2, and names the measurement that would have distinguished
them. A demonstration that the frame collapses into a restatement of
counting is a stronger result than finding an arithmetic error.

---

## 2. The frozen evidence — all of it

Every number below is committed on `fable-phase9`. Do not re-derive them;
take them as given and build a world that accommodates them.

### The operator (read off the shipped source)
`modeling_qwen3_5.py:364-374`, per head, `S ∈ R^{128×128}`:
```
S_t = g_t · (I − β_t k_t k_tᵀ) · S_{t−1}  +  β_t k_t v_tᵀ
```
`β = sigmoid(b)` (:497), `g = exp(−exp(A_log)·softplus(a+dt_bias))` (:499),
`k` L2-normalised (`use_qk_l2norm_in_kernel=True`, :514). Both gates lie
strictly in (0,1) in ℝ.

### E0 — gate distributions (9,437,184 head-steps, 8 WikiText docs × 512 tok)
- BF16 `sigmoid` saturates to **exactly 1.0** at `b ≥ 6.2344` (measured;
  `ln(511) = 6.2364`). At β = 1 with ‖k‖ = 1 the operator has minimum
  eigenvalue 0 and **rank 127/128** — exact rank-1 annihilation.
- β reaches exactly 1.0 on **39 of 48 layers**, at **0.0869 %** of
  head-steps (per-layer 0–0.709 %); **0.886 %** have β > 0.99, on all 48
  (per-layer 0.0005–6.93 %). Full frame, 41,287,680 head-steps
  (`q0x_annihilation.md`); the 8-document figures were 33/48 and 0.895 %.
- Decay-gate-only half-life: median 45.1 tokens, range 1.5–431.0.
- *(CUDA-path saturation threshold is queued as Q-01, not yet confirmed.)*

### E0a — key geometry (4 docs × 512 tok, all 48 layers)
- Mean `cos²(k_t, k_{t+lag})` = **0.22–0.33**, against a random baseline
  of `1/128 = 0.0078`. Excess **28–42×**, max 94.5× on one layer.
- **Flat in lag** out to 256 tokens (0.327 at lag 1, 0.218 at lag 256).
- With the projector included, half-life: median 6.5 tokens, range
  1.3–12.7, spread 9.6×. The 288× spread and the macroblock-position
  regularity from E0 are **killed**.
- **⚠ THE 6.5-TOKEN FIGURE IS ITSELF FALSIFIED** by Q-02, which measured
  the same quantity on the real captured streams rather than a closed
  form: layers 0/1/28/57 give **98.5 / 2.5 / 11.0 / 1.0** tokens — a ~98×
  spread, not "remarkably uniform", and E0a's closed form underestimates
  layer 0 by ~9×. ~~Use the Q-02 numbers.~~ **DO NOT — superseded 2026-08-20.** Q-02 ran at
n=24, where the null CI on the ratio is [0.51, 2.29] at the live tau=384
(the often-quoted [0.47, 2.55] is the WITHDRAWN tau=512 value); no outcome of it
could have been informative. Use `results/p9/q0x_geometry.md` (35 document
clusters) and read its §6 first: the effect is a distribution-shape change,
not a lifetime multiplier. E0a's are retained only because
  the correction is legible against them.
- `g`/`cos²` correlation across layers: **+0.090** (weak).

### E0b-pre — reconstruction algebra (synthetic, calibrated)
- `S_T = Σ_i (Π_{j>i} A_j) B_i` is exact: FP64 rel. err **1e-16**, FP32
  **~4e-7**.
- "Subtract the transported write" and "replay with the write suppressed"
  **differ by 36–63 % of the effect** on high-retention layers, 3.5–16 %
  on a fast-decay layer. The gap is **flat in transport distance**.

### Q-02 — counterfactual replay on the REAL streams ~~(the decisive arm)~~
> **WITHDRAWN IN FULL.** At n = 24 the null CI on the ratio is [0.51, 2.29],
> wider than the decision space, so no outcome could have been informative.
> Every number in this section is superseded; it is retained for provenance.
- Median half-life by geometry, layers 0/1/28/57:
  observed **98.5 / 2.5 / 11.0 / 1.0**; whitened 191 / 2.5 / 14 / 3;
  isotropic 178 / 2.5 / 15 / 3; shuffled 71.5 / 2.5 / 11 / 2.
- Removing geometry buys **1.0×–3.0×** on the median — against E0c's
  synthetic prediction of 5.4×–10.1×. **On layer 1 it buys nothing.**
- The effect is concentrated in the **tail**: layer 57 mean 2.2 →
  27.7 (12.6×) where its median moves 1.0 → 3.0 (3×).
- `shuffled` preserves every static property and changes only order, and
  it **differs from observed with a layer-dependent sign** (0: 98.5→71.5,
  hurts; 57: 1.0→2.0, helps). Static geometry is not sufficient.

### E0c — alignment causality (synthetic, controlled sweep)
- Sweeping `cos²` with β, `g`, values fixed moves the measured half-life
  monotonically. Isotropic → **141/142/23** tokens (layers 0/28/57);
  observed geometry → **26/14/4**. Ratios ~~**5.4×, 10.1×, 5.8×**~~.

> **WITHDRAWN as predictions of anything real** (`PHASE9_CLOSE.md` §2) —
> reversed in direction at L57 by the measured 9.04×. Synthetic sweep only;
> do not quote these magnitudes as expectations for the real model.
- Decomposition on layer 0: decay gate alone **431** → projector at
  isotropic keys **141** → projector at observed keys **26**.

### Scope that constrains any account
- One checkpoint, one corpus (WikiText), one length (512), BF16 weights,
  pure-PyTorch fallback kernels.
- E0b-pre and E0c are **synthetic layers** calibrated to measured
  statistics — mechanism and order of magnitude, not Qwen's numbers. Q-02
  measured the real thing and the synthetic **overstated the geometry
  effect by 3–7×**, so treat any synthetic magnitude here as an upper
  bound.
- `1/cos² ≈ 4.3` "effective dimensions" is a crude geometric intuition,
  **not** a participation-ratio measurement (queued as Q-03).
- A provenance half-life is **not** an information horizon: recursive
  state can preserve transformed consequences of far older information
  after the original identifiable contribution has decayed. What is
  measured is lineage persistence under the operator.

---

## 3. Candidate alternative accounts (starting points, not a menu)

Each must be made concrete enough to generate a prediction.

- **Low-rank anisotropy.** The key projector's weights are simply
  low-rank/anisotropic; everything else follows mechanically and nothing
  about *provenance* is doing explanatory work. "Retention" is a
  restatement of a spectral property.
- **Numerical saturation.** The phenomenon is a BF16 artifact. In FP32
  end-to-end the gates never saturate, the horizon lengthens, and
  "provenance" was a story about rounding.
- **Generic recency filtering.** Any leaky-integrator state has a short
  attributable horizon. The delta projector is incidental; a decay-only
  linear attention would look the same, and PC-1 has no special content.
- **Token-distribution structure.** Alignment is a property of natural
  text (frequent tokens, positional regularities), not architecture. On
  shuffled or synthetic corpora it vanishes and so does the effect.
- **Optimisation convenience.** Concentrated keys are what SGD produces
  under this parameterisation regardless of function; the geometry is a
  training artifact with no functional role.
- **The framing dissolves.** "Provenance" is a redescription of
  attenuation. Anything with a decaying state discards provenance, so the
  claim is true and empty.

---

## 4. What a submission must contain

1. **The world.** A causal account consistent with *every* number in §2.
   If it contradicts one, say which and why the measurement is wrong.
2. **The discriminating measurement.** One experiment where your account
   and PC-1/the provenance frame predict **opposite** outcomes. State
   both predictions before it runs. "PC-1 predicts nothing here" is a
   finding — say so explicitly, because it is evidence for reading (2).
3. **Its price.** GPU-hours, and whether it reuses existing captures.
4. **The kill.** What result would make *your* account wrong.

Cheap and decisive beats comprehensive. An entry that costs 20 minutes
and splits the hypotheses is worth more than one that costs a fleet wave
and does not.

---

## 5. Already-queued measurements, so you do not duplicate them

`results/p9/idle_queue.md`: **Q-01** CUDA saturation threshold; **Q-02**
counterfactual recurrence replay on real streams (observed / mean-centred
/ whitened / time-shuffled / isotropic-matched-norm keys); **Q-03** key
covariance spectrum and participation ratio, with mean-centred, whitened,
cross-document and shuffled-token controls plus eigenvector stability;
**Q-04** corpus sensitivity; **Q-05** the same profile on a
gated-decay-only architecture.

Note that Q-02, Q-03, Q-04 and Q-05 already bear directly on four of the
six candidate accounts in §3. If your account's discriminating
measurement is one of these, say so and state your prediction **now**,
before it runs — that is more valuable than a new experiment, because the
result is coming either way.
