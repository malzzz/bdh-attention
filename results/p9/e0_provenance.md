# E0 — the provenance-transport profile of Qwen3.8-27B's Gated DeltaNet

**Result: the ledger is neither destroyed by algebra nor preserved by
parameterisation. It is destroyed by numerics — through three distinct
mechanisms.**

> **HEADLINE AMENDED BY E0a.** The original sentence continued *"…at
> rates that vary ~290× across layers and follow a systematic depth and
> macroblock-position structure."* Both of those clauses are **false**:
> they come from measuring the decay gate `g` while ignoring the delta
> projector. ~~With the projector included the spread is 9.6×, not 290×~~ **[SUPERSEDED 2026-08-20: rebuilt observed medians are 27/2/17/1, a 27× spread over four layers.]** With the projector included the spread is 9.6×, not 290×,
> the macroblock structure vanishes, and the median half-life is **6.5
> tokens, not 45.1**. See `e0a_key_alignment.md`. Everything in §2 (exact
> annihilation) is unaffected.

This corrects P9_REFRAME §4.2 *and* its own Amendment 1. §4.2 said the
delta rule destroys the event basis; Amendment 1 said it cannot, because
both gates are strictly inside (0,1) by construction. **Amendment 1 is
wrong in the arithmetic the model actually runs in**, and the measurement
lands between the two.

Pre-registered: P9_REFRAME.md Amendment 1 §9.7 ("New E0, ahead of
everything"). Runner: `p9/e0_gdn_provenance.py`. Artifact:
`results/p9/e0_gdn_provenance.json`.

---

## 1. What was measured

One hooked forward pass over the frozen local BF16 checkpoint
(`Qwen/Qwen3.8-27B@1d4bf0f2`), 8 WikiText documents × 512 tokens, all 48
Gated DeltaNet layers, capturing the two gates that enter the recurrence:

```
S_t = g_t · (I − β_t k_t k_tᵀ) · S_{t−1}  +  β_t k_t v_tᵀ
```

`β_t = sigmoid(b)` (`modeling_qwen3_5.py:497`), `g_t = exp(g)` with
`g = −exp(A_log)·softplus(a + dt_bias)` (:499), `k_t` L2-normalised
(`use_qk_l2norm_in_kernel=True`, :514). Captured by wrapping the two
kernel entry points and tagging each call with the layer a forward
pre-hook set. **196,608 head-steps per layer; 9,437,184 total.**

Cost: **24 seconds** on the local 4090 with the model CPU-offloaded.

---

## 2. The correction: β reaches exactly 1.0, and there the operator is singular

Amendment 1 §9.2 said: *"β_t ∈ (0,1) strictly … A_t is invertible at every
step, for every input, by construction of the parameterisation. The
singular full-overwrite case β = 1 … is not reachable by this
architecture."*

True in ℝ. **False in BF16.**

> **THRESHOLD CORRECTED 2026-08-20** (coordinator). This section
> originally said saturation occurs "for `b ≳ 8`". That is too high. The
> largest BF16 value below 1.0 is `0.99609375`; the round-to-nearest
> midpoint to 1.0 is `0.998046875`, whose logit is `ln(511) = 6.2364`.
> Measured: CPU BF16 `sigmoid` first returns exactly 1.0 at **b = 6.2344**,
> and the FP32-sigmoid-then-round-to-BF16 path at **b = 6.2366**. The
> correct statement is **`b ≳ 6.24`**, not 8. The empirical incidence
> below (33/48 layers with β = 1.0; 0.895 % of head-steps with β > 0.99 —
> two DIFFERENT thresholds, not one figure) is a direct measurement of
> the captured tensors and is unaffected; only the theoretical threshold
> moves — and it moves in the direction that makes saturation *easier*
> to reach. **The CUDA-kernel path is queued for confirmation** (Q-01 in
> `results/p9/idle_queue.md`); these are CPU round-to-nearest numbers.

The representable spacing just below 1.0 is 2⁻⁸ relative:

| b | `sigmoid` in BF16 | in FP32 | exactly 1.0? |
|---|---|---|---|
| 6.0 | 0.996094 | 0.997527 | no |
| **8.0** | **1.000000** | 0.999665 | **yes** |
| 10.0 | 1.000000 | 0.999955 | yes |

`b` is produced by a BF16 projection, so the rounding happens *before*
the kernel's `.to(torch.float32)` and is not undone by it. (Both rows
above sit above the measured 6.2344 transition; the b = 6.0 row is below
it and is correctly *not* saturated.) At β = 1.0
with ‖k‖ = 1, `A_t = I − k kᵀ` has minimum eigenvalue 0 and **rank 127 of
128** — an exact rank-1 annihilation. Information along `k_t` is
destroyed, not transported.

Measured incidence:

- **β reaches exactly 1.0 in 33 of 48 layers.**
- **0.895 %** of all 9.4M head-steps have β > 0.99 (per-layer range
  0.000 % – 6.76 %).

> **SUPERSEDED at full frame** (`q0x_annihilation.md`): exact β = 1.0 is **39 of 48** layers at **0.0869 %** of head-steps; β > 0.99 is **48 of 48** at **0.886 %**. The 8-document figures below understate the layer count and the two thresholds must not be welded.

So the delta rule *does* annihilate — just rarely, and at a rate the
weights and the input distribution jointly choose. That rarity is
precisely what makes provenance a **cost** rather than a **property**:
the ledger is not absent, it has holes, and the holes are countable.

---

## 3. Three mechanisms, with numbers

| mechanism | what it destroys | median layer | fastest layer | slowest layer |
|---|---|---|---|---|
| **Exact annihilation** (β → 1.0 in BF16) | information along `k_t`, irreversibly | 0.22 % of steps | 0.000 % | 6.76 % |
| **Attenuation** (`Π g_j`) — half-life | contribution magnitude | **45.1 tokens** | **1.5** | **431.0** |
| — to the BF16 floor (2⁻⁸; layer *output* is BF16) | influence on the output | 361 tokens | 11.9 | 3,448 |
| — to the FP32 floor (2⁻²⁴; the *state* accumulates in FP32) | recoverability from the state | 1,082 tokens | 35.8 | 10,344 |
| **Ill-conditioning** (`Π 1/(1−β_j)`) over 128 tokens | invertibility of the transport | 10⁴⁵ | 10³² | 10¹⁰⁸ |

The two floors answer different questions and both matter. The recurrence
accumulates in FP32 inside the kernel while the layer output is cast back
to BF16, so an event stops *influencing the output* roughly 3× sooner
than it becomes *unrecoverable from the state*.

**The conditioning figure is a worst-case bound** and should not be
quoted as a realized number: it assumes every subsequent key aligns with
the direction of interest. Realized growth depends on how often `k_j`
aligns with `k_i`, which this measurement does not resolve. Even
discounted heavily it is far outside FP64's ~10¹⁶ dynamic range, so the
qualitative reading — inversion is not a practical recovery route —
survives, but the exponent does not.

---

## 4. [SUPERSEDED BY E0a] The structure nobody has looked at: retention is a learned, per-layer allocation

> **BOTH CLAIMS IN THIS SECTION ARE KILLED by `e0a_key_alignment.md`.**
> They measure the decay gate `g` alone and ignore the delta projector.
> Realized keys are 28–42× more aligned than random, so the projector
> removes ~10 % of the aligned component per step: the 288× spread
> collapses to 9.6×, and the macroblock regularity vanishes entirely
> (6.65 / 6.97 / 6.21 tokens by position, versus the 101 / 34 / 36
> reported below). The text is preserved unedited because the correction
> is only legible against it. **Do not cite this section.**


The 288× spread in half-life is not noise. It has two systematic
components.

**By depth.** The shallow GDN layers are nearly memoryless — layers 1 and
2 have half-lives of **1.5 and 2.6 tokens** (`g` ≈ 0.63, 0.76), i.e. they
are local mixers that keep essentially no history. Retention then climbs
with depth (layer 28: 221 tokens; layer 32: 198), and the deepest block
(56–62) swings back toward aggressive overwrite, carrying the highest
β and the highest annihilation rates (layer 57: β median 0.80, 4.67 % of
steps above 0.99).

**By position within the 3:1 macroblock.** Qwen3.8 repeats
`[GDN, GDN, GDN, attention]`. Grouping the 48 GDN layers by their index
mod 4:

| position in macroblock | n | median `g` | median half-life | median β |
|---|---|---|---|---|
| **0 — immediately after an attention layer** | 16 | 0.9932 | **101.3 tokens** | 0.404 |
| 1 | 16 | 0.9798 | 34.0 | 0.445 |
| 2 — immediately before the next attention layer | 16 | 0.9806 | 35.8 | 0.443 |

**The first GDN layer after each attention layer retains ~3× longer than
its two successors.** That is a reproducible architectural regularity
across 16 macroblocks, and it is exactly the kind of allocation the
provenance framing predicts should exist but which no track in this
program had a reason to look for.

---

## 5. What this does to the program

**The Basis Error's successor claim survives, sharpened.** Causal
provenance is not free, and now it has units: a per-layer half-life, an
annihilation rate, and a conditioning exponent, all measurable in 24
seconds. *(E0a correction: the half-life figures below are decay-gate-only
and overstate retention by a median 7×; the corrected median is 6.5
tokens. The claim that provenance has units survives; the units moved.)* "Which architectures keep a ledger" was the wrong question;
"how much ledger does each layer keep, and what did the model buy with
the parts it discarded" is answerable.

**E0b (the reconstruction test) is now well-targeted rather than
speculative.** Amendment 1 §9.3 argued the single-layer arm should
succeed exactly because `A_t`, `B_t` are input-determined. E0 says where
to run it and what to expect:

- run it on a **position-0** layer with a long half-life (e.g. layer 28,
  221 tokens) — the arm most likely to reconstruct cleanly;
- run it on **layer 1** (half-life 1.5 tokens) as the negative control —
  transported deletion there should be indistinguishable from doing
  nothing beyond a handful of tokens;
- expect the reconstruction to fail **exactly on the β = 1.0 steps**, and
  those steps are now enumerable in advance rather than discovered as a
  mysterious residual.

**PC-1 (the storage conjecture) is unchanged but better priced.** The log
still costs `(g, β, k)` = 130 floats per head per step against a
786,432-float state, crossing at ~126 tokens. E0 adds that ~0.9 % of
those steps are annihilations, where no amount of logging recovers the
lost direction — so a provenance-complete log is not merely KV-sized, it
is KV-sized *and lossy*.

---

## 6. Scope — what this does not license

- **One corpus, one length, one precision policy.** 8 WikiText documents
  at 512 tokens, BF16 weights, the pure-PyTorch fallback kernels. β and
  `g` are input-dependent; a code or multilingual corpus could move the
  annihilation rate substantially, and the sibling track measured that
  batch geometry and call schedule change BF16 results materially. The
  numbers here are a profile of *this* checkpoint on *this* distribution.
- **No behavioural claim.** Nothing here says what a long half-life is
  *for*, or that the position-0 regularity matters functionally. It is a
  measurement of operators, not of capability.
- **No architecture comparison.** BDH is not measured here, and the
  Hebbian-versus-delta exchange rate (E5) remains unrun.
- **The conditioning exponent is an upper bound**, per §3.
- **Median-based lags.** Half-lives use each layer's *median* per-step
  `g`, so they describe a typical event, not a worst case.

---

## 7. Provenance

Runner `p9/e0_gdn_provenance.py` (committed at `2e1c3cc` before this
result existed); artifact `results/p9/e0_gdn_provenance.json` (37 KB, all
48 layers, full per-layer quantiles). Executed under the qua-moe venv
(Transformers 5.15.0, Torch 2.13.0+cu130, pyarrow 23.0.1) — the stack the
sibling track's Qwen captures were made under — on the local RTX 4090
under the repo GPU lock, model CPU-offloaded, 24 s wall.
