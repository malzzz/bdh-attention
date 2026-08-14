# Community BDH repos: verified analysis and what they reframe

Date: 2026-08-14. Clones (depth-1) examined in `/tmp/bdh-community/`.
This is a code-level reading of five community repos around the Dragon
Hatchling (BDH, arXiv:2509.26507), used as background context for this
repo's findings (`RESULTS.md`) and bdh-poc's terminal conclusion. Claims
below were checked against the cloned code, not just READMEs.

## 1. Per-repo verified facts

### Git-Faisal/bdh — a mirror, no new information
`bdh.py` is **byte-identical** to `pathwaycom/bdh` (diff: only
`.gitignore`, `README.md`, `train.py` differ). Adds notebooks/docs.
Treat as the official baseline variant.

### takzen/BDH-research — official architecture + a benchmark harness
`bdh.py` is again the official architecture verbatim (same copyright
header). The value is the harness: `research_config.py` presets,
`train_research.py`, and a GPT-2-style baseline (`gpt.py`) for
side-by-side runs, targeting GPT-2 Nano (~25M) comparisons on
performance/scaling/efficiency. Notably its README frames BDH by five
*architectural* constraints — byte-level vocab, **shared parameters
across layers (recurrent depth)**, sparse non-negative activations,
**Q=K constrained attention**, **multiplicative gating `x*F(x)` instead
of additive residuals** — and does not lead with Hebbian plasticity.
No results published yet in-repo.

### takzen/vision-bdh — BDH core trained from scratch for vision
Adapts the official core (shared recurrent layer, ReLU sparse codes,
Q=K, multiplicative gating) to patches, drops causality. Trained from
scratch on a single RTX 4060. Verified in `models/vision_bdh_v2.py`:
softmax is an *option, default FALSE* (line 46/52), Pre-LN placement
adjusted (line 48). Reported: CIFAR-10 81.73% vs ViT-Tiny 76.05% with
~40% fewer params; **Pre-LN + raw (no-softmax) attention +1.30pp, and
adding softmax negates the benefit**; object-centric attention maps;
still needs pretraining to match SOTA dense prediction.

### spandan11106/BDH-Explainer — BDH read as ELU+1 linear attention, applied to medical diffusion
`BDH-implementation/src/net/tadiff_dit_arch.py` implements "BDH
Attention with ELU+1 Normalization" (line 281): **ELU+1 feature map**
(strictly positive, smooth — the Infini-attention kernel choice) and
**K^T·V-first** computation (lines 389–394), i.e. an explicit
associative memory matrix per block. Wrapped in a diffusion transformer
(Bdh-DiT) for longitudinal brain-tumor MRI, plus a SEAL adapter and a
3D visualizer of sparse neurons. Trains from scratch (24 GB VRAM train,
8 GB inference).

### jploski/bdh-transformers — the missing engineering piece: BDH as a first-class HF model
`modeling_bdh.py` (Apache-2.0, co-copyright Pathway) is the most
consequential repo here. Verified:

- **The Hebbian state is the cache.** `BDHCacheLayer` stores
  `recurrent_state [B, nh, N, D]` instead of K/V tensors; generation is
  `out = Q·S_prev` then `S_new = S_prev + KᵀV` (pure additive Hebbian
  write, linear-attention read); prefill is chunked linear attention
  (inter-chunk `Q·S` + strict-causal intra-chunk, `tril(diagonal=-1)`
  matching the official). RoPE on the sparse codes, fp32 accumulation.
- **Layer loop identical to official**: `encoder→ReLU` sparse codes,
  attention over codes with V=stream, `encoder_v→ReLU`, elementwise
  product `x_sparse*y_sparse`, `decoder`, additive residual
  `ln(x+y)`; shared encoder/decoder across layers.
- **HF integration**: AutoClass registration, `prepare_inputs_for_generation`
  handling the stateful cache, beam-search reorder, offload/prefetch
  stubs, `attn_implementation="bdh_recurrent"|"bdh_parallel"`.
- **Honest instability note**: the author flags that the recurrent sums
  "are presently lack a denominator/scaling term" and may be numerically
  unstable for big N,T (TODO at the top of the attention section) — the
  same divergence bdh-poc hit ("raw outer-product read diverged to NaN").
- **No pretrained weights.** "Train your own bebe dragon."

## 2. Comparison with our implementations

| axis | bdh-attention (this repo) | bdh-poc 5a/5b | native BDH per community repos |
|---|---|---|---|
| memory object | per-token dict `tok → Σ keys` (kNN store) | per-layer outer-product σ (5b) | per-layer fixed state `S=ΣKᵀV` over sparse codes |
| read site | unembedding logits, additive | residual, additive, trained gain | in-stream, composed by the layer itself |
| composition | `logits += β·scores` | `h += η·r` | multiplicative gate `x*y` + additive residual inside BDH's own stream |
| training | none (frozen graft) | 5a read-in map on frozen; 5b co-train from step 0 | from scratch, always |
| normalization | centered cosine | bounded cosine (after NaN) | none in official/jploski (flagged unstable); ELU+1 or Pre-LN+raw in the two adapting repos |

The community work makes two of our deviations visible as *category
errors* rather than design choices:

1. **Our dict is not BDH's memory.** BDH's working memory is the
   attention state itself; indexing by next-token identity turns it into
   a label store (hence the kNN-cache verdict in bdh-poc iterations 1–4
   and the dict baseline beating us here).
2. **Additive read-in into a committed stream is off-manifold.** Native
   BDH composes memory *inside* its own computation (the `x*y` product
   feeds the decoder that produces the residual). Our consumption gap
   (RESULTS.md: retrieval rank 1, generation EM 0) is what additive
   grafting buys when the host stream already has strong priors.

## 3. What reframes, and what does not

**Does not reframe the negative result.** No repo attempts a frozen
graft onto a pretrained softmax transformer; the ecosystem uniformly
treats BDH as a native trained architecture whose state *is* the KV
cache by construction (jploski: "instead of a traditional KV cache that
grows… a fixed-size incrementally updated state"). Our falsification of
the graft claim stands, and the ecosystem's design choices explain why:
the memory is architectural, not modular.

**Does reframe the general BDH program**, in three ways:

1. **The untested rung just got cheap.** bdh-poc's terminal
   recommendation — "the only remaining direction is training BDH's
   native architecture" — had to be built from scratch. jploski provides
   the HF-integrated model (cache protocol, generation, training via
   standard workflows); takzen/BDH-research provides the GPT-baseline
   harness; vision-bdh proves from-scratch BDH training fits on a
   consumer GPU (RTX 4060). A GPT-2-scale native BDH trained on our 4090
   is now an afternoon, not a project.
2. **Stability and composition choices with empirical backing**:
   Pre-LN + raw no-softmax attention (vision-bdh +1.30pp; consistent
   with bdh-poc ADVERSARIAL2's finding that softmax sharpening was
   *worse* than the normalized relu-cosine read); ELU+1 / K^T·V-first or
   an explicit denominator to fix the NaN divergence both jploski and
   bdh-poc hit; multiplicative gating as the native composition rule.
3. **Our adversarial battery transfers directly to native BDH.** With
   jploski's `BDHCache`, the recurrent state *is* the cache, so the
   whole DESIGN.md machinery — StreamingLLM-style budgets are moot (the
   state is fixed-size), but deranged-query beyond-window recall,
   update/interference arms (additive vs delta-rule writes), forgetting
   curves, and the n-gram-dict boring baseline — can be run *inside*
   native BDH, where the memory is the only information route. That is
   exactly the experiment the paper's working-memory claims deserve and
   do not publicly have (no pretrained weights exist anywhere).

## 4. Concrete next experiment (sketch, not started)

N1 — *native BDH under the adversarial battery*:
1. Take `jploski/bdh-transformers` (or takzen's `bdh.py`), add the
   stabilization ablation arms (official unnormalized / ELU+1 /
   denominator; Pre-LN variant) and train 25–85M params on a 4090 with
   the takzen harness's GPT baseline for parity checks.
2. Port the bdh-attention battery natively: facts + filler beyond any
   local window the state could fake, deranged queries, same/reform
   surface forms, update arm (old vs revised binding in one additive
   state; delta-rule write ablation à la Infini), interference load
   sweep, dict baseline on the surface forms.
3. Pre-register bars as in DESIGN.md; the positive control is now
   "BDH with full recurrent history" vs "state reset" (the analogue of
   fullKV vs winKV).

Expected value: it tests the *native* machinery bdh-poc never reached,
with the methodology that caught every prior false positive. If native
BDH's state supports content-addressed beyond-window recall after
training, the plastic-memory program has its first positive; if it
fails, the Dragon Hatchling's working-memory claim fails at the only
place it can still be tested.
