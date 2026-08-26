## BDH paper deep-read
# Deep-Read Report: "The Dragon Hatchling" (BDH), arXiv:2509.26507 (Kosowski, Uznański, Chorowski, Stamirowska, Bartoszkiewicz; Pathway)

Source: full arXiv HTML v1 (LaTeXML render), all sections + appendices A–E read; truncated math recovered from MathML alttext. Section/equation/figure numbers below refer to the paper. Code: github.com/pathwaycom/bdh.

---

## 1. ARCHITECTURE

### 1.1 BDH (graph/neuron formulation) — Section 2, Table 1, Eq. (6)

**Objects.** n neurons (nodes). Parameters are five non-negative weighted digraphs on the same node set: excitatory/inhibitory circuits `Gx^e, Gx^i, Gy^e, Gy^i` and a synapse-topology graph `Gs`. State lives on nodes (`X(i), Y(i), A(i)` ≥ 0, fast "pulse" variables) and on edges of `Gs` (`σ_l(i,j)`, slow "fast-weight" variables, one set per layer l). Inference = a synchronous scheduler running 4 kernels round-robin; one token is ingested every `4L` rounds (L ≈ 8 layers).

**The "equations of reasoning" (Table 1, simple form):**
- Round 4l — inference from state: `X(i), σ_l(i,j) → A(j)` (contribution `X(i)·σ_l(i,j)` to `A(j)`) — modus ponens with in-context rule strength σ.
- Round 4l+1 — Hebbian reweighting: `Y(i), X(j) —Gs(i,j)→ σ_l(i,j)` (increment `Y(i)·X(j)·Gs(i,j)`), plus decay `σ_l(i,j) ↓_{1−u(i,j)}` ("neurons that fire together wire together"; u is the ALiBi/RoPE damping hyperparameter).
- Round 4l+2 — `A(i), X(j) —Gy^e→ Y(j)` with decay of A, Y; full version routes A through `Gy^e` and `Gy^i` into integrate-and-fire counters and thresholds: `(Y^e(i) − Y^i(i))^+, X(i) → Y(i)` (the multiplicative interaction with `X(i)` is described as replicator/competition dynamics).
- Round 4l+3 — `Y(i) —Gx^e→ X(j)` (and inhibitory counterpart), thresholded `(X^e(i) − X^i(i))^+ → X(i)`.

The general formalism (Def. 1–2) is an "edge-reweighting kernel": interaction rules `q_k' := (1−d_k)q_k + Σ r_ijk q_i q_j` restricted so each rule involves only one node, or the two endpoints + the edge `(i,j)`. Rules of the form `q_i, q_j → q_k` are implementable as stochastic AND gates on 0/1 spikes — this is the claimed bridge to spiking neural nets (Observation 2).

**Vector form of BDH — Eq. (6):**
```
σ_{t,l} := (σ_{t−1,l} + (y_{t,l−1} x_{t,l}^T) ⊙ Gs) U
x_{t,l} := x_{t,l−1} + ((Gx^e − Gx^i) y_{t,l−1})^+
y_{t,l} := ((Gy^e − Gy^i) σ_{t−1,l} x_{t,l})^+ ⊙ x_{t,l}
```

### 1.2 BDH-GPU (tensor formulation) — Section 3, Definition 4, Eq. (4)/(8)

Parameters: **three matrices only** — encoder `E ∈ R^{d×n}`, decoders `D_x, D_y ∈ R^{n×d}` — **shared across all L layers** (Universal-Transformer-style), plus token embed/readout. Parameter count `3nd + 2|Ω|d = (3+o(1))nd`.

**Definition 4 (exact, recovered from alttext):**
```
x_{t,l}  := x_{t,l−1} + (D_x v*_{t,l−1})^+                       [ReLU-lowrank lift to n-dim]
a*_{t,l} := Σ_{τ<t} v*_{τ,l−1} x_{τ,l}^T U^{t−τ} x_{t,l}         [linear attention, Q = K = x, values in R^d]
y_{t,l}  := (D_y LN(a*_{t,l}))^+ ⊙ x_{t,l}                       [gating by x]
v*_{t,l} := LN(E y_{t,l})                                        [encode back to d-dim]
```
`U ∈ R^{n×n}` is diagonal (ALiBi damping, block size k=1) or block-diagonal 2×2 (RoPE rotation, k=2), applied **per neuron** — neurons are indexed by RoPE oscillator frequency. Attention is strictly causal excluding the current token (`tril(diagonal=−1)` in the Appendix E listing).

**The recurrent state σ/ρ.** Compact state per layer:
```
ρ_{t−1,l} = Σ_{τ<t} v*_{τ,l−1} x_{τ,l}^T U^{t−τ}   ∈ R^{n×d}     (Eq. 5; stored form)
σ_{t−1,l} = Σ_{τ<t} y_{τ,l−1} x_{τ,l}^T U^{t−τ}    ∈ R^{n×n}     (Eq. 16; "synaptic" form, ρ = Eσ)
```
Update rule: `ρ_{t,l} := (ρ_{t−1,l} + LN(E y_{t,l−1}) x_{t,l}^T) U` — an outer-product fast-weight accumulation with per-neuron RoPE rotation/ALiBi decay, i.e., exactly the Hebbian rule of Table 1 in tensor form. **Claimed role:** σ is the model's *entire* working memory during inference ("The working memory of BDH during inference entirely relies on synaptic plasticity with Hebbian learning… at potentiation scales of minutes for the brain (up to hundreds of tokens)" — Abstract). State is never reset; there is no context window; per layer the state (n×d) has the same shape as each parameter matrix, and the paper stresses the ~1:1 state-to-parameter ratio as a design principle (Sec. 1.2, 4.1).

**n ≫ d and defaults.** Assumption `log n < d ≪ n` (`d = Ω(log n)` required so R^d vectors can act as "fuzzy addresses" of the n-space). Defaults (Table 5, App. B.2): `d = 256` fixed at all scales, `L = 8`, `h = 4` heads (heads only split n for per-head LayerNorm of attention output), dropout 0.1; scaling is done **only in n**: 25M → n=32768 (n/d=128), 50M → 65536, 100M → 131072, 200M → 262144, 400M → 524288, 800M → n=1048576 (n/d=4096). Appendix E listing uses D=256, H=4, N=32768, L=6. FLOPs O(ndL)/token.

**Equivalence chain.** BDH-GPU ≈ BDH-Normfree (drop LayerNorms; Eq. 7) = special case of BDH with `Gx^e − Gx^i = D_x E`, `Gy^e − Gy^i = D_y E`, `Gs = 1^{n×n}` (Observation 4, Eq. 9). Claim 3: any `DE` splits as difference of two non-negative graphs in class 𝒢²(n, m), m = O(nd) (square of a sparse bipartite circuit through a 2d-node hidden "synaptic layer"). Claim 4/9: sparse `Gs` with O(nd) edges suffices to emulate dense attention, given a linear value-preparation step.

---

## 2. THEORY CLAIMS

1. **Transformer↔brain correspondence (the central claim).** BDH-GPU is "mathematically equivalent" (up to LayerNorm placement) to a graph system whose local rules are implementable by spiking neurons + Hebbian synaptic plasticity + excitatory/inhibitory thresholding circuits (Observation 2, Table 3). Since BDH-GPU empirically matches GPT2, they conclude "Empirical Finding 2": Hebbian learning is "plausibly needed, and in combination with neural circuits, sufficient, for performing the reasoning function at the scale of the brain." Note this is an interpretive inference, labeled as an empirical finding.
2. **Attention = micro-inductive bias of reasoning (Sec. 2.3).** `σ(i,j)` is not a truth value but a bias on how likely the implication i→j is to be used next; the rule pattern is deliberately shaped like the axiom `(X→(i→j))→((X→i)→(X→j))` + modus ponens. "X(i), Y(j) → σ(i,j) is all you need" (App. D).
3. **Edge-reweighting kernel (Def. 2)** as the minimal local dynamics class for attention; Appendix D argues four desiderata (Hypothesis 2): irreducible dynamics, particle-particle interactions (rules out L-gram/word2vec/non-interacting-walker models — attention needs 2^l-point input correlations at layer l), attention as pairwise-connection deformation, and scale-free modular structure imposed by sequential input.
4. **Linear-attention capacity (Claim 7/Claim 8, App. C.2).** Linear attention in dimension n, with suitably prepared keys, expresses a general attention affinity for up to `t = Õ(n)` key-value facts under weak key correlation ("C-non-adversarial" keys: each key independent of all but ≤C previous ones; `t < δn/((C+1) log n)`, error `O(√δ)` in L2), and at least `t = Ω̃(√n)` unconditionally (except negligible inputs). This is *the* quantitative capacity claim.
5. **Why Q=K.** Queries and keys are the same vector `x_{t,l}` (queries = current x, keys = past x). Footnote 16 argues this is WLOG since Λ = Λ_k = Λ_q can absorb positional structure into the affinity; no empirical ablation of Q=K vs Q≠K is given.
6. **Why positive/sparse codes + RoPE on them.** Any attention affinity φ ∈ [0,1] with non-negative pairwise dot products can be embedded in the positive orthant (Sec. 6.1); the positive orthant is asserted to be the "natural" latent space of concepts ("convex combinations of concepts"). LSH bucketing (Observation 7) shows sharp-boundary affinities are expressible with positive keys. Observation 8: linear attention on positive keys strongly amplifies L1-differences (`x1^T x2 = O(α^{-2} n^{-1}) x1^T x1` for near-identical distributions). RoPE enters only through `U^{t−τ}` as a per-neuron-pair oscillator ("negative positional effect in the affinity"); ALiBi = damping. Sec. 6.1: "RoPE combined with ALiBi provide a sufficient remedy" against stale-context noise — i.e., **the positional decay is a patch, admitted as necessary**.
7. **ReLU-lowrank theory (Sec. 5.2–5.4).** `f_DE(z) = (DEz)^+`: JL gives `‖G′z − Gz‖_∞ = O(√(log n / d))`; ReLU + learned negative bias denoises. Claim 5: a random-walk matrix of out-degree r is propagated with L1-error ε using `d = O(r³ log n / ε)`. Claim 6 + Observation 6: neurons threshold on an "F-score" ϱ = √(|C_j|²/(|A||B_j|)) of hidden-layer overlap → in-cluster signal reinforcement works iff the graph has positive Newman modularity; SBM propagation works when `d/log n = ω(1)`. Supermodularity example: `f_DE(z+v_i+v_j) ≠ 0` while each singleton gives 0 — common-neighbor "shortcut finding".
8. **Hypothesis 1 (right tail contains signal):** entries of `G = DE` = ground-truth heavy tail + Gaussian low-rank noise (σ_Q = O(1/√d)) + negative-skew trainable bias; only the right tail `G_ij ≫ σ_Q` is decodable signal; expected `Ω(n√d)` signal entries out of n².
9. **Scale-free/modularity claims:** modular, heavy-tailed structure "emerges naturally" from the inference function (not from training tricks); scale-free structure is tied to a "thermodynamic-limit" program for PAC-like generalization-over-time bounds (Sec. 1.1, 8) — stated as goal, not proven.

---

## 3. EMPIRICAL CLAIMS (with numbers)

- **Scaling laws (Sec. 4.2, Fig. 7, App. B.2).** Task: Europarl byte-level (raw UTF8) interleaved language-modeling + translation, En-Pl + En-Cs, 380MB, 1.2B tokens (~3 epochs), minibatch 2048 tokens, TBPTT with state carried across minibatches, AdamW lr 1e-3→1e-4, wd 0.1. Baseline "GPTXL" = NanoGPT GPT2 + TransformerXL carried KV-cache (4096) + ALiBi, per-size tuned dropout (Table 4: 9–28 layers, 480–1536 embd). BDH sizes 25M–800M (abstract says "10M to 1B"). **Numbers are only in Fig. 7 (no table of losses).** Caption: "BDH-GPU′ matches the GPT Transformer at all model sizes"; BDH-GPU′ = vanilla + **xLSTM-like gating and merged per-layer logits** — i.e., the headline parity claim rests on the primed variant. Text additionally claims better "loss reduction per token" (learns faster per token) on natural and synthetic tasks — no numbers given.
- **Activation sparsity (Sec. 4.1, 6.4, Fig. 14).** ~5% non-zero claimed (stated for x in Sec. 4.1 and for y in Empirical Finding 1 — inconsistently). Controlled experiment: n=65536, d=256, L=4, letter tokens; input = 13-letter warm-up + 8 repetitions of a random 8-letter word (77-letter period). Layer-2 y-density: 4.0–7.5% during memorization vs ≈2.5% during repetition; bucketing neurons by RoPE frequency (freq0 ∈ [1,4] … freq7 ∈ [16384,65536]) shows the **slow-frequency half (freq4–7) carries the largest memorization/repetition amplitude ratio**. L1 regularization disabled; sparsity attributed to ReLU (they credit Haziza et al. 2025 for the generic effect).
- **Monosemantic synapses (Sec. 6.3, Figs. 12–13, App. B.3).** Model: n=49152, d=256, h=4, L=8, ~1.9B tokens En-Es/Fr/Pt Europarl. σ recovered via Eq. (16) for **head 0, layer 5**; negative entries (introduced by RoPE) filtered, small positive threshold applied. Found individual σ entries ("currency synapse", "country synapse") whose value jumps on concept mentions, **cross-lingually** ("British Pound" and "livre sterling" activate the same synapse). Validation: 50 ChatGPT-generated currency sentences vs 50 politics-no-currency sentences; one-sided Mann–Whitney U = 2368 (U_opt = 2500), p < 1e-14, rank-biserial 0.86. Synapses were found by *searching σ for entries with predictive power* (selection post hoc; 2 exhibited synapses).
- **Emergent graph structure (Sec. 5.5, Figs. 9–11).** 24M model (n=2^15, d=256, h=4, L=8), 5 seeds. In `G = D_x E` per-head submatrices (8192×8192): heavy-tailed element distribution matching the Eq.-(13) prior in 12/16 submatrices (in all 5 seeds, exactly 3/4 encoder heads conform; the 4th appears "inhibitory"). Thresholded at β=1.2 → m=46,820 edges: power-law in/out-degree (out more concentrated), core-periphery layout, Newman modularity (Louvain, best of 5) high and roughly constant up to >2^20 edges, while G(n,m) and random `(P1 P2^T)_{≥β}` baselines drop to ~0. State σ (layer 5) also shows heavy-tailed degree distribution ("scale-free"; Fig. 11).
- **Model merging (Sec. 7.1, Table 2, App. B.4).** Train 19M (n=24576) En-Es base; clone → tune on En-Fr and En-Pt (1.2B tokens each); merge by **concatenating all n-dimension tensors** (D_x, D_y, E, RoPE freq buffers) → n=49152, 38M params, averaging embeddings/readout; **zero post-merge finetuning**. Losses (Table 2): merged model X→En: 0.43/0.40/0.39 (близко to specialists' 0.36/0.36/0.34 — i.e., into-English capability survives); En→X: 1.45/0.77/0.86 vs specialists' 0.35/0.31/0.33 — **generation into the Romance languages breaks (language mixing)**. Framing: "human-like degradation"; recovery claimed with brief tuning (not reported).
- **Training without BPTT (Sec. 7.2).** Detaching K,V in linear attention (no gradient through time): English loss rises from ≈0.65 (unconditional En LM reference) to ≈0.75–1.05; cross-language concept matching in translation is lost; letter-bigram level (loss 2.4) is passed without trouble.
- **In-context memory in σ:** Fig. 14 (activity drop when input predictable) and Fig. 12–13 (concept synapses persisting across sentences) are the only direct probes of σ as working memory. The conclusion (Sec. 8.2) estimates synapse "write" interval ≈ 1/ρ ≈ 20 tokens and conjectures BPTT windows T < 1/ρ suffice for gradient routing.

---

## 4. PREDICTIONS TESTABLE AT 10–50M ON ONE RTX 4090 (ranked by scientific value)

All BDH configs below fit the paper's default 25M recipe (n=32768, d=256, L=8, h=4; minutes–hours on a 4090 at Europarl-like data scale, per the paper's own single-node claim in Sec. 4.2).

1. **Causal monosemanticity of σ synapses (attacks the flagship interpretability claim).** Paper shows only *correlational* selectivity of 2 hand-picked σ entries. Test: (a) reproduce the currency-synapse protocol at 25M; (b) **intervene** — clamp/zero the synapse and measure behavioral change on concept-dependent continuations; (c) run the identical selection procedure (search state for concept-predictive scalars) on a matched GPTXL's KV-cache and on a low-rank linear-attention baseline. If matched baselines yield equally predictive scalar state features, the "monosemantic synapse" is a property of any outer-product state, not of BDH. High value: directly falsifies the claimed BDH-specific interpretability advantage; cheap (the paper's stats need only 100 probe sentences).
2. **Attention capacity scaling in n (Claim 7: Ω̃(√n)–Õ(n) facts/layer).** MQAR-style associative recall with k key-value facts, sweep n ∈ {8k, 16k, 32k, 64k} at fixed d=256: capacity should grow ~linearly (or at worst ~√n) with n, while a d-dimensional linear-attention control (Katharopoulos-style) should saturate at d. This is the paper's only sharp quantitative architectural prediction and is untested in the paper. Also gives the crossover with √n ≈ 181 for n=32768 — squarely in reach.
3. **Q=K query-blindness (directly extends the repo's Phase-6 finding).** Since queries = keys = positive sparse x and the affinity is `x_τ^T U^{t−τ} x_t`, retrieval mixes content overlap with a relative-RoPE-phase factor — exactly the query-blind positional band Phase 6 found. Test: tasks where the retrieval cue differs lexically from the stored key (A→B, query with B'-form) vs tasks where cue = key. Prediction to attack: the paper claims key preparation in earlier layers makes Q=K WLOG (footnote 16); falsified if BDH systematically fails cue≠key retrieval that a Q≠K transformer of equal size solves. Also decompose retrieval: shuffle/rotate RoPE phases of stored σ and measure how much of recall survives (content-based) vs collapses (phase-band).
4. **σ as working memory beyond the backprop window.** Train with TBPTT window 2048 as in the paper; test whether facts stored >window earlier are retrievable, as a function of U damping (ALiBi half-life, RoPE freq distribution). The paper claims "no context window" but concedes damping is needed against stale-context noise; measure the actual retention curve and whether slow-RoPE neurons (freq4–7, Fig. 14b) carry the long-lived component. (This is the direct successor of the repo's N2 transport experiments.)
5. **Sparsity–surprisal law and its specificity.** Reproduce Fig. 14 (77-letter periodic task, ~1–2 GPU-hours), then run the same measurement on a ReLU-activation transformer (Haziza et al. setting). Prediction at risk: the effect is claimed as a BDH design consequence; if a ReLU transformer shows the same activity-tracks-surprisal behavior, the claim reduces to "ReLU nets are lazy".
6. **Hypothesis 1 pruning test (right tail contains signal).** Compute G=D_x E of a trained 25M model, keep only entries above σ_Q-scale thresholds (paper predicts Ω(n√d) ≈ 32768·16 ≈ 5e5 signal entries), re-express the FFN as the sparse graph + bias, measure loss. A concrete, quantitative compression prediction the paper states but never validates functionally (they only inspect histograms/modularity, never re-run the model on the thresholded graph).
7. **Merging as evidence for disentangled codes.** Reproduce Table 2 at 19M+19M (cheap), then controls the paper omits: (a) merge two GPTXL models by layer-widening/ensembling, (b) merge two BDH models trained from *different* base inits (paper's models share the En-Es base — the merge may only work because of shared coordinate systems). If (b) fails, "composable programs" is really "shared-basis averaging".
8. **Vanilla vs primed gap and per-token learning speed.** Train vanilla BDH-GPU, BDH-GPU′ (xLSTM gating + per-layer logits), and a tuned GPT2 at 25M/50M on identical byte-level data; log loss-vs-tokens. Tests both the parity claim (which officially holds only for BDH-GPU′) and the stronger unquantified claim that BDH "learns faster per data token".
9. **Modularity emergence control.** Reproduce Fig. 9b at 24M and add the missing control: Louvain modularity of `W_out W_in` products from a trained transformer MLP (the paper only compares against *random* low-rank products). If trained transformer MLPs also develop high-modularity thresholded graphs, modularity is a generic consequence of training, not of the BDH architecture.
10. **No-BPTT / short-window training (T < 1/ρ ≈ 20 tokens conjecture, Sec. 8.2).** Sweep TBPTT window T ∈ {1 (detach), 8, 16, 32, 2048}: the paper predicts a knee near T ≈ 1/ρ. Relevant to biological plausibility claims and cheap to run.

---

## 5. WHAT THE PAPER DOES NOT SHOW

- **No length/time generalization experiment at all.** The entire motivation (Sec. 1.1: scale-free "foreseeable AI", generalization over time, PAC-like limit theory) is never tested — no train-short/test-long evaluation, no needle-in-haystack, no CoT-length generalization. The "thermodynamic limit" program is aspiration, not result.
- **Benchmark narrowness.** All empirical results are byte-level Europarl (plus unreported "synthetic puzzles"). No standard LM benchmarks, no downstream evals, no absolute loss table for Fig. 7 (loss values readable only off the figure). The parity claim officially holds for BDH-GPU′, which imports xLSTM gating — vanilla BDH-GPU's exact standing is left ambiguous.
- **No comparison to the relevant baseline class.** GPT2/GPTXL only; no Mamba, GLA, DeltaNet, RWKV, xLSTM — i.e., no evidence the n-dimensional linear attention beats *other* linear-attention/SSM state organizations, which is the actually contested claim in 2025.
- **No ablations** of the load-bearing design choices: Q=K vs Q≠K, RoPE-on-sparse-codes vs none, ⊙x gating, layer sharing, d sweep, heads. The theory sections argue each choice is natural; none is isolated experimentally.
- **Monosemanticity evidence is thin:** 2 synapses, selected post hoc for predictive power, correlation only (no intervention/ablation), no baseline model given the same probe-search budget, test set of 100 ChatGPT-written sentences. "Represents concept abstractions… even below 100M" (Abstract) rests on this.
- **σ-as-working-memory is asserted, not characterized:** no capacity measurement, no retention-time curve, no test of content-based vs positional retrieval — the recurrent state's actual retrieval mechanism is unprobed (the repo's Phase-6 finding that a positional band suffices to reproduce the observed behavior is fully consistent with everything shown in the paper).
- **Sparsity claims are partly borrowed:** the ReLU→sparsity effect is credited to prior work (Haziza et al. 2025); no control shows the 5% figure or the surprisal coupling is BDH-specific; x vs y sparsity statements are inconsistent (Sec. 4.1 vs Empirical Finding 1).
- **Brain claims outrun evidence:** "Empirical Finding 2" (Hebbian learning plausibly needed and sufficient for brain-scale reasoning) is an interpretation of an equivalence-plus-benchmark argument, not a finding; no biological data is touched. The BDH graph model itself (sparse Gs, trainable graphs, spiking implementation) is **never trained or run** — only BDH-GPU is; all "brain" properties are theorems about a system that exists on paper plus measurements on its dense tensor cousin.
- **Modularity/scale-free evidence has selection effects:** analysis proceeds on one "representative" head submatrix; 4/16 submatrices don't fit the prior (acknowledged); thresholds (β=1.2) chosen by inspection; σ scale-freeness obtained after ad hoc filtering of RoPE-induced negative entries; Louvain gives only lower bounds.
- **Merging result is half-negative:** the merged model loses generation in all three non-English languages (En→X losses 2–4× worse than specialists); the positive spin ("human-like degradation") is not a controlled demonstration of composability, and no non-BDH merge control is provided.
- **No-BPTT result is preliminary and negative-leaning** (loss 0.65 → 0.75–1.05, translation concept-matching lost), yet is cited as opening a door to backprop-free training.

**Uncertainty flags for this report:** (1) Fig. 7 scaling numbers, Fig. 9–11 plots and Fig. 12–13 synapse traces are images; I could not extract exact loss values or degree-distribution exponents. (2) A few inline formulas in the HTML render were truncated; all load-bearing ones (Eq. 4, 5, 16; Claim 8's condition) were recovered from MathML alttext, but the exact SBM condition in Sec. 5.4 (`q<p`, μ>0 threshold) and the informal expressiveness-dimension statement in Sec. 5.2 are paraphrased. (3) The paper cites a v1 HTML; I did not diff against v2 (if it exists) — key claims are unlikely to differ but exact hyperparameters could.

---

## BDH-CQ paper deep-read
# BDH-CQ (arXiv:2608.09888) — Deep-Read Report

**Paper:** "BDH-CQ: In-Context Learning with Recurrent Latent Reasoning" — Engdahl, Kosowski, Chorowski, Stamirowska, Uznański, Jiang, Phadke, Kinas, Zhong (Pathway, Aug 2026). Fetched full-text from `https://arxiv.org/html/2608.09888` (abs page also live). Headline: 150M params, **29.5% pass@2 on ARC-AGI-1 public eval (118/400)** at **~0.85 H200 GPU-seconds ≈ $0.00070/task**, claimed new cost-accuracy Pareto SOTA.

---

## 1. ARCHITECTURE

### Relation to BDH / BDH-GPU
- The paper cites BDH as "a post-Transformer sequence-model architecture built around high-dimensional positive activations, low-rank communication, and a recurrent associative state," and says BDH-CQ "extends this line into a new reasoning system that combines a structured latent workspace and **recurrent computation over model depth** with an interface for learning visual transformations from demonstrations."
- Terminology is explicit: "BDH" = architectural family; "BDH-CQ" = the full evaluated **system**, including "input transformations, candidate construction, ranking, and the inference pipeline." So the 29.5% is a system number, not a bare-model number.
- **"BDH-GPU" is never mentioned.** None of BDH's headline claims (Hebbian synapse-level memory, scale-free graph, monosemantic neurons) are re-asserted. The only carried-over language: "brain-inspired but not brain-imitative … local interaction, **sparse activity**, persistent state, and continual adjustment." BDH-CQ makes no interpretability claims.

### The four equations (verified verbatim in notation)
1. **Memory update (per demonstration):** `S_t = U_θ(S_{t-1}, D_t)`, t = 1..K over demonstration pairs D_t.
2. **Workspace init:** `H_0 = E_θ(x*, S_K)` — query input x* plus the post-demonstration state.
3. **Iterative latent loop:** `H_{r+1} = F_θ(H_r, S_K)`, r = 0..R−1. **F_θ weights are shared across iterations** (single θ; this is the "recurrent computation over model depth").
4. **Decode:** `ŷ = G_θ(H_R)` — decoded straight to an output grid; "intermediate reasoning states are not decoded into language."

Notes: H is described as a "structured multi-vector workspace" (not a single vector). S_K appears as a **fixed** input to the latent loop — no statement that S updates during query solving; only demonstrations write it. Whether the loop reads S_K afresh each iteration (it appears in Eq. 3) is disclosed at the equation level only.

### Effort mechanism
Three levels **LOW / MEDIUM / HIGH** = amount of "latent thinking effort" (presumably R, **never stated numerically**). Key quote: "we train the model changing the levels of latent reasoning during training … we get a model that has been exposed to different reasoning efforts during training. For inference, we can choose the level of reasoning to apply." So: **variable-effort training → inference-time effort dial**, but no schedule, mixing ratio, or R values disclosed. (Whether it is a "curriculum" in the ramped sense is our word, not clearly theirs.)

### Proprietary vs disclosed
- **Disclosed:** the four-equation skeleton; weight sharing over r; S written by demonstrations only; data-source names; effort-level existence; evaluation protocol shape (2 ranked candidates); cost accounting.
- **Proprietary (explicit):** "Dimensions, exact update rules, and implementation details remain proprietary" and "the complete internal training recipe remains proprietary." Undisclosed: U/E/F/G internals, S and H shapes, R per effort level, grid tokenization/encoding, K, candidate construction and ranking, data proportions, token counts.
- The only mechanistic hint on U_θ: the update is "related to attention, fast-weight memory, and linear-attention views of contextual association … with **linear attention being the conceptually simplest standalone realization** of linear correction rules on S," with the simple case written `S_t = S_{t-1} + U_θ(D_t)`. This licenses a linear-attention / fast-weight S as a faithful public stand-in.

## 2. TRAINING RECIPE

- **Data mixture (names only, no proportions):** "privately curated examples with publicly available data from the ARC-AGI-1 training set," plus **RE-ARC** (Hodel 2024), **ConceptARC** (Moskvichev 2023), **ARC-Heavy** (Li 2025), **ARC-GEN100K** (Moffitt 2025), with "additional augmentations to increase the variety of the training data." No counts, ratios, or token totals anywhere.
- **Objective:** "the objective trains the system to use preceding examples and produce **exact target grids**"; "the model predicts outputs after preceding examples have been incorporated into recurrent context." **No LM loss, no filler, no auxiliary objectives are mentioned** — consistent with ADVERSARIAL3.md's reading (ADVERSARIAL3.md:15-17): *the binding/reasoning target IS the loss*. Loss functional form (CE per cell? grid-level?) undisclosed.
- **Memory use forced by construction:** the target is a function of the demonstrations only; there is no other channel — S must carry the task. "Neither task identifiers nor evaluation-task demonstration pairs participate in training, and **no parameters are updated at inference time**" (contrast with TTT/HRM/TRM).
- **Scale:** evaluated config 150M. "Early experiments confirm **Transformer-like scaling laws apply during pretraining at scales from 1B to 600B parameters**, while preserving the latent reasoning capabilities specific to BDH-CQ" — an unquantified claim, no curves for it shown. No tokens/hardware/duration for the 150M run.

## 3. RESULTS

**Headline:** ARC-AGI-1 public eval: pass@1 = 97/400 (24.25%), pass@2 = 118/400 (29.5%), 0.85 H200 GPU-s/task, $0.00070/task at $3/H200-hr; "~57x cheaper than GPT 5.6 Luna (Low)" (34.2% @ $0.040/task). HRM $1.48/task, TRM $1.76/task cited as coupling task-specific optimization to inference. Effort dial: HIGH 29.5% / MEDIUM ~27% (−11% cost) / LOW ~21% (−22% cost). A separate "**MIN** effort" pipeline setting scored 111/400 (−1.75pp) at ~1/3 the standard cost — **MIN appears distinct from LOW** (111/400 = 27.75% ≠ 21%); likely a minimal inference-pipeline configuration rather than the latent-effort dial. *Flag:* one fetch returned MIN-vs-standard costs of $0.00088 vs $0.00265/task, which conflicts with the $0.0007 headline (0.85 GPU-s × $3/hr = $0.00071 checks out); the $0.00265 may include pipeline overhead or be an extraction error — treat as unverified.

**Behavioral probes** (the brittleness profile; all pass@2 unless noted):

| Probe | Setup | Result |
|---|---|---|
| **Simultaneous binding** (the positive) | fresh dense color permutation defined by demos, applied elementwise to 2 held-out sequences; bindings 2→8 | **96/96 at rank one** ("24/24 at every level"; 96 total ⇒ 4 tested levels, presumably {2,4,6,8} — level set not explicitly quoted) |
| Ordering extrapolation | sequence from 8 spatially separated objects; demos len 2–4 | len 5 ~saturated; len 6: 29/36; len 7: 8/24; **len 8: 1/24**. With one demo *at* target length ("supported"): len 8 → 13/24 (vs 0/24 short-context in Table 3) |
| Nesting extrapolation | 5 containment relations before recoloring; demos depth 1–3 | depth 5: 19/24 (15/24 @1); with supported context **24/24**. Error signature: dims always correct, cell acc >99.9%, "errors typically differ … in a single containment decision" |
| Composition | 3 dense 3×3 motif families, 72 outputs/condition | rotation+relocation **72/72**; reflection+relocation 47/72; color-swap alone 26/72; **color-swap+relocation 0/72** ("never learns to compose it") |
| Conditional rule selection | corner marker selects which of 2 demonstrated rules applies | control (same rule, marker varies) 100.0% → genuine selection 68/120 = 56.7%: **−43.3pp** (p = 9×10⁻⁹, Fisher) |
| Unseen parameter values | marker specifies shift magnitude | demonstrated value 12/40; **unseen 0/120** (interpolated 0/40, extrapolated 0/80): "the relevant boundary is whether the value is demonstrated, not whether it lies inside the demonstrated range" |
| Consistency gap | ConceptARC, 160 tasks × 3 test inputs | pair pass@2 **77.92%** vs strict-task **59.38%** (−18.5pp); 52/160 tasks partially solved — "the observed transformation is not applied consistently across inputs" |
| Concept families | ConceptARC per-family | best 9/10 (FilledNotFilled, TopBottom2D, ExtendToBoundary); worst 2/10 (**Order, Copy**; Copy: 20/30 pairs but 2/10 tasks) |
| Panel count | 2 opposite-corner panels vs 3 panels, matched color/density | 26/40 → **1/40** (−62.5pp); touching-panel overlays 7.5–10.4% |

Shape of the profile: **retrieval/application of many demonstrated dense bindings is essentially perfect; anything requiring counting past demonstrated range, novel value synthesis, novel composition, or per-input conditional branching collapses** — and a single in-context example at the target difficulty ("supported context") partially rescues length/depth, i.e., it interpolates over demonstrated structure rather than executing an abstract rule.

## 4. IMPLICATIONS FOR 10–50M / RTX-4090 EXPERIMENTS

**Replicable at small scale (all four disclosed ingredients are architecture-light):**
1. **Target-is-the-loss.** Costless to adopt; purely a data/objective choice. Directly fixes N1's diluted 50/50 curriculum (ADVERSARIAL3.md:40, 59-64) and is already the N2 stage-0 plan. This is the single highest-leverage BDH-CQ ingredient.
2. **Demonstration-writes-S / query-reads-S separation** (Eqs. 1–2). At 10–50M: process K demo pairs through the recurrent state, then decode the query answer conditioned on S_K with **no attention path back to the demo tokens** (window reset at the query boundary). This is exactly the sharp 4-way table instrument (gpt-full ≫ gpt-win ≈ bdh-reset vs bdh-full). Pathway's own hedge that **linear attention is the "simplest standalone realization"** of U_θ means a linear-attention/fast-weight S is a legitimate public-recipe proxy — you are not obliged to reverse-engineer their U_θ.
3. **Trained iterative latent loop with shared weights** (Eq. 3). At 10–50M this is a looped-transformer/universal-transformer-style block iterated R times on a small workspace H, S_K held fixed. Cheap in params (weights shared), expensive only in depth-compute. Train with R sampled from {R_low, R_med, R_high} per example (their disclosed fact: variable effort *during training*, chosen at inference). Caveat: they position this as needed for *transformations*, not for storage — so gate it on axis-1 success (matches N2 stage-2 conditionality, ADVERSARIAL3.md:95-97).
4. **Effort dial as a free probe.** If (3) is built, the LOW/MED/HIGH accuracy-vs-R curve is a cheap, publishable measurement no one has at 10–50M.

**What a minimal BDH-CQ-style positive looks like at 10–50M:** k-simultaneous fresh bindings (k = 2..8) written only through S (demos outside any attention window), read out at high exact-match, with the 4-way control table sharp (full-attention control solves it, window-cut control fails it, native S restores it). That is BDH-CQ's Eq. 1–2 capability minus the proprietary parts, minus ARC visual encoding (use the small-vocab symbolic version per amendment 3, ADVERSARIAL3.md:61-64). Their 96/96 at 150M sets the ceiling; **any k≥2 novel-binding transport at 10–50M under the calibrated recipe would be a floor result the paper does not provide** (their claimed language-regime floor is 10M; the reasoning-regime demonstration is only at 150M — the 10–150M gap is open territory).

**What the brittleness profile predicts for small scale:** expect the same ordering of difficulty, shifted down — (i) dense binding retrieval easiest and possibly achievable; (ii) any composition of two operations, conditional branching on a per-input marker, or extrapolated counts likely at floor even if (i) succeeds — so **do not treat composition/ordering failures at 10–50M as evidence against the architecture**; the 150M native system fails them too (0/72, 1/24, −43.3pp). Conversely, a "supported context" manipulation (one demo at target difficulty) is a cheap diagnostic worth copying: it separates "cannot represent" from "will not extrapolate" (their 0/24 → 13/24 and 19/24 → 24/24 flips).

**Also note:** the 29.5% is a *system* result (candidate construction + ranking + pipeline, all proprietary). Small-scale replications should compare against BDH-CQ's *probe* numbers (rank-one, controlled tasks), not the ARC leaderboard number.

## 5. SOURCE STATUS

- **Verified from the paper itself** (arxiv.org/html/2608.09888, fetched today, multiple targeted passes): title/authors/abstract; Eqs. 1–4 in exact notation; the proprietary-boundary quotes; data-source list; target-is-loss objective quotes; no-inference-time-update quote; 1B–600B scaling-law sentence; all probe numbers in the table above (binding 96/96, ordering 29/36–8/24–1/24, nesting 19/24 & 24/24 supported, composition 72/47/26/0 per 72, rule selection 100→56.7 (−43.3pp, p=9e-9), unseen values 12/40 vs 0/120, pair/task 77.92/59.38, panel 26/40→1/40); pass@1 97/400; pass@2 118/400; 0.85 H200 GPU-s / $0.00070; HIGH/MED/LOW 29.5/27/21; MIN 111/400; competitor costs (GPT 5.6 Luna, HRM, TRM); related-work positioning (Coconut, looped transformers, HRM/TRM). All numbers independently cross-check against ADVERSARIAL3.md:10-30's verified read — full convergence, no contradictions.
- **Residual uncertainty (flagged):** (1) the binding levels behind "96 = 24×4" (probably k∈{2,4,6,8}, not quoted explicitly); (2) the MIN-effort cost figures ($0.00088 vs $0.00265) conflict with the $0.0007 headline in one extraction — accounting basis unclear, possibly extraction noise; (3) MIN vs LOW being distinct settings is my inference from the numbers (111/400 ≠ 21%), not a paper quote; (4) WebFetch summarizes via a small model, so verbatim quotes above carry a small transcription risk, mitigated by multi-pass agreement and the independent ADVERSARIAL3.md read.
- **Not in the paper at all** (confirmed absent, not merely missed): grid encoding/tokenization, S/H dimensions, R values, K, loss functional form, data proportions, token/compute budget for 150M, any code/repo link (the pathwaycom/arc-task-gen repo known from ADVERSARIAL3.md:4 is not referenced), ARC-AGI-2 results (named only as "the next visual-reasoning target"), any mention of BDH-GPU, sparsity measurements, or interpretability claims.

Key repo cross-references: /data/alchemical-rabbit/bdh-attention/ADVERSARIAL3.md (lines 10-30 paper summary, 69-99 revised N2 framing), /data/alchemical-rabbit/bdh-attention/N2_DESIGN.md (stage structure this report feeds).

---

## Code-level architecture analysis
# Code-Level Architecture Analysis: reference BDH vs repo BDH, feeding next-phase design

All line numbers verified against the files as read on 2026-08-15. Empirical numbers marked **[measured]** were computed in this pass (CPU, single context or Monte-Carlo, stated per item); treat them as pilot readings, not results.

---

## 1. MECHANISM WALKTHROUGH — reference forward pass (`/data/alchemical-rabbit/bdh-reference/bdh.py`)

Defaults (`bdh.py:11-18`): `n_layer=6, n_embd D=256, n_head nh=4, mlp_internal_dim_multiplier=128, dropout=0.1, vocab=256` (byte-level). Per-head neuron count `N = 128·256/4 = 8192` (`bdh.py:38,84`); total neurons `nh·N = 32768`.

**Step by step** (B batch, T tokens):

1. `x = ln(embed(idx).unsqueeze(1))` → `[B,1,T,256]`, parameter-free LayerNorm (`bdh.py:90,117-120`).
2. **Level loop, ×6 with one shared parameter set** (`bdh.py:122-144`):
   - `x_latent = x @ encoder[nh,D,N]` → `[B,4,T,8192]`: 32× overcomplete per-head expansion.
   - `x_sparse = ReLU(x_latent)` (`bdh.py:125`): the nonnegative "neuron" code. Serves as **both Q and K** (`assert K is Q`, `bdh.py:58`).
   - **Attention** (`bdh.py:56-74`): phases `= t · freqs`, `freqs[j] = θ^(−2⌊j/2⌋/N)/(2π)`, `θ=2^16` (`bdh.py:21-29,40`) — the `quantize(q=2)` makes adjacent channels share a frequency, as the pair-rotation `rope` (`bdh.py:50-54`) requires. `QR = rope(phases, x_sparse)`, `KR = QR` (same tensor, `bdh.py:69-70`). `scores = (QR @ KR.mT).tril(diagonal=-1)` — **no softmax, no 1/√d scaling, strictly causal** — then `out = scores @ V` with `V = x`, the raw residual stream `[B,1,T,256]` broadcast over heads (`bdh.py:127-131`). Quadratic implementation; mathematically identical to linear attention with state.
   - **The state S**: `out_t = Σ_{s<t} (QR_t·KR_s) V_s = QR_t · S_{t-1}` with `S_t = Σ_{s≤t} KR_s^T V_s ∈ R^{N×D}` per head — reference **8192×256 = 2.10M fast weights per head, 8.39M per level-instance total**, repo 1024×256 = 262k/head. This outer-product accumulator is the paper's fast synaptic state σ; it is purely additive, never decayed, never normalized (in the reference), and read with no nonlinearity between write and read.
   - `yKV = ln(out)`; `y_sparse = ReLU(yKV @ encoder_v[nh,D,N])` → `[B,4,T,8192]` (`bdh.py:132-135`): the retrieved D-dim value is re-expanded into neuron space.
   - **Multiplicative gate** `xy = x_sparse ⊙ y_sparse` (`bdh.py:136`): a nonnegative conjunctive (AND-like) gate — a neuron contributes only if the *current token's* code and the *memory-retrieved* code both activate it. This is the only place current input and retrieved past interact nonlinearly. Dropout is applied here (`bdh.py:138`, p=0.1).
   - Readout: heads concatenated `[B,1,T,32768] @ decoder[nh·N,D]` → `y = ln(yMLP)`; `x = ln(x + y)` (`bdh.py:140-144`). Note the residual stream is **re-normalized every level** — state cannot grow across iterations; "depth" is iterations of a norm-preserving map.
3. `logits = x @ lm_head[D,vocab]` (`bdh.py:146`).

**Where synapses live.** Slow synapses: `encoder`, `encoder_v` (each `nh×D×N`), `decoder` (`nh·N×D`) — shared across all levels (recurrent depth; this is why eval-time depth is a free knob and why the repo's seed-1 12-level accident loaded silently). Fast synapses: the per-level, per-head `S ∈ R^{N×D}` (implicit in the reference, explicit as `BDHState.S` in the repo, plus a denominator trace `z ∈ R^N` in the repo's `denom` arm).

**RoPE on nonnegative codes — the matched-filter mechanics.** For frequency-pair f, query pair (q₁,q₂), key pair (k₁,k₂), all ≥0 before rotation:

  score_f(t,s) = cos(Δφ_f)·(q₁k₁+q₂k₂) + sin(Δφ_f)·(q₁k₂−q₂k₁),  Δφ_f = 2πf(t−s)

i.e. `A_f·cos(2πf(t−s) − ψ_f)` with amplitude `A_f = √(dot² + cross²)` and phase `ψ_f = atan2(cross, dot)`. Consequences:

- **Rotation breaks nonnegativity**: `dot ≥ 0` always (nonneg·nonneg), but the rotated score can be negative. The unrotated model could only ever up-weight; RoPE gives it signed, oscillatory weights — the only source of sign in the whole read path.
- **The total score is literally a filter bank over token offset**: `score(Δt) = Σ_f A_f cos(2πfΔt − ψ_f)`, N/2 distinct frequencies per head. With all ψ_f = 0 the cosines align at Δt=0 → **the default geometry is a recency read**. Learning a read at Δt≈130 requires a linear phase ramp ψ_f ≈ 2πf·130 (mod 2π) across frequencies — a group delay. This is *mechanically* the Phase-6 finding: the counterfactual-position peak tracks the value token at constant offset 128–142 (`ADVERSARIAL_REVIEW.md §4`), i.e. the model learned a delay filter, and it is query-blind because the filter lives in the (q,k) pair geometry, not in content overlap.
- **Sign constraint (hypothesis, untested)**: since `dot ≥ 0`, `ψ_f = atan2(cross, dot) ∈ [−π/2, π/2]`. A full phase ramp needs |ψ| up to π; frequencies whose required phase falls outside ±π/2 must be attenuated (A_f→0, by silencing one pair member) or contribute destructively. Predicts an imperfect, asymmetric band with sidelobes — consistent with the measured asymmetry (0.070 at d≈63 vs 0.860 at d≈195) but not established by it. A per-frequency probe on the trained checkpoints would settle this (§4).
- **Frequency budget**: with θ=2^16, only channels with `2⌊j/2⌋/N < 0.397` complete ≥1 period within a 512-token block — **[measured] 39.8% of channels rotate meaningfully; 60% are quasi-static** (fraction identical at N=1024 and N=8192). So the architecture natively splits code space into a *rotating/positional* subspace and a *quasi-static/content* subspace; the absolute number of channels in each scales with N (407 vs 3260 quasi-static per head).

**Strict causality `tril(diagonal=-1)`** (`bdh.py:73`): no self-attention — position t reads `S_{t-1}`, written before the current token. Read-before-write. Position 0 receives exactly zero attention output (and LN(0)=0 passes through cleanly). Combined with no softmax, there is no competition among stored items at read time: retrieval quality is purely a signal-to-crosstalk ratio in the additive sum (see §3).

---

## 2. DIVERGENCE TABLE — repo `n1/modeling_bdh.py` vs reference `bdh.py`

| # | Item | Reference | Repo | Could it matter? |
|---|---|---|---|---|
| 1 | **`mlp_internal_dim_multiplier`** | 128 (`bdh.py:17`) → N=8192/head (nh=4), nh·N=32768, **25.30M params** (3×8.39M matrices + embed/head at vocab 256) | 32 (`modeling_bdh.py:35`) → N=1024/head (nh=8 in all N2 runs, `n2/train.py:76`), nh·N=8192, **6.65M params** at vocab 705 | **YES — the headline divergence.** All repo experiments ran 4× fewer neurons per model and 8× fewer per head than the reference default; the paper's n≫d claims were never in regime (§3). Repo geometry at mult=128 would be 25.53M (fits a 4090 easily); mult=64 → 12.94M. **[measured]** |
| 2 | `n_head` | 4 default (`bdh.py:16`) | 8 in N1-main/N2 (`run_main.sh`, `n2/train.py:76`) | Mild. Halves per-head N again (1024 not 2048); more heads = more separate S banks but each smaller. |
| 3 | `dropout` | 0.1 on the gate (`bdh.py:15,138`) | 0.0 (`modeling_bdh.py:37`) | Plausible. Gate dropout is the reference's only regularizer; its absence may make the single-frequency-band shortcut easier to overfit. Cheap A/B. |
| 4 | Embedding init | re-init N(0, 0.02) via `_init_weights` (`bdh.py:99,106-107`) | `nn.Embedding` default N(0,1), no `apply` (`modeling_bdh.py:81`) | Minor: post-LN output identical at init (LN is scale-invariant), but gradient scale through LN differs by ~50×; effective embedding LR differs. |
| 5 | `lm_head` | `nn.Parameter (D,vocab)` N(0,0.02) (`bdh.py:95-97`) | `nn.Linear(D,vocab,bias=False)`, default Kaiming-uniform ≈ U(±0.0625) (`modeling_bdh.py:83`) | Minor (init scale ~3×). No functional difference; no weight tying in either. |
| 6 | **Stabilization arms** | raw only | `norm ∈ {raw, denom, elu}`, default **`denom`** (`modeling_bdh.py:38,89-92,129-133`); adds z-state and `out = QS/(Qz+eps)` | **YES.** N1 selected `raw`; N2 trained under `denom` (config default silently used, `n2/train.py:76-77`). Phase 6 documented the swap and that it is not a no-op (Δlogit 22.1). Consequence for next phase: **every N2 BDH checkpoint is a *normalized* linear attention (weighted-average read), not the paper's unnormalized Hebbian sum** — the architecture under test differs from the architecture named. `elu` arm additionally destroys sparsity entirely (`elu+1 > 0` everywhere). |
| 7 | Attention implementation | quadratic, materializes T×T scores in autocast dtype (`bdh.py:73`) | chunked state form, chunk=128, per-chunk **fp32 casts** of q,k,v and fp32 S/z accumulators (`modeling_bdh.py:115-137`) | Mathematically identical for `raw` (verified by Phase 6 to 1e-5); numerically better than reference under bf16. Enables the state API. Not a confound. |
| 8 | RoPE numerics | rotate in v.dtype with fp32 phases (`bdh.py:54`) | cast codes to fp32, rotate, cast back (`modeling_bdh.py:189,222`) | Negligible. |
| 9 | `freqs` buffer | `torch.nn.Buffer` (persistent) (`bdh.py:39-41`) | `register_buffer(..., persistent=False)` (`modeling_bdh.py:84-86`) | Checkpoint contents only — and an *asset*: freqs can be replaced at load time for eval-time θ surgery (§4). Same θ=2^16, same quantization. |
| 10 | Positional frame of `forward` | n/a (always full sequence from 0) | `r_phases = arange(T)` with **no position-offset argument** (`modeling_bdh.py:187-188`); only `step()` takes `pos` (`:217`) | Already documented as Phase-6 defect (a) — the root of the 0.792 mis-measurement. Still unfixed in the module; any new eval must use `step()` or an offset-aware forward (`review/attack_phase.py:fwd_at`). |
| 11 | State/eval API | none | `BDHState`, `write=False` read-only forward (`:191-196`), `step(tok,state,pos)`, `attend_step(delta=True)` Infini-style delta write (`:145-173`, requires denom) | Pure additions; the enabling machinery for §4. |
| 12 | Vocab | 256 bytes | 705 words (`n2/data.py`) | Task-specific; fine. |
| 13 | Training recipe | constant LR 1e-3, wd 0.1, **no grad clip, no schedule**, batch 32×512, 3k steps, `torch.compile` (`train.py:41-46,94-96`) | LR 2e-3 cosine + warmup, clip 1.0, wd 0.1, batch 16×512, 12k steps, **masked loss** (`n2/train.py:89-118`) | Different optimization regime entirely; irrelevant for architecture claims but relevant when quoting "reference behavior". |
| 14 | GPT control (`n1/modeling_gpt.py`) | — | learned absolute `wpe` (`:78`), pre-LN, GELU MLP 4×; `config.dropout` stored but **never applied** (`:34`); per-layer window mask (`:45-48`) | Positional-encoding mismatch and window-control flaw already documented by Phase 6; the dead dropout knob is new (§5). |

---

## 3. THE N-DIMENSION QUESTION

**Regime gap.** Paper/reference: N/head = 8192 vs D = 256 → n/d = 32 per head (32768 neurons total). Repo: N/head = 1024 → n/d = 4 (8192 neurons total). Every repo experiment ran at 1/8 the per-head neuron count the reference ships with.

**What the repo model actually looks like inside** **[measured, single 3-fact context, N2 seed-0 checkpoint, CPU]**: `x_sparse` is **22–30% active** per level, `y_sparse` ~27%, and the gate `x⊙y` is **3.2–6.7% active**. The paper's "~5% sparse activations" holds here only for the *product* gate — and 25%×27% ≈ 7% is what independent random supports would give, so there is no evidence of learned co-selectivity beyond chance at this scale. The codes themselves are dense-ish. (One context, one seed — treat as pilot.)

**Why high n matters, quantitatively:**

- **Dense nonneg codes never decorrelate with N.** Random ReLU(N(0,1)) codes have mean cosine ≈ 0.318 *independent of N*; only the fluctuation shrinks (±0.023 at N=1024, ±0.008 at N=8192) **[measured, MC]**. So for dense nonnegative codes, crosstalk in a `Q·K` read is a large *coherent positive bias*, not zero-mean noise, and raising N alone buys almost nothing. **Sparsity is what buys separation**: a-active binary codes overlap by a/N in expectation — 0.0498 at N=1024 vs 0.0062 at N=8192 for a=51 **[measured]**.
- **Hebbian storage capacity of S.** Reading item i from `S = Σ_j k_j v_j^T`: signal ≈ a·v_i; crosstalk from M−1 other items ≈ M·(a²/N)·v̄ — and because codes are nonnegative *before rotation*, crosstalk sums **coherently (∝M), not ∝√M**; RoPE's signed components restore only partial cancellation. Signal exceeds crosstalk while **M ≲ N/a**. Two corollaries:
  - At *fixed proportional* sparsity ρ: M* ≈ 1/ρ regardless of N — no high-n advantage.
  - At *fixed absolute* active count a (what monosemantic feature codes give): **M* scales linearly in N** — a≈51 gives ~20 items/head at N=1024 vs ~160 at N=8192.
  - The repo's measured operating point (ρ≈0.25 ⇒ a≈256 at N=1024) predicts **M* ≈ 4 items/head** — small enough that the observed K=2 collapse is what naïve capacity math predicts, *independent of any training-recipe critique*. This is directly testable at eval time (§4, capacity probe).
- **Monosemanticity is pigeonholed at mult 32.** The N2 task alone has 705 vocab items plus a 62-key × 400-nonce binding space; at 1024 neurons/head, neurons must superpose features by counting. The paper's monosemanticity claims (never probed, per Phase 6) live where n exceeds the active feature set by orders of magnitude.
- **Positional/content bandwidth competition.** The rotating (period < 512) fraction of channels is ~40% at any N, so per head the repo has ~407 phase-useful channels and ~617 quasi-static ones, vs 3260/4932 in the reference geometry. The Phase-6 phase-band shortcut consumes the rotating subspace; content addressing needs the quasi-static one. At N=1024 the two uses compete 8× harder per head. A concrete, cheap hypothesis for next phase: **the phase-band-instead-of-content outcome is partly an n-starvation effect**, and mult=128 (25.5M, same 4090, ~4× step cost) under a distance-randomized recipe is the single most informative training run available.

Uncertainty flags: the coherent-crosstalk argument ignores the denom normalization (which rescales but does not decorrelate), LN between write and read, and the learned (non-random) code geometry; treat N/a as a scaling law, not a point prediction.

---

## 4. EVAL-TIME KNOBS on existing checkpoints (no retraining)

**Usable checkpoint inventory** **[verified: loaded, args + param counts]**:

| Checkpoint | Model | Config | Notes |
|---|---|---|---|
| `results/n2/ckpt_bdh_k1_cont_f12-16_s0.pt` | BDH 6.65M | 6L×256, nh=8, mult 32, **denom**, 12k steps | no `n_layer` in saved args (pre-bug); the program's positive |
| `results/n2/ckpt_bdh_k1_cont_f12-16_s1.pt` | BDH 6.65M | same; saved args **falsely say n_layer=12** | trained at 6; use 6 |
| `results/n2/ckpt_gpt_k1_cont_f12-16_s0.pt` | GPT abs-pos 9.96M | 12L×256, 12k | undertrained control |
| `results/n2/ckpt_gpt_wide384_f12-16_s0.pt` | GPT abs-pos 22.01M | 12L×384, 12k | "25M" pilot |
| `results/n2/ckpt_gpt_k1_f0-0_s0.pt`, `_k1_f20-30_`, `_k2_f0-0_` | GPT | stale/overwritten (Phase 6: k2 file holds a positional-mode model; f0-0 predates vocab change) | **avoid** |
| `results/review/G2_gpt_abs36k_final.pt` | GPT abs-pos 9.96M | 36k steps | converged control, EM 1.0 in band |
| `results/review/G3_gptrope_final.pt` | RoPE-GPT 9.83M | 12L×256, θ=1e4, 12k | converged RoPE control |
| `results/n1/main/ckpt_bdh_raw_s{0,1,2}.pt` | BDH 6.42M | 6L×256, nh=8, mult 32, **raw**, byte-vocab 256, block 1024 | only **raw-arm** trained BDHs in the repo — the sole checkpoints matching the paper's unnormalized state |
| `results/n1/main/ckpt_gpt_none_s{0,1,2}.pt`, `_w128_s0` | GPT 6.70M | 8L×256, byte vocab | n1 task |
| `results/n1/ckpt_bdh_{raw,denom,elu}_s0.pt`, `ckpt_gpt_none_s0.pt` | 1.64M / 0.92M | 4L×128 smoke models | probably too small to bother |

**Knobs the code already exposes:**

1. **Recurrent-depth sweep** — weights are shared across levels, so `for level in range(L)` runs at any L by loop-bound (or a config copy). Run L ∈ {1..24} on the N2 BDH checkpoints, measure EM/loss vs L. The seed-1 accident already showed depth changes behavior (0.605 vs 0.345 before the frame fix). Directly probes BDH-CQ's "iterative latent read" story on a 6.65M model for free.
2. **Counterfactual RoPE frame** — `review/attack_phase.py:fwd_at(m, idx, state, pos0)` re-derives phases with an offset. Extensions: (a) **per-frequency ablation** — zero the sin term (unrotate) for channel subsets to localize which frequencies carry the delay ramp, testing the ψ∈[−π/2,π/2] sign-constraint hypothesis of §1; (b) **θ surgery** — `freqs` is a non-persistent buffer (`modeling_bdh.py:84-86`), replaceable at load; rescaling θ dilates all periods and should shift the band multiplicatively if and only if the address is pure phase.
3. **State surgery via `BDHState`** — per-layer S/z are plain tensors: (a) zero/reset S at level ℓ only → which level's fast weights carry the binding; (b) **state transplant**: run context A, carry `state` into a forward over context B's query → does the binding travel with S or with the residual stream (sharpens Phase-6's one surviving contrast); (c) γ·S scaling → dose-response of the read; (d) **capacity probe**: write M facts at controlled positions, read each back at its own band via counterfactual query positions (sidestepping query-blindness), plot EM vs M against the M* ≈ N/a prediction of §3. This measures interference-free storage on the *existing* 6.65M model and calibrates what mult=128 should buy.
4. **Read/write separation** — `forward(..., write=False)` (`modeling_bdh.py:191-196`) freezes the state during the query; `attend_step(..., delta=True)` (`:145-173`) does Infini-style delta writes `S += K^T(V − retrieved)` at generation. The delta path asserts `denom`, which the N2 checkpoints are — so **eval-time delta-rule K=2 interference tests need no retraining**. Caveat: the model never trained under delta writes; a null result is uninformative, a positive is strong.
5. **Sparsity/monosemanticity battery** — activation statistics and per-neuron selectivity over the 62-key × 400-nonce grid on n2 checkpoints; minutes of compute; fills the "never probed" hole named by Phase 6. The n1/main **raw** checkpoints additionally let this be done on an unnormalized-state model (different task/vocab, so within-model probes only).
6. **`norm` swap at eval** — `config.norm` is read at call time (`codes`, `attend`); the denom↔raw swap on trained weights is known non-null (EM 1.000→0.720); freezing z isolates the denominator's role.
7. **GPT contrasts** — `G3` supports the identical counterfactual-position sweep (shift `t` in `build_rope`, `review/gpt_rope.py:30-34`); `G2` supports `wpe` index shifts (done in review, ≤0.031). Any BDH state-surgery finding needs the "RoPE-geometry-only" control run on G3 with matched context truncation.

---

## 5. BUGS / SMELLS not already in `ADVERSARIAL_REVIEW.md`

1. **`review/train2.py` reproduces the very depth-recording bug the review documented.** The BDH branch hard-codes `n_layer=6` (`train2.py:73-75`) while `vars(args)` with default `--n-layer 12` is saved into both `_best.pt` and `_final.pt` (`:122-126`). Latent today (no BDH checkpoints under `results/review/`), but any future `--model bdh` run through this trainer mints another checkpoint that lies about its depth.
2. **`n2/train.py` BDH branch also ignores `--n-embd`** (`n2/train.py:76-77`) — same family as the documented `--n-layer` bug. A "wide BDH" scaling run through this trainer would silently train at 256 while recording 384. Fix before any next-phase width sweep.
3. **Four dead token ids in the vocab.** `TEMPLATE_WORDS` contains duplicates (`what`, `progress`, `was`, `comment`; `n2/data.py:15-33`), and `Vocab.size` counts them (`data.py:66-76`): V.size=705 but only 701 reachable ids; ids {8,20,66,76} have no `itos` entry and embeddings that never receive input **[measured]**. Harmless to results (their lm_head columns are gradient-suppressed) but "705" overstates the vocab and any code iterating `range(V.size)` over `itos` will KeyError. Nonce collision with real words is possible in principle under the CV-pattern generator (`gate`, `fire`, `beta` all match) but did not occur for either seed pool **[measured: zero collisions]**.
4. **`n1/modeling_gpt.py` dropout is a dead knob**: `config.dropout` is stored (`:34`) and never applied anywhere in the module — no `nn.Dropout` exists. Currently harmless (default 0.0) but a future regularization A/B via this config would silently do nothing. `generate_from`'s `offset` parameter is likewise dead (`:99-102`).
5. **Streamer window sampling is overlap-heavy and tail-biased** (`n2/data.py:191-205`): each batch draws B random starts from a buffer only marginally larger than B·T, then drops exactly B·T from the front. Windows within a batch can overlap almost entirely (duplicated gradient), and tokens near the buffer tail are systematically under-sampled and can reappear next batch. Not a correctness bug; a mild i.i.d. violation shared by all arms — but it means "12k steps" is fewer unique tokens than it appears, relevant when arguing convergence budgets.
6. **The read-only forward still pays full write cost**: `write=False` deep-copies all per-level states and runs `attend`'s complete `S`/`z` update arithmetic on the clones (`modeling_bdh.py:191-198`) just to discard them. Correct but doubles state memory and wastes the update FLOPs on what next phase will make a hot path; a `no_write` flag in `attend` is a 5-line fix. (Similarly cosmetic: `r_phases` is recomputed identically in each of the 6 levels, `modeling_bdh.py:187-188`; `fact_tokens` is called twice per fact, `n2/data.py:124`.)
7. **`denom` eps operates at the wrong scale.** `eps=1e-3` (`modeling_bdh.py:40`) is added to a denominator `Q·z` that is an *unnormalized fp32 sum over up to T·a activations* — O(10²–10³) mid-sequence but ~0 for the first tokens after a state reset, where the read becomes 0/eps-amplified noise. Any next-phase experiment that resets or transplants state mid-sequence will hit this regime; worth a scale-aware eps or a minimum-occupancy guard.
8. **Reference-repo trainer nit** (upstream, informational): `train.py:107` accumulates `loss_acc += loss` as a live tensor across `LOG_FREQ` steps, retaining autograd metadata between logs; also no grad clipping and constant LR, so quoting "reference training behavior" against the repo's recipe compares optimizers as much as architectures.
9. **Interpretation smell, one line**: the only trained checkpoints of the *unnormalized* (paper-faithful, `raw`) BDH in the entire repo are the three n1/main byte-level models; every N2 conclusion — positive and negative — is about the `denom` variant. Next phase should either train the raw arm on the N2 task or state that the object under test is normalized linear attention.

---

## Residue & instruments
# Residue & Instrument Synthesis — bdh-attention after Phase 6

Repo: `/data/alchemical-rabbit/bdh-attention` @ `ddf8ea0` (branch `fable-third-pass`). Authoritative source: `ADVERSARIAL_REVIEW.md` (Phase 6). All `*.pt` checkpoints are **gitignored** — they exist only on this machine's disk; logs/`.txt`/`.jsonl` are tracked.

---

## 1. SURVIVING CLAIMS LEDGER

### (a) Facts about BDH-the-architecture

| # | claim | evidence |
|---|---|---|
| A1 | **The recurrent state is a genuinely good store.** Information written at t=5 is still recoverable after ~290 tokens of filler if the query is read at the right RoPE position; best-position rescue: 1.000 @ filler 4 & 14, 0.72–0.91 @ 30, 0.562 @ 45 — so the store also erodes (read-out is the *dominant* failure at moderate distance, not the only one). | `ADVERSARIAL_REVIEW.md` §7; `results/review/phase_sweep.txt` |
| A2 | **Information reaches the query through the recurrent state, not the local stream** — the one D contrast that survived untouched: bdh-full[true-pos] 1.000 (200/200) vs bdh-reset 0.025 vs bdh-nofact 0.000, both seeds. | review §3 corrected table; `results/review/table_seed0.txt` §B |
| A3 | **Both seeds reach 200/200 at the trained distance** once the query is read at its true position and seed 1 at its true depth (6, not 12). Off-band the seeds still separate (filler 1: 0.455 vs 0.185; filler 4: 0.190 vs 0.020), and seed 1's address is only partially relative (slid-episode EM 0.20–0.37 vs seed 0's 1.000 everywhere — `results/review/relative_address.txt`). | review §3; `table_seed0.txt`, `table_seed1_corrected.txt` |
| A4 | **The learned address is a relative RoPE phase band.** Counterfactual query-position sweep: accuracy is a function of position, not distance (filler 4 s0: 0.281 true vs 1.000 at pos 110); peak centroid moves with the fact (value at abs 5/100/196 → peak 143/234/320, constant offset 128–142). Band: 0.070 @ d≈63, 1.000 @ d≈120–157, 0.860 @ d≈195, 0.015 @ d≈234; survives fixed total length ~385 → distance, not length. | review §4; `phase_sweep.txt`, `relative_address.txt`, `mech_seed0.txt` |
| A5 | **The read is query-blind**: wrong-key probes 1.000 (200/200); sweeping the queried noun over all 62 alternatives changes the argmax **0/2976** times. | review §4; `table_seed0.txt` §D |
| A6 | **Out of band the model emits a learned unconditional nonce prior** — a nonce *not in context* (150/150 at filler 30). The "P(y\|x,ctx)→P(y) retreat" is a general K=1 miss-mode, not a K=2 pathology. | review §4; `results/review/instruments.txt` part 3 |
| A7 | **`denom` vs `raw` stabilization is not a numerical no-op on trained weights**: max \|Δlogit\| 22.1; EM 1.000 → 0.720 when swapped at eval. (N2 silently switched from N1's selected `raw` to `denom`.) | `instruments.txt` part 2; review §6 "other verified defects" |
| A8 | **Split-state read at the true position == single forward** exactly (max \|Δlogit\| ≈ 1e-5, rel 4e-7); the repo's own unused `BDH.step(tok, state, pos)` API (`n1/modeling_bdh.py:208`) is the correct read. Chunked prefill == recurrent path (proven in N1). | review §3a; `N1_RESULTS.md` header |
| A9 | **Actual model sizes**: BDH is 6.65M (n_layer=6 recurrent iterations, D=256, nh=8, mult=32), never param-matched to the 9.96M GPT; "25M-wide" is 22.01M. BDH trains ~6× slower per step (12k steps: 3578 s vs 591 s — `results/n2/train_bdh_k1_f12-16_s0.jsonl` vs `train_gpt_k1_f12-16_s0.jsonl`). | review §6 |
| A10 | **Negative space**: nothing here shows plasticity/Hebbian accumulation is an active ingredient in anything; and BDH's headline paper claims — sparse positive **monosemantic** activations, synapse-level memory — were **never probed** in this program at all. | review §7 |

### (b) Facts about the training recipe / task design

| # | claim | evidence |
|---|---|---|
| B1 | **A fixed fact→query distance (filler 12–16 sentences) makes a positional band-pass filter sufficient**; both architectures learn positional addressing *instead of* content addressing. "Query-conditioned selection is the missing primitive" survives, strengthened and mechanized. | review §6 ledger, §7 |
| B2 | **Positional encoding governs acquisition speed, not achievable behaviour**: RoPE GPT (9.83M) gate 1.0 by step 6000, clean EM 1.000; the shipped abs-pos control reaches 1.000 at 36k steps with a *broader* distance profile (f=8 0.995, f=30 0.840) and equal query-blindness (wrong-key 1.000); at 12k it was simply undertrained (0.005–0.030 everywhere). | review §5; `results/review/clean_comparison_with36k.txt`, `G2_gpt_abs36k.jsonl`, `G3_gptrope.jsonl` |
| B3 | **Answer-only masking works as designed (A3-2 holds)**: answers ≈1.02–1.08% of loss-carrying tokens, but filler saturates at ~0.271 nats vs ln(64)=4.159 for answers → answers carry 4.3–12.6% of masked loss, 25–53% of gradient magnitude. | review §6 ledger; `results/review/mask_audit.txt` |
| B4 | **100% answer loss does NOT accelerate acquisition** (0.031 @ 12k): filler LM episodes are scaffolding, not merely dilution. | review §5; `G1_gpt_answeronly.jsonl` |
| B5 | **The K=1 calibration lever is real but acquisition is stochastic**: L1b gate 0→1.0 by 3k, yet an identical-config, identical-seed twin (`results/n2/L1.log`) sits at gate 0.0 through 4k steps with loss within 0.0001 at step 3000. | review §6 ledger "reverses"; `results/n2/L1.log` |
| B6 | **Positional K=2 selection is learnable at 10M** (published 0.75–0.875; review re-score 1.000, 80/80 — review-attested, raw output not found under `results/review/`). Content/symbolic K=2 failures survive only as prose (checkpoints overwritten, see §4) and are weakened by a task-design flaw: for k=2 the only derangement is the swap, so every K=2 episode is probe₁→fact₂ — **the task never required content addressing**. | `N2_RESULTS.md` localizers; review §6 ledger rows |
| B7 | Phase 2: **consumption is zero on a frozen competent model** (EM 0.000, all β) — holds; but the "stores and content-addresses" half falls (see §2). One probe form retains real addressing under budget: reform-cap, median rank 2, 8/16. | `RESULTS.md`; review §6 ledger |
| B8 | N1: at 6.4M/64M byte-tokens with a 50%-diluted LM objective, **neither architecture acquires binding ICL even with facts adjacent** while the surface dict scores 0.44–0.93 — a curriculum result, prerequisite-failure classification correct. | `N1_RESULTS.md` final verdicts |
| B9 | **Held-out-nonce evaluation is structurally dead in the committed recipe** (see Recipe Card trap): held-out EM 0.000 for *every* model by construction; held-out mean rank ~410. | `table_seed0.txt` §E; review §8.3 |
| B10 | BDH-CQ context (unchanged by Phase 6): positives at 150M, task-specific supervision, trained iterative latent reads, update rule proprietary; brittle profile (order>5 → 1/24, some compositions 0/72, unseen params 0%). "No filler dilution" for CQ is *asserted, not sourced*. | `ADVERSARIAL3.md` §1; review §6 ledger |

### (c) Methodological lessons

| # | lesson | evidence |
|---|---|---|
| C1 | Fixed step budgets convert acquisition-speed differences into fake capability differences; compare at convergence. D = converged BDH vs unconverged transformer. | review §5 |
| C2 | Instrument defects can *suppress* as well as inflate; all three harness defects ran against the repo's own positive, and "seed-fragile" answered bugs, not the model. | review §3 |
| C3 | Honest reporting ≠ sound instruments: both published D tables reproduce **cell-for-cell** and still measure the wrong physical quantity. | review §2 |
| C4 | Argmax EM hides the most informative behaviour (prior fallback); score the emitted distribution. | review §8.5 |
| C5 | Positive-control gating (N1's gpt-full=0 at zero filler) prevented an invalid negative — the pattern to keep. The same standard applied to D would have reclassified it too. | `N1_RESULTS.md`; review §6 ledger |
| C6 | Checkpoint/log path hygiene is scientific infrastructure: four runs shared one checkpoint path; the program's only positive number existed nowhere under `results/`. | review §8 housekeeping |
| C7 | Pre-registration preceded results and the stop rule was disclosed, but post-stop configurations produced ladder rungs carried into README/CHRONOLOGY without protocol status. | review §6 ledger |
| C8 | Verify provenance claims against sources: "10M floor honours Pathway" is not in the BDH paper; BDH-CQ's recipe is proprietary. | review §6 ledger |
| C9 | Adversarial reviews need their own refutation pass: 4 of the review's 9 empirical claims came back corrected. | review §9 |

---

## 2. DEAD CLAIMS — do not rebuild on these

1. **"Persistent single association (transport)"** — it is not an association: wrong-key 1.000; 0/2976 argmax changes under full key sweep; a bare `is` returns the stored nonce. (review §4)
2. **"The K=1 algorithm is recency"** — falsified; whichever fact sits at the trained offset wins regardless of order (older-farther fact wins at 0.995 when in-band; flips when the newer one is moved in). (review §4; `mech_seed0.txt` T2)
3. **"Full attention cannot transport beyond the window at 10–25M"** — falsified twice: RoPE GPT 1.000 by 6k steps; the repo's own abs-pos control 1.000 at 36k with a *broader* profile. (review §5)
4. **"Seed-fragile at 10M"** — artifact of the pos-0 query read plus seed 1 running at 2× trained depth. (review §3)
5. **"gpt-win is a window control"** — the W=128 mask is applied per layer (`n1/modeling_gpt.py:45-48`): 12×128 = 1536-token receptive field vs ~139-token contexts. (review §6 ledger)
6. **"The D control failed for want of capacity or mechanism"** — it failed for want of steps. (review §6 ledger)
7. **"K=2 collapse is K=2-specific"** — it is the general out-of-band prior fallback; and the K=2 task never required content addressing (derangement = swap). (review §6 ledger)
8. **Phase 2 "the memory stores and content-addresses incl. reformulated queries"** — diagnostic ran at `kv_budget=None` (`run_e1_dev2.py:30`); under the 512 budget: median rank 24–26 of 227, rank-1 1/16 and 0/16, at the non-target null (25.0/26.5). Exception: reform-cap. (review §6 ledger)
9. **"Gate 0→1.0 by 3k steps" as a reliable lever** — unreported twin at 0.0 across nine evaluations (`results/n2/L1.log`).
10. **"BDH 10M", "25M-wide", "param-matched"** — 6.65M, 22.01M, never matched. (review §6)
11. **"The 10M scale floor honours Pathway"; "BDH-CQ: the target IS the loss, no filler dilution" as sourced facts** — unsourced/false. (review §6 ledger)
12. **"~1% answer loss share is a dilution defect"** (the review's own first draft) — reversed: A3-2 implemented as pre-registered; 100%-answer loss doesn't accelerate (B4).
13. **Implicit everywhere: "plasticity is the active ingredient"** — never shown; the operative variable is the phase geometry of the Q=K read, and even that only governs acquisition speed. (review §7)

---

## 3. RECIPE CARD (the exact working N2+review recipe)

**Vocab** (`n2/data.py:64-82`): `["<pad>","<eos>"] + TEMPLATE_WORDS + KEY_NOUNS(62) + PUNCT(5) + _nonces(400, seed=1234)` → base 577 ids (`V.size` counts duplicate template words; a few ids are dead). Commit `fcc7302` added 8 template strings (`first second what = alpha beta gamma delta`) for positional/symbolic modes → **V.size 697 → 705**; any checkpoint predating it needs the `OldV` shim (in `n2/analyze_collapse.py`, used by `review/attack_l1.py`). Nonces: 2–3 CV syllables from 14 consonants × 5 vowels. Then 128 **eval nonces** (`_nonces(400, 9999)`, collision-filtered) appended at ids 577–704.
**⚠ eval_nonces trap**: `Streamer` draws training values only from `_nonces(400,1234)[:nonce_n]`; with `--nonce-n 64` the 128 eval-pool embeddings receive **no gradient ever** → held-out EM is 0.000 by construction for every model (`table_seed0.txt` §E; held-out mean rank ~410). Hence all gates ran `--gate-pool train`. To have a real held-out axis: hold out *pairings*, draw values from a pool that trains (review fix #3).

**Episode formats** (`n2/data.py`):
- *recall*: k× fact `the word for <key> is <val> .` (7 tok) → filler_n sentences from the fixed 13-sentence office-prose pool (7–11 tok, mean 9.46) → probes in deranged order (k>1): query is 50/50 `the word for <key> is` (5 tok) / `what is the word for <key> ? answer :` (9 tok) → **single answer token, the only mask=1 position** → `<eos>`.
- *positional*: facts as above; query `what was the first|second veldran word ? answer :`.
- *symbolic*: facts `<sym> = <val> .`, sym ∈ {alpha,beta,gamma,delta}; query `<sym> ?`.
- *LM episode*: 4–16 filler sentences, full loss. Stream = 50% recall / 50% LM, packed flat; batches are random T-windows over the buffer (episodes straddle windows).

**Loss** (`n2/train.py:109-114`): per-token CE × mask / mask-sum, bf16 autocast, grad clip 1.0. Answer share ≈1.0–2.1% of loss tokens by stage but 25–53% of gradient magnitude (`mask_audit.txt`).

**Models**: GPT nanoGPT-style, n_layer=12, n_embd=256, n_head=8, block=513, learned `wpe` → 9.96M; `window=W` = per-layer hard causal mask (**not** a context window — dead claim #5). BDH (`n1/modeling_bdh.py`, jploski port): **n_layer hard-coded to 6** in `n2/train.py:76` (BDH ignores `--n-layer`; `vars(args)` still records 12 → the seed-1 depth trap), D=256, nh=8, mult=32, `norm=denom` (silent switch from N1's `raw`; not swappable at eval, A7) → 6.65M. RoPE control: `review/gpt_rope.py`, 9.83M.

**Optimizer/schedule**: AdamW lr 2e-3, β=(0.9,0.95), wd 0.1; warmup min(200, steps/10); cosine to 0.1×lr floor; batch 16 × T 512.

**D configuration** (`n2/run_l1f2.sh`, `run_d2.sh`): `--k 1 --filler-lo 12 --filler-hi 16 --nonce-n 64 --gate-pool train --steps 12000` (~98M tokens). **Distances**: filler 12–16 sentences ≈ 113–151 filler tokens; fact→query-end distance ≈ 119–157 (measured d≈139 at filler 14, `mech_seed0.txt`); stored keys carry RoPE phases ~129–151 vs a position-0–4 query under the buggy read (review §3a). Learned band ≈ d 120–157 (A4).

**Gate protocol**: upstream `gate_eval` (`n2/train.py:24-42`) feeds the **whole episode** — each recall episode ends `[query, answer]` per probe, so the answer is in-context after a verbatim query copy (leak). n=8, seed 777. Empirically it *suppresses* BDH (clean−leaked: −0.405 s0, −0.820 s1) and leaves GPT unchanged (`instruments.txt`). **Working protocol** (review): context = facts+filler only, probe appended, answer never in context, n=32 (`review/train2.py` gate call, `eval_clean.py`, `attack_d.build_ep`); read the BDH query at its true absolute position (`BDH.step(tok,state,pos)` or `bdh_forward_at(..., pos0=len(ctx))`, `review/attack_d.py:37-56`) or just run one forward over the concatenation (identical, A8).

**Wall-clock (this 4090, from committed `dt`)**: GPT 10M 12k steps ≈ 10 min; wide 22M ≈ 25 min; BDH 6.65M ≈ 60 min; RoPE GPT with n=32 gates ≈ 40 min; abs-pos 36k ≈ 76 min; entire review measurement suite `review/run_all.sh` ≈ 25 min.

---

## 4. INSTRUMENT TRUST TABLE

| instrument / artifact | status | notes |
|---|---|---|
| `n2/eval_table.py` + `ckpt_{bdh,gpt}_k1_cont_f12-16_s0/s1.pt` | **reproduces, but do not trust the number** | Both published D tables reproduce cell-for-cell (review §2). Instrument reads the query at RoPE pos 0–4 (`eval_table.py:102` + `modeling_bdh.py:187` bare `arange(T)`) and reads BDH depth from ckpt args (`:77`) → seed 1 runs at 12 levels. Use `review/attack_d.py` (`--n-layer 6`, true-pos read) instead. |
| `ckpt_bdh_k1_cont_f12-16_s1.pt` | **usable with override only** | args record `n_layer: 12` for a 6-level model (commit `b481d6b` wired `--n-layer` to GPT only; `train.py:134` saves `vars(args)`); weight sharing loads silently at any depth. |
| `ckpt_gpt_k2_f0-0_s0.pt` | **broken** | Written by four runs (L2, L2b, posK2, symK2 — filename lacked mode); now holds a positional-mode model. K=2 factorial (`n2/eval_factorial.py`) and collapse (`n2/analyze_collapse.py`) **fail on committed checkpoints**; those numbers survive only as prose. |
| `ckpt_gpt_k1_f0-0_s0.pt` | **usable with OldV shim** | Predates 697→705; `review/attack_l1.py` carries the shim and reproduces the distance-decay/wrong-key behaviour. Note `L1.log`'s twin run also wrote this path. |
| upstream gate numbers in all `results/n2/*.log`/`.jsonl` | **biased instrument** | Leaked copy-task gate, n=8; suppresses BDH by up to −0.82, GPT unchanged (`instruments.txt`). Trend information only. |
| `gpt-win` condition anywhere | **not a window control** | per-layer mask → 1536-token receptive field. |
| `review/*.py` + `review/run_all.sh` | **reproduces** | Every review number; outputs committed as `results/review/*.txt` (+ `.jsonl`/`.log` for G1–G3). Last step needs `G3_CKPT`. |
| `G3_gptrope_final.pt`, `G2_gpt_abs36k_final.pt` | **on disk, not in git** | All `*.pt` gitignored (`review/README.md`); present locally under `results/review/`. |
| `ckpt_gpt_wide384_f12-16_s0.pt` | **caution** | `A_pilot_wide.log` last line says it saved to `ckpt_gpt_k1_cont_f12-16_s0.pt` (path collision with the 10M control); current `cont` file is verified 256-wide/9.96M by `attack_d` printout, so the wide model was evidently moved by hand. Verify `args` on load. |
| results for the D positive under `results/` | **absent upstream** | `eval_table.py` prints to stdout only; the corrected record lives in `results/review/table_seed0.txt` etc. |
| `results/n2/L1.log` vs L1b | **evidence of stochastic acquisition** | identical config+seed twin at gate 0.0 through 4k steps. |
| Phase-2 rank diagnostic (`run_e1_dev2.py`) | **broken as run** | `kv_budget=None` (line 30) — measured full attention. Budgeted re-run in review ledger. |
| review's positional-localizer re-score (1.000, 80/80) | **review-attested** | asserted in review §6 ledger; I found no raw output file for it under `results/review/` — flag before reuse. |

---

## 5. OPEN THREADS AS PROPOSED IN-REPO

### Review §8 — five fixes (gating housekeeping: width/depth/mode in ckpt filenames; commit eval outputs)

| fix | what it tests | status | 4090 cost |
|---|---|---|---|
| 1. **Randomize the fact→query distance** per episode (wide filler range) | Whether *any* K=1 result survives once a phase-band read stops paying — invalidates or rescues every K=1 claim; the single highest-leverage change | One-line change to stage `filler`; not run | BDH ~1 h + GPT ~10 min + RoPE ~40 min per seed at 12k steps; ×2 seeds ≈ 3–4 GPU-h |
| 2. **Compare at convergence; match positional encoding** | Acquisition-speed vs capability; the 36k caveat (cosine stretched with steps) needs a step-matched LR-matched sweep | RoPE control done (`gpt_rope.py`, G3); abs-pos 36k done (G2) with the LR caveat | sweep {12k, 24k, 36k} × fixed schedule ≈ 4–6 GPU-h |
| 3. **Make held-out vocabulary emittable** (hold out *pairings*; values from a trained pool) | Real generalization measurement — currently held-out EM ≡ 0 | Not implemented; small `data.py` change, then retrain affected runs | retrains at 10–60 min each |
| 4. **Real window control** (model *trained* under a true window) | A floor condition that actually floors — `gpt-win` never did | Not run | ~10 min (GPT) per run |
| 5. **Score the emitted distribution, not argmax** (prior-fallback detection per probe) | The most informative behaviour is invisible to EM | Machinery partially exists (`analyze_collapse.py` KL apparatus, needs de-shimming) | eval-only, minutes |

### CHRONOLOGY §7 — three next experiments

| exp | what it tests | status after Phase 6 | 4090 cost |
|---|---|---|---|
| 1. **K=2 content addressing at 25–50M, wide-vs-deep** | Emergence of query-conditioned selection — "the true BDH working-memory claim test" | Untouched — but the review adds two preconditions: the K=2 task as designed never required content addressing (derangement = swap → use k≥3 or non-swap probe orders), and distance must be randomized first (fix #1) or the shortcut recurs | 22M GPT ≈ 25 min/12k run; a 2 shapes × 2 seeds × ladder grid ≈ 4–8 GPU-h; 50M ≈ ×2–3; BDH arms ~6× GPT per step |
| 2. **Robust persistence at scale (seeds × scale)** | Stabilizing the transport rung | Largely **mooted/reframed**: both seeds are already 200/200 at trained distance; the live question is off-band/distance-randomized persistence and the seed-dependent relative-vs-absolute address (`relative_address.txt`) | ~1 h per BDH seed |
| 3. **BDH-CQ latent-iteration axis** (fixed S, vary R, transformations) | Trained iterative reads H_{r+1}=F_θ(H_r,S); expected brittle profile | Gated on 1; not started; needs new architecture code | engineering-dominated; ≥ several GPU-h |

### ADVERSARIAL3 §4 — two axes

- **Axis 1 (memory capability under a calibrated recipe)** — "does native BDH's S carry arbitrary bindings beyond local context, with gpt-full ≫ gpt-win ≈ bdh-reset vs bdh-full". *Status*: executed as N2/D, but Phase 6 shows the recipe admitted a positional shortcut and the controls were unconverged/miswindowed — **the axis-1 test in valid form has still never been run**. Valid form = fixes #1–#4 combined: distance randomized, convergence-matched RoPE-matched control, emittable held-outs, trained-window floor. Full valid table ≈ 6–10 GPU-h.
- **Axis 2 (latent computation, BDH-CQ style)** — conditional on axis 1; untriggered. Same as CHRONOLOGY exp 3.

**Uncertainty flags**: cost figures extrapolated from committed `dt` fields on this box; the positional-localizer 1.000/80 re-score is review-attested without a committed raw output; the wide-384 checkpoint's save-path collision means any future load of `ckpt_gpt_wide384_f12-16_s0.pt` should verify recorded `args`; "~129–151" (review) vs "~119–157" (my token arithmetic from `mech_seed0.txt` d≈139 at filler 14) are the same band described from key-phase vs fact→query-distance perspectives.

---

## Ecosystem & literature
# Ecosystem & follow-up literature sweep — BDH/BDH-CQ, community repos, and capacity/interp theory
**Date: 2026-08-15.** Method: read both reference docs (`references/community_bdh_repos.md`, `references/prior_art_survey.md`, dated 2026-08-14), then web search + GitHub/arXiv/Semantic Scholar API verification. All repo stats fetched live from the GitHub API today.

---

## (a) What is NEW since the repo's survey

### A1. Pathway: BDH-CQ, ARC-AGI, Sudoku — all closed-source

- **BDH-CQ paper** ([arXiv:2608.09888](https://arxiv.org/abs/2608.09888), submitted 2026-08-10; Engdahl, Kosowski, Chorowski, Stamirowska, Uznański, Jiang, Phadke, Kinas, Zhong). "In-Context Learning with Recurrent Latent Reasoning." Neither reference doc mentions it. Key content (from the [HTML](https://arxiv.org/html/2608.09888)):
  - Two components: recurrent memory `S_t = U_θ(S_{t-1}, D_t)` (Eq. 1, demonstrations update state, "avoids a growing explicit key–value cache") and an iterative latent workspace `H_0 = E_θ(x*, S_K); H_{r+1} = F_θ(H_r, S_K); ŷ = G_θ(H_R)` (Eqs. 2–4) — **no chain-of-thought; reasoning depth R is an inference-time knob** (HIGH 29.5% pass@2 / MEDIUM 27%, −11% cost / LOW 21%, −22% cost).
  - 150M params: **ARC-AGI-1 public eval 29.5% pass@2 (118/400; Wilson CI 25.24–34.15), 24.25% pass@1, $0.0007/task** (0.85 H200 GPU-s); ConceptARC 59.38% pass@2, 77.92% test-pair (374/480). "~57× cheaper than GPT 5.6 Luna (Low), 34.2% at $0.040" (11× after Luna's July 30 price cut, per the repo README).
  - **Controlled ARC-like interventions** (their own probe battery): propagation correct 48/48 at distances 2–8; **ordering degrades 29/36 at length 6 → 8/24 at 7 → 1/24 at 8**; rotation∘relocation 72/72 vs reflection∘relocation 47/72; contextual binding solves all 96 held-out outputs at rank 1 as simultaneous bindings sweep 2→8.
  - **Proprietary**: "Dimensions, exact update rules, and implementation details remain proprietary." No code, no weights; "CQ" is never expanded in the paper. Training mixture: private ARC-style data + public ARC-AGI-1 train + RE-ARC/ConceptARC/ARC-Heavy/ARC-GEN100K.
- **[pathwaycom/arc-task-gen](https://github.com/pathwaycom/arc-task-gen)** (created 2026-08-04, **2,109 stars in 11 days**): open, LLM-based generator of ARC-AGI-1-style tasks distribution-matched to the public eval set (rationale: eval-set contamination of web corpora). Standard `{"train":[],"test":[]}` format, works with any ARC harness; stratified-by-mechanic variant.
- **Sudoku-Extreme claim** (README section added 2026-03-19, [blog](https://pathway.com/research/beyond-transformers-sudoku-bench)): internal BDH reaches **97.4%** top-1 on ~250k puzzles, no CoT/backtracking, "10× lower cost"; leading LLMs ~0%. README explicitly: *"refers to Pathway's internal BDH implementation, not to the current open-source repository… does not reproduce the 97.4% benchmark result out of the box."*
- **Roadmap** ([blog](https://pathway.com/blog/pathway-150m-model-breaks-arc-agi-1-cost-efficiency-frontier), [Stanford ACM Neolab talk, Apr 2026](https://pathway.com/events/acm-neolab-pathway-2026), [AWS Startups piece](https://startups.aws.com/learn/pathways-bdh-a-new-post-transformer-approach-to-enterprise-ai-on-aws)): claims "Transformer-like scaling laws … at scales from **1B to 600B parameters**" in pretraining; next steps = math reasoning, ARC-AGI-2/3, a "latent reasoning LLM," cybersecurity/industrial applications. **No weight-release plan anywhere.**
- **Design implication**: Pathway's internal line has drifted from the open `bdh.py` (latent iterative reasoning loop, continual-learning claims). Experiments on the open baseline test *the open baseline*, not what Pathway now benchmarks — worth stating in any write-up.

### A2. Community repo state (deltas vs the 08-14 doc)

- **[pathwaycom/bdh](https://github.com/pathwaycom/bdh)**: 3,481 stars / 237 forks. **Last real code change 2025-10-07** ("lm_head cleaned"); every 2026 commit is README-only. Open unmerged PRs of note: #10 "interpretability analysis and checkpoint saving" (Apr 2026), #6 continual learning via pseudo-metaplasticity (Nov 2025), #3 MLX port, #1 dynamic vocab + stateful attention. Official "Community Projects" list now names repos the survey didn't cover: `adamskrodzki/bdh` (stateful attention, 6★), `mosure/burn_dragon_hatchling` (Rust/Burn port), `severian42/bdh` (MLX, 7★), `GrahLnn/bdh`.
- **[jploski/bdh-transformers](https://github.com/jploski/bdh-transformers)**: unchanged since 2025-11-25 (4★, no issues). README confirms the doc's reading verbatim: fixed-size recurrent state cache ("similar to Mamba"), `attn_implementation="bdh_recurrent"|"bdh_parallel"`, "Model weights are not included (train your own bebe dragon)". Effectively dormant — if used for the next phase, expect to maintain it ourselves.
- **[takzen/vision-bdh](https://github.com/takzen/vision-bdh)**: 19★, last push 2025-11-03. README confirms all cited numbers (see §b). One open issue.
- **[spandan11106/BDH-Explainer](https://github.com/spandan11106/BDH-Explainer)**: alive-ish (10★/14 forks, pushed 2026-06-07); self-described "three-part project that implements, visualizes, and teaches" BDH.
- **No pretrained BDH weights exist anywhere**: HF search finds only `daichi202/dragon-hatchling` (three raw `model_epoch_N.pt` files, Feb 2026, 0 downloads, no config/card). The survey's statement "no pretrained weights exist anywhere" **still holds 10 months post-paper**.

### A3. Citing literature (Semantic Scholar: 6 citing papers total)

Full citation list of 2509.26507: BDH-CQ (above); **[ParityTransformer, arXiv:2607.20652](https://arxiv.org/abs/2607.20652)** (Mack et al. — GPT-2-scale interpretable-by-construction architecture: per-layer Deep Parity Bottleneck, a parameter-free over-complete sparse dictionary with deterministic incoherence guarantee; the only citing paper engaging BDH's *interpretability-by-construction* territory); **[arXiv:2511.14691](https://arxiv.org/abs/2511.14691)** (spiking STDP-based attention transformer — synaptic-plasticity attention, neuromorphic angle); **[BambooKG, 2510.25724](https://arxiv.org/abs/2510.25724)** (Hebbian frequency-weighted knowledge graph — tangential); two tangential papers (2604.14990 philosophy; 2603.25975 wake-sleep compression). **Zero replications, zero critiques, zero independent tests of BDH's sparsity/monosemanticity/Hebbian-memory claims.** Blog coverage ([ArXivIQ](https://arxiviq.substack.com/p/the-dragon-hatchling), [Lukyanenko](https://andlukyane.com/blog/paper-review-dragon-hatchling), [CRV Science](https://www.crvscience.com/post/the-dragon-hatchling-a-bio-physical-paradigm-for-post-transformer-artificial-intelligence), [EmergentMind](https://www.emergentmind.com/papers/2509.26507)) is expository; ArXivIQ's only substantive critique: BDH inference is biologically plausible but learning "still relies on … backpropagation," and BDH-GPU uses "a mean-field approximation, a departure from the strict local dynamics of the theoretical BDH model." The Phase-6 gap (nobody has probed the architectural claims) **remains open in the public literature — the next phase would be first**.

### A4. Capacity theory for `S = Σ kᵀv` (absent from prior_art_survey.md)

- **[Sharp Capacity Thresholds in Linear Associative Memory](https://arxiv.org/abs/2605.05189)** (Barnfield, Kim, Nichani, Lee, Lu; May 2026): for a d×d outer-product memory under an isotropic Gaussian model, **top-1 (winner-take-all) retrieval requires d² ≈ n·log n; listwise (Tail-Average-Margin) retrieval requires only d² ≈ n**; exact phase-transition asymptotics at load α = n/d².
- **[The Memory Capacity of Attention](https://guangxuanx.com/blog/attn-capacity.html)** (Guangxuan Xiao, Sept 2025): linear attention stores **N ≤ ε²d** pairs (error E[‖E‖²]=(N−1)/d) vs softmax **O(e^{d/2})** (at d=256, ε=0.1: ~3 vs ~10⁵³) — the cleanest statement of why removing softmax costs capacity unless something else (sparsity, delta rule) compensates.
- **[SSE — Scaling Linear Attention Capacity with Sparse State Expansion](https://proceedings.iclr.cc/paper_files/paper/2026/file/d3b8ce5e27b1c622d1b3da22b215e59b-Paper-Conference.pdf)** (ICLR 2026, Pan et al., ByteDance Seed/CASIA): row-sparse top-k state updates framed as "information categorization" provably/empirically **extend receptive fields and reduce inter-category interference**; state expansion decouples capacity from parameter count; 2B hybrid hits AIME24 64.5.
- **[Sparse Delta Memory](https://arxiv.org/abs/2607.07386)** (Cabannes et al., Jul 2026): replaces Gated DeltaNet's dense outer product with **sparse reads/writes to a large explicit memory**; isoFLOP, iso-param gains on in-context recall; learned initial state doubles as parametric memory.
- **[Variational Linear Attention](https://arxiv.org/abs/2605.11196)** (May 2026): online regularized least-squares write with Sherman–Morrison; **unit-norm write direction gives recurrence Jacobian spectral norm exactly 1** (Prop. 2), state norm self-limiting (Prop. 1), ‖S_t‖_F reduced 109× at T=1000; near-perfect MQAR while n_pairs < d_h. Directly addresses the unnormalized-state NaN divergence both jploski and bdh-poc hit.
- **[HOLA — A Hippocampus for Linear Attention](https://arxiv.org/abs/2607.02303)** (Jul 2026): delta-rule state + bounded exact-KV cache, writes selected by committed residual β·‖e‖; 340M/15B-token scale.
- Consolidators: **[ATLAS](https://arxiv.org/abs/2505.23735)** + **MIRAS** ([Google blog](https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/); Titans is now a NeurIPS 2025 poster); **[test-time regression unifying framework](https://arxiv.org/abs/2501.12352)** (Wang, Shi, Fox — linear attention, SSMs, FWPs, softmax attention all as memorization-as-regression + retrieval); **[Linear Attention Architectures](https://arxiv.org/abs/2607.07953)** (Jul 2026 — DeltaNet/Gated DeltaNet/KDA/GDN-2 in one recurrent-memory notation, **350M params/15B tokens** experiments, i.e., near our compute class).

### A5. Mechanistic interpretability of recurrent/linear-attention states — a field that did not exist in the survey

- **[WriteSAE](https://arxiv.org/abs/2605.12770)** (May 2026): SAEs whose atoms are **rank-1 matrices matching the shape of the per-token write into recurrent state** (Gated DeltaNet, Mamba-2, RWKV-7); causal replacement test (SAE atom substitutes the model's write) passes 92.4% of positions; closed-form logit-change predictor from forget gate + read query + unembedding, R² = 0.98; steering by writing chosen directions into the cache.
- **[Activation Subspace Bottlenecks](https://arxiv.org/abs/2602.22719)** (Feb 2026): factual knowledge and state updates in Mamba concentrate in few delta-sensitive subspaces; targeted interventions.
- Also: [Characterizing Mamba's Selective Memory using Auto-Encoders](https://arxiv.org/abs/2512.15653), [Mamba-2 state-sink probing](https://arxiv.org/abs/2606.00930), [The Hidden Attention of Mamba](https://aclanthology.org/2025.acl-long.76.pdf) (ACL 2025). None targets BDH — but all are directly portable to BDH's `recurrent_state [B, nh, N, D]`.

---

## (b) Claims in the two reference docs I could NOT verify (and what I re-confirmed)

**Re-confirmed online today** (increasing confidence in the docs' code-level readings): vision-bdh CIFAR-10 81.73% vs ViT-Tiny 76.05%, +1.30pp Pre-LN+no-softmax, "adding softmax negates the benefit" (80.45% with softmax), ~40% fewer params, single RTX 4060 — all in the README verbatim; jploski's recurrent-state-as-cache design, dual attention implementations, no-weights status; takzen/BDH-research GPT-2 Nano ~25M framing; BDH-Explainer's existence and three-part framing.

**Could not verify:**
1. **The BDH paper's own headline empirics remain single-source**: "rivals GPT-2 on language/translation at 10M–1B" and the monosemanticity/synapse-concept demonstrations have **no independent reproduction anywhere** (6 citing papers, none replicate; blog coverage is expository). The prior-art survey treats these as given; they are still unverified paper claims.
2. **Sudoku-Extreme 97.4%**: unverifiable in principle today — internal implementation, no code/checkpoint, README disclaims reproducibility from the open repo.
3. **BDH-CQ 29.5%**: the "independent" audits are weaker than advertised — **Kinas (Bielik) and Zhong (NYU) are co-authors of the BDH-CQ paper itself**, though the arc-task-gen README presents them as independent reproducers; the Łukasz Kaiser evaluation is asserted in the README with no public artifact I could find.
4. **"1B–600B pretraining with Transformer-like scaling"** (blog/README): no paper, no curves, no details. Assertion only.
5. **prior_art_survey.md's quantitative details I did not re-check this pass** (single-sourced from the 08-14 survey; no reason to doubt, flagged for completeness): MemoryLLM zsRE 79.2 / CounterFact 75.3 and 650k-update stability; Infini-attention PG19 ppl 9.65 @114× and BookSum R-1 40.0; DMC 3.7× throughput. Also community_bdh_repos.md's "object-centric attention maps" (qualitative, not re-examined).
6. **Semantic Scholar citation counts are laggy** (the site itself showed "2 citations" in one snapshot vs 6 via API); treat "only 6 citing papers" as a floor, not exact.

---

## (c) The 5 most useful external anchors for architecture-probing experiments at 10–50M

**1. Sharp Capacity Thresholds in Linear Associative Memory ([arXiv:2605.05189](https://arxiv.org/abs/2605.05189)) — pre-registerable quantitative bars for the state.**
This is the missing null model for every BDH working-memory experiment. It gives exact, criterion-dependent capacity laws for precisely the object BDH uses (`S = Σ kᵀv`): top-1 retrieval collapses at **n ≈ d²/log n** stored pairs; margin/listwise retrieval at **n ≈ d²**, with exact distributions of scores and margins at load α = n/d². For a 10–50M BDH (per-head state N×D with N = 128·D/nh, per jploski's `recurrent_state [B, nh, N, D]`), you can compute the theoretical interference knee *before training* and pre-register three outcomes: trained BDH performs at the isotropic bound (its memory is generic linear attention — the deflationary verdict Phase 6 would predict), below it (training never learned to use the state), or **above it** (sparse positive codes buy super-Gaussian packing — the first result that would vindicate an architectural claim). This turns "interference collapse" from a qualitative arm into a measured constant compared against a published threshold, and the Gaussian-key simulation itself costs minutes on CPU as a calibration control.

**2. WriteSAE ([arXiv:2605.12770](https://arxiv.org/abs/2605.12770)) — the causal method for testing monosemanticity where BDH actually claims it: in the writes.**
BDH's flagship claim — "specific, individual synapses strengthen … about a specific concept" — is a claim about rank-1 updates to the state, not about neurons, and no one (including Pathway) has tested it causally. WriteSAE supplies the exact instrument: learn rank-1 matrix atoms with the same shape as the model's own write, then run the **replacement test** (delete the model's write, insert the atom, measure divergence of the final token distribution) and a closed-form logit-change predictor (R² = 0.98 on Gated DeltaNet). Ported to a 10–50M self-trained BDH, this converts "synapse-level memory" from a correlational visualization (what BDH-Explainer and the paper's figures do) into a pass/fail causal experiment: if concept-specific writes exist, atoms should be sparse, reusable across contexts, and steerable by writing them into the cache; if BDH's writes decompose no better than a size-matched DeltaNet's, the monosemanticity claim reduces to generic sparse-code interpretability. Method transfers across architectures (shown on Mamba-2 at 88.1%), so BDH-vs-baseline is a fair fight.

**3. BDH-CQ's intervention battery + arc-task-gen ([arXiv:2608.09888](https://arxiv.org/abs/2608.09888), [pathwaycom/arc-task-gen](https://github.com/pathwaycom/arc-task-gen)) — Pathway's own operationalization of the memory claim, runnable against them.**
The BDH-CQ paper is proprietary, but its evaluation grammar is not: binding-count sweeps (2→8 simultaneous bindings, rank-1 retrieval), transformation-composition contrasts (rotation∘relocation 72/72 vs reflection∘relocation 47/72), and propagation/ordering length scans (ordering dies between lengths 6 and 8 — a suspiciously sharp capacity-like cliff worth explaining). These are exactly interference-load and structured-recall probes, published by the architecture's own authors, at 150M — meaning a 10–50M open-BDH reproduction attempt is directly comparable and every deviation is informative. arc-task-gen provides the contamination-controlled task generator for free. Strategically, this is also the highest-leverage external framing: results phrased in BDH-CQ's own probe vocabulary ("ordering degrades at length k in the open baseline too / doesn't") land as commentary on the only public evidence Pathway offers, rather than on a strawman.

**4. SSE (ICLR 2026) + Sparse Delta Memory ([arXiv:2607.07386](https://arxiv.org/abs/2607.07386)) — sparsity-as-capacity is now mainstream theory; BDH's ReLU codes are a testable instance of it.**
The single most distinctive BDH design choice — attention over huge, sparse, positive latent codes (N = 128·D/nh) — is, in 2026 terms, an *implicit sparse state-expansion scheme*: SSE shows row-sparse top-k state updates provably reduce inter-category interference and that expanding state while sharing parameters is what scales recall; SDM shows sparse addressing scales linear-RNN state "orders of magnitude" at isoFLOP. This yields the sharpest architecture-probing ablation available at 4090 scale: hold parameters fixed and knock out BDH's sparsity (ReLU→GELU/softplus, or shrink N toward D), then measure recall capacity and the interference knee from anchor 1. If BDH's beyond-window recall survives densification, sparsity was decoration; if capacity tracks effective active-set size as SSE's analysis predicts, you have the first mechanistic account of *why* BDH works when it works — and a bridge from BDH to a live literature that will actually cite the result.

**5. The delta-rule/write-stabilization toolkit: VLA ([2605.11196](https://arxiv.org/abs/2605.11196)) + HOLA ([2607.02303](https://arxiv.org/abs/2607.02303)) + the 350M comparative study ([2607.07953](https://arxiv.org/abs/2607.07953)) — matched baselines and the fix for the known instability.**
Any positive at 10–50M must survive the attribution question: is it BDH, or just linear attention with a decent write rule? This cluster supplies both the controls and the engineering. The comparative study expresses DeltaNet/Gated DeltaNet/KDA/GDN-2 in one recurrent-memory notation at 350M/15B tokens — a ready-made recipe for size-matched non-BDH linear baselines with identical state budgets, letting the ablation ladder separate (i) generic additive linear attention, (ii) delta-rule writes, (iii) BDH-specific structure (Q=K, multiplicative `x·y` gating, shared recurrent layer). VLA solves the exact failure that killed runs in both jploski's code and bdh-poc — unnormalized state growth — with a provable recipe (unit-norm write direction ⇒ Jacobian spectral norm 1, self-limiting ‖S‖), and its MQAR result (near-perfect iff n_pairs < d_h) doubles as another pre-registered capacity bar. HOLA's residual-gated exact cache is the strongest "boring baseline" upgrade: if a bounded exact-KV sidecar beats BDH's Hebbian state on every recall arm at matched memory, the plasticity story loses to bookkeeping.

**Honorable mentions:** ParityTransformer (2607.20652) as the interpretable-by-construction comparison class for any monosemanticity claim; Xiao's capacity blog for the linear-vs-softmax O(ε²d) vs O(e^{d/2}) framing in write-ups; ATLAS/MIRAS + test-time regression (2501.12352) as the design-space map if the next phase proposes a modified write rule; ASB (2602.22719) if state-editing/steering experiments are added.

**Sources:** [arXiv:2509.26507](https://arxiv.org/abs/2509.26507) · [arXiv:2608.09888](https://arxiv.org/abs/2608.09888) ([HTML](https://arxiv.org/html/2608.09888)) · [pathwaycom/bdh](https://github.com/pathwaycom/bdh) · [pathwaycom/arc-task-gen](https://github.com/pathwaycom/arc-task-gen) · [Pathway ARC blog](https://pathway.com/blog/pathway-150m-model-breaks-arc-agi-1-cost-efficiency-frontier) · [Sudoku blog](https://pathway.com/research/beyond-transformers-sudoku-bench) · [Neolab event](https://pathway.com/events/acm-neolab-pathway-2026) · [AWS Startups](https://startups.aws.com/learn/pathways-bdh-a-new-post-transformer-approach-to-enterprise-ai-on-aws) · [jploski/bdh-transformers](https://github.com/jploski/bdh-transformers) · [takzen/vision-bdh](https://github.com/takzen/vision-bdh) · [spandan11106/BDH-Explainer](https://github.com/spandan11106/BDH-Explainer) · [ArXivIQ deep-dive](https://arxiviq.substack.com/p/the-dragon-hatchling) · [Lukyanenko review](https://andlukyane.com/blog/paper-review-dragon-hatchling) · [CRV Science](https://www.crvscience.com/post/the-dragon-hatchling-a-bio-physical-paradigm-for-post-transformer-artificial-intelligence) · [EmergentMind](https://www.emergentmind.com/papers/2509.26507) · [Semantic Scholar citations API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2509.26507/citations) · [arXiv:2605.05189](https://arxiv.org/abs/2605.05189) · [SSE ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/d3b8ce5e27b1c622d1b3da22b215e59b-Paper-Conference.pdf) · [arXiv:2607.07386](https://arxiv.org/abs/2607.07386) · [arXiv:2605.11196](https://arxiv.org/abs/2605.11196) · [arXiv:2607.02303](https://arxiv.org/abs/2607.02303) · [arXiv:2607.07953](https://arxiv.org/abs/2607.07953) · [arXiv:2605.12770](https://arxiv.org/abs/2605.12770) · [arXiv:2602.22719](https://arxiv.org/abs/2602.22719) · [arXiv:2512.15653](https://arxiv.org/abs/2512.15653) · [arXiv:2606.00930](https://arxiv.org/abs/2606.00930) · [Hidden Attention of Mamba, ACL 2025](https://aclanthology.org/2025.acl-long.76.pdf) · [arXiv:2505.23735](https://arxiv.org/abs/2505.23735) · [Titans+MIRAS blog](https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/) · [arXiv:2501.12352](https://arxiv.org/abs/2501.12352) · [Memory Capacity of Attention](https://guangxuanx.com/blog/attn-capacity.html) · [arXiv:2607.20652](https://arxiv.org/abs/2607.20652) · [arXiv:2511.14691](https://arxiv.org/abs/2511.14691) · [arXiv:2510.25724](https://arxiv.org/abs/2510.25724) · [explainx.ai blog](https://www.explainx.ai/blog/pathway-bdh-cq-150m-post-transformer-arc-agi-august-2026)