# Next-Phase Proposal — THEORY FALSIFIER lens

## 1. THE QUESTION

**Is BDH's signature triad — Q=K attention over nonnegative codes, RoPE/ALiBi decay applied to those codes, and the unnormalized additive Hebbian state σ — three load-bearing design choices, or one mutually-compensating patch-stack whose net behavior is a positional delay-line any linear-attention model reproduces?**

The mechanics motivating this: nonnegative Q=K codes make crosstalk in the `Σ k v^T` read a *coherent positive bias* (∝M stored items, not √M — mean cosine ≈0.318 for dense ReLU codes independent of N, measured in the code-analysis pass). The unnormalized σ accumulates that bias without bound. RoPE/ALiBi decay is the paper's own admitted "sufficient remedy" against the resulting stale-context noise (Sec. 6.1), and it is exactly the component Phase 6 showed carries the *entire* observed retrieval behavior (query-blind relative-phase band, wrong-key 1.000, 0/2976 argmax changes). The paper defends Q=K as WLOG in a footnote (fn. 16: earlier layers can "prepare" keys) with zero empirical support. If the triad is a patch-stack, the "Hebbian working memory" story collapses to: *a decay kernel over a positional filter bank, with normalization doing the actual stabilization*. If it is not, we get the first genuine pro-BDH mechanistic result. Every experiment below is an ablation the paper conspicuously does not run.

Precondition for all three (½ day of engineering, do first):
- Fix `n2/train.py:76-77` — BDH branch ignores `--n-layer`/`--n-embd` while `vars(args)` records them (the documented seed-1 depth trap; same latent bug in `review/train2.py:73-75,122-126`). Wire real values, save real values, encode `{model, mode, width, depth, mult, norm}` in checkpoint filenames.
- Fix the denom eps scale (`n1/modeling_bdh.py:40`, `eps=1e-3` against an O(10²–10³) unnormalized denominator; use a scale-aware eps or minimum-occupancy guard) — E2's state-reset/early-position measurements hit the 0/eps regime otherwise.
- Make held-out evaluation real: hold out *pairings*, draw values from a pool that trains (Phase-6 fix #3; the committed recipe has held-out EM ≡ 0 by construction).
- Randomize fact→query distance in the episode generator (fix #1). Non-negotiable for every arm below.

---

## 2. TOP-3 EXPERIMENTS

### E1 — "Footnote 16": does symmetric attention forbid content addressing?

**Hypothesis (falsifiable, directional).** At matched parameters and matched convergence, Q=K BDH systematically underperforms a Q≠K variant on retrieval where the cue differs lexically from the stored key. Predicted: aliased-probe EM gap ≥ 0.3 at convergence, direct-probe EM roughly equal. The paper's claim at risk: fn. 16's "Q=K is WLOG because earlier layers prepare keys" — which the 6 shared recurrent layers should, per the paper, be able to do.

**Design.**
- *Task* (extends `n2/data.py`): k∈{1..4} facts `the word for <key_i> is <val_i> .`, keys from the 62 KEY_NOUNS, values fresh nonces from a **trained** pool with held-out pairings; filler randomized 0–30 sentences per episode; fact positions randomized; probes in random order (k≥3 included — the old k=2 derangement=swap flaw never required content addressing). Two probe types, 50/50: **direct** (`what is the word for <key_i> ? answer :`) and **aliased** (`what is the word for <alias_i> ? answer :`), where alias_i↔key_i is a fixed global bijection over 62 new vocab tokens — learnable in weights, so both architectures *can* solve it in principle; solving it through Q=K requires exactly the key-preparation fn. 16 promises. New vocab version → new checkpoints only (OldV-shim lesson: never mix).
- *Arms* (2 seeds each): **A1** stock BDH (Q=K, mult=32, nh=8, denom, 6.65M). **A2** BDH-Q≠K: add `encoder_q [nh,D,N]`; in `attend` replace the hard-coded `k = q` (`modeling_bdh.py:119`) with a passed K; scores = `q@k.mT`, state and z update from k, read from q; mirror in `attend_step`/`step` (~15-line diff); 8.75M params. **A3** param-matched Q=K: mult=43 → ~8.8M (kills the more-params confound). **A4** positive control: RoPE-GPT per `review/gpt_rope.py` recipe (9.83M) — must pass both probe types or the whole experiment is void. **A5** floor: GPT trained under a *true* context window (fix #4; the old `gpt-win` per-layer mask was never a window).
- *Budget*: 12k steps with gates every 500; continue any arm whose gate has not plateaued to 24k (C1: compare at convergence, fixed un-stretched LR schedule per budget).
- *Measured*: clean-protocol EM (context = facts+filler only, probe appended, answer never in context, single full forward over the concatenation — valid per A8; n≥32 episodes), plus distribution scoring (C4): gold-token rank, prior-fallback rate (mass on out-of-context nonces), and the full-key-sweep argmax-change count (the 0/2976 instrument). Log code density (x_sparse, y_sparse, gate active fractions) per arm for free.

**Shortcut/confound analysis.**
- *Phase-band shortcut* (Phase 6's killer): dead by randomized distance; verify with a counterfactual query-position sweep (`review/attack_phase.py:fwd_at`) — accuracy must be flat in position for any arm claimed to content-address.
- *Recency shortcut* ("emit the last nonce seen"): dead by k≥2 episodes with distractor facts *between* target fact and probe; the key-sweep argmax test directly measures cue-sensitivity.
- *Params confound for Q≠K*: killed by A3.
- *Acquisition-speed masquerading as capability* (B2): killed by multi-budget convergence comparison and per-seed reporting.
- *Alias memorized as a static token→token map*: impossible — values are fresh per episode; the answer exists only through the in-context binding.

**Cost.** BDH arms ≈1h/12k (measured), mult-43 and Q≠K ≈1.3×; full grid with 24k continuations + controls ≈ **10–16 GPU-h**.

**Decision value.** Q≠K ≫ Q=K at matched params/convergence → fn. 16 falsified at practical scale; symmetric attention is a measurable cost; Phase 6's query-blindness is architectural, not recipe-induced — the strongest possible embarrassment of a load-bearing "WLOG" claim. Q=K ≈ Q≠K → the WLOG defense survives its first fair test, the query-blindness was recipe-only, and BDH gains a real (currently unearned) credit. Both BDH arms ≪ A4 → symmetric *linear* attention over positive codes can't content-address at all at this scale; points at the code geometry, feeds E2.

### E2 — "The Patch Audit": interference accounting for the unnormalized state, with RoPE ablated

**Hypothesis (falsifiable, directional).** (i) With U=I (no RoPE/decay) and `raw` normalization, per-token LM loss *rises with context position* (coherent crosstalk growth) and binding capacity saturates at M* ≈ N/a ≈ 4 items/head (measured operating point ρ≈0.25, N=1024) — at or *below* a Monte-Carlo isotropic-Gaussian associative-memory bound with matched state shape (per-head N×D; cross-check vs arXiv:2605.05189's top-1 threshold). (ii) denom and/or decay flattens the position curve without raising capacity above the bound. Claims at risk: "no context window," "working memory entirely relies on synaptic plasticity" (Abstract), and the implied super-Gaussian packing of sparse positive codes. Note: every N2 conclusion so far is about the `denom` variant; the paper's actual unnormalized architecture has *never* been trained on this task (repo smell #9). E2 fixes that.

**Design.**
- *Factorial arms* (1 seed each, +1 seed on the two decisive cells): positional operator {**RoPE** (stock θ=2^16), **none** (zero the `freqs` buffer — `rope(0, v) = v` exactly, zero code change, buffer is non-persistent), **decay-only** (per-head scalar γ_h, ALiBi-style geometric slopes: recurrence S_t = γS_{t−1} + k_t^T v_t; chunked form = Toeplitz γ^{t−s} multiplier on intra-chunk scores + γ-powers on the state read/carry — small `attend` change)} × norm {**raw**, **denom**} = 6 training runs on the E1 task (randomized distance, k-sweep).
- *Eval-only pilots first* (free, existing checkpoints): θ surgery and freqs-zeroing on `ckpt_bdh_k1_cont_f12-16_s0.pt` (band must dilate multiplicatively / collapse — instrument calibration); the known denom↔raw eval swap (Δlogit 22.1) as a reference magnitude.
- *Measured*: (a) loss-vs-position curves on pure-LM filler streams, train T=512, eval T∈{512, 1024, 2048} — for the U=I arm, length extrapolation is *pure* state-interference (no positional input exists to be OOD); (b) capacity probe: EM vs M for M=1..16 facts at randomized positions, knee location vs the pre-registered CPU Monte-Carlo bound (matched shapes, matched read rule — minutes to compute, do it *before* training); (c) code density per arm (does removing RoPE change sparsity?); (d) grad norms + early-position (<64) loss to separate optimization failure from interference (early positions matching stock + late positions degrading = interference).
- *Optional arm*: stock config at mult=128 (25.5M, paper's reference n/d regime, ~4× step cost) for the capacity probe only — tests whether any above-bound packing appears at high n/d.

**Shortcut/confound analysis.**
- *"No-RoPE just fails to train"* — an optimization failure would be a false positive for "interference liability." Killed by the early/late position split, grad-norm logging, and the denom×none cell (normalization without position: if that trains flat, raw's failure is the state, not the optimizer).
- *Position-curve nonstationarity of the data* — killed by measuring on pure-LM filler streams with identical masking across arms.
- *Capacity probe read positionally, not by content* — killed by randomized positions + flat counterfactual-position profile requirement (same instrument as E1).
- *eps artifact at low occupancy* — killed by the scale-aware eps fix (precondition).

**Cost.** 6 arms ×~1h + 2 repeat seeds + pilots ≈ **8–12 GPU-h**; +4h for the optional mult=128 cell.

**Decision value.** Raw/U=I shows rising positional loss + capacity ≤ Gaussian bound → the unnormalized Hebbian sum is a measured liability, decay/normalization are load-bearing patches, capacity is generic linear attention — the deflationary verdict, quantified against a published threshold. Flat loss + capacity ≥ bound → first vindication of the positive-sparse-code story (super-Gaussian packing without the patch), and the mult=128 cell tells us whether it's an n/d effect. Decay-only ≈ RoPE on everything → RoPE's *rotation* (the filter bank) contributes nothing beyond damping — directly deflates "RoPE-on-sparse-codes" to "ALiBi with extra steps."

### E3 — "Fixed-horizon program or iterative solver?": the R axis on shared weights

**Hypothesis (falsifiable, directional).** BDH's weight-shared depth is not iterative computation at this scale: (i) a model trained at fixed L=6 peaks sharply at eval L=6 and degrades monotonically in |L−6|, with **no task-difficulty × depth interaction** — harder instances do not benefit from more iterations; (ii) even trained with sampled R (BDH-CQ's disclosed recipe), accuracy vs eval-R is flat beyond a small R for h-hop tasks, i.e., no R*(h) threshold growing with h. Claims at risk: the BDH paper's Universal-Transformer framing of layer sharing, and BDH-CQ Eq. 3's `H_{r+1} = F_θ(H_r, S_K)` effort dial as an *architectural* affordance rather than a trained-distribution artifact.

**Design.**
- *Part A (free, eval-only, run first)*: L-sweep 1..24 on existing N2 BDH checkpoints (s0; s1 with the n_layer=6 override) and on every E1/E2 checkpoint as they land — the loop bound in `forward` (`modeling_bdh.py:184`) accepts any L via a config copy. Instrument each level with ‖Δx_seq‖ per iteration to detect fixed-point idling (the residual is re-LN'd every level — `modeling_bdh.py:204` — so the map is norm-preserving and *can* idle).
- *Part B (training)*: multi-hop chain task on the E1 vocabulary: facts `A→B`, `B→C` (nonce→nonce links), query `<hop-h probe on A>`, h∈{1,2,3}; k-fact parallel binding as the non-iterative control task; randomized distances throughout. Arms: **(i)** BDH fixed L=6; **(ii)** BDH with R~Uniform{2,4,6,8,12} sampled per batch (one-line loop-bound change; this is the public replica of BDH-CQ's variable-effort training); **(iii)** fixed-L grid {2, 12} (separates "averaged effective depth" from genuine R-generalization); **(iv)** RoPE-GPT 12L (task-learnability control); **(v, optional)** weight-shared GPT (universal-transformer) to separate "shared weights" from "BDH internals."
- *Measured*: accuracy surface over (eval-R × h); per-level ‖Δx‖; the diagnostic signature: genuine iterative computation ⇒ R*(h) increasing in h; fixed-horizon program ⇒ accuracy a function of |R − R_train| only.

**Shortcut/confound analysis.**
- *Multi-hop composed in one pass across the 6 levels without per-hop iteration* — not a confound; it is one of the measurable outcomes (flat R*(h) with high accuracy = "depth is a pipeline, not a loop").
- *Variable-R training merely regularizing* — killed by the fixed-L grid (iii): if (ii) beats every (iii) at its own trained depth, R-generalization is real; if (ii) ≈ envelope of (iii), it's averaging.
- *Off-depth degradation from LN statistics rather than computation* — the ‖Δx‖ instrumentation plus loss (not just EM) at each L distinguishes "representation drifts" from "computation completes."
- *h confounded with context length* — hold total episode length fixed across h by filler padding (the fixed-total-length control that worked in Phase 6).

**Cost.** Part A <1 GPU-h. Part B: var-R ≈1h, fixed-L {2,12} ≈ 0.3h+2h, GPT 0.5h, ×2 seeds on the decisive arms ≈ **5–8 GPU-h** total. Engineering is dominated by the chain-task generator (~a day).

**Decision value.** No R*(h) interaction anywhere → "recurrent depth = reasoning iterations" has zero support at 10M and BDH-CQ's effort dial is a training-distribution property, not an architectural one — a clean falsifier result that also de-prioritizes the expensive axis-2 (latent-iteration) program. R*(h) growth under var-R training → first small-scale evidence for latent iterative computation, gating axis-2 with an actual positive and giving the field the LOW/MED/HIGH curve at 10M that no one has. Part A alone is free and turns the seed-1 accident into a measurement.

Total phase budget: ≈ **25–35 GPU-h** on the 4090, all individual runs ≤ ~2h except the optional mult=128 cell.

---

## 3. TRAPS

**T1 — Acquisition speed laundered as capability (the C1/B2 failure, again).** Every headline contrast here (Q=K vs Q≠K, raw vs denom, R-trained vs fixed) is between architectures with different optimization landscapes; at a fixed 12k-step budget, a slower learner looks like an incapable one — exactly how the old program manufactured "full attention cannot transport" before the 36k control reversed it. And acquisition is *stochastic* at this scale (B5: an identical-config, identical-seed twin sat at gate 0.0 while its sibling hit 1.0). Discipline: multiple step budgets with fixed (not stretched) LR schedules; declare an arm "worse" only if its gate has plateaued; ≥2 seeds; report per-seed numbers, never means; any claimed negative must be accompanied by its positive control (C5) passing under the identical budget.

**T2 — The instrument measures a different object than the one named.** Phase 6's core finding was that both published D tables reproduced *cell-for-cell* and still measured the wrong physical quantity (query read at RoPE pos 0-4; seed 1 at 2× trained depth). The live hazards this phase: (a) the bare `arange(T)` forward (`modeling_bdh.py:187`) still has no position offset — any split-state or transplant read must go through `step(tok, state, pos)` or an offset-aware forward, and every new eval should re-verify split-read == full-forward equivalence (the A8 check) once per model variant, *especially* for the modified Q≠K and decay arms; (b) checkpoint args that lie (the unfixed trainer bugs) — fix before minting any checkpoint, and verify recorded args on every load (the wide-384 file already has a known save-path collision); (c) **naming the object under test**: `norm=denom` silently swapped in for N2 and every conclusion inherited it; this phase must declare the norm arm per experiment and treat raw-vs-denom as an explicit factor (E2), never a config default. A result about "BDH" that was produced by normalized linear attention with a mis-set eps is a result about nothing.

**T3 — The task admits a cheaper mechanism than the one being claimed.** The fixed-distance recipe turned "Hebbian working memory" into a delay filter once; each new task has its own cheap tenant. Aliased retrieval can be won by an in-band recency read ("emit the most recent nonce") — killed only by k≥2 with distractors between target and probe plus the key-sweep argmax test; the capacity probe can be won by phase-addressed slots rather than content — killed only by randomized positions *plus* a verified-flat counterfactual-position profile; depth-sweep "robustness" can be produced by LN fixed-point idling — killed only by the per-level ‖Δx‖ report; and held-out generalization can be structurally zero (B9) if any value pool goes untrained. The general rule from the postmortem: before crediting any positive to the named mechanism, run the *mechanism-specific* kill-control (position sweep, key sweep, distribution scoring for prior-fallback per C4/A6), and before crediting any negative, show the positive control passing. A phase designed to embarrass the theory can just as easily embarrass itself by letting the theory fail a test its own controls also fail.