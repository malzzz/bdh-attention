# Phase 7 — research notes: architecture-first analysis of BDH / BDH-CQ

Date: 2026-08-15. Author: third pass (Fable), branch `fable-third-pass`.
Predecessors: five-phase program by qwen3.8-max (`master`), Phase-6 adversarial
review by Opus 5 (`adversarial-review`, `ADVERSARIAL_REVIEW.md`).

This document records the reasoning that selects Phase 7's experiments, in the
order it actually happened. §1 is the reconstruction of what this repo knows.
§2 is my independent thread ranking, written **before** reading the research
workflow's proposal panel (logged as such deliberately, so anchoring is
visible). §3 synthesizes the workflow's five-part dossier and the panel.
§4 states the final selection and the reasoning that made the cut.

---

## 1. Milestone 1 — what the repo knows (branch reconstruction)

Branches: `master` = Phases 1–5 (qwen3.8-max); `adversarial-review` = +Phase 6
(Opus 5); `fable-third-pass` = this work, rooted at the Phase-6 tip.

**The question mutated three times.** Phase 1–2 asked "can a BDH graft serve a
frozen transformer as KV-cache?" (answer: no — interface failure, and the
Phase-2 "rank-1 retrieval" consolation prize later fell in review: it was
measured at `kv_budget=None`). Phase 3–5 asked "does native BDH's recurrent
state give working memory a matched transformer lacks?" (answer: the one
positive, experiment D, measured an acquisition-speed difference at a fixed
step budget, not a capability difference). Phase 6 answered "what did the
positive actually measure?" — a query-blind relative-RoPE-phase-band read,
present in both seeds at 1.000 once three suppressing harness defects were
fixed, reproduced by a stateless RoPE transformer in half the steps, and by
the repo's own abs-pos control at 3× steps.

**Failure conditions of the original program, distilled:**

1. *The recipe never demanded the claimed capability.* Fixed fact→query
   distance (filler 12–16) made a positional read sufficient; K=2's only
   derangement is the swap, so no episode ever required query-conditioned
   selection. Both architectures learned exactly what the loss demanded and
   no more.
2. *Fixed step budgets converted speed into capability.* Every negative
   control that later flipped (abs-pos GPT at 36k) was a convergence failure
   read as an architecture failure.
3. *Instruments were trusted before being calibrated.* Three suppressing
   defects (RoPE frame restart in `eval_table.py`, the silent n_layer=12
   depth doubling, the gate's answer-in-context leak) survived because they
   pointed the direction the narrative expected.
4. *Held-out vocab with `--nonce-n 64` made held-out EM 0 by construction*
   (eval-pool embeddings never receive gradient).

**Residue — what actually survives Phase 6 (evidence pointers in
`ADVERSARIAL_REVIEW.md` §6):**

- **The state transports.** bdh-full 1.000 vs bdh-reset 0.025 / bdh-nofact
  0.000 (n=200): information about the fact reaches the query *through the
  recurrent state* and nothing else. The store is real; the trained read-out
  is a phase-band matched filter over it.
- **The store degrades but slowly.** Counterfactual-position rescue: 1.000 at
  filler 4–14, 0.72–0.91 at 30, 0.56 at 45 — after ~290 tokens of unnormalized
  additive interference, most of the binding is still linearly readable.
- **Content addressing was never elicited, anywhere, by anything** — and
  never required. "Query-conditioned selection among simultaneous bindings is
  the missing primitive" is the program's best surviving sentence.
- **Positional encoding governs acquisition speed, not capability**, on the
  fixed-distance task family.
- **The out-of-band fallback is an unconditional learned prior** — the model
  emits a nonce not present in context; the K=2 "collapse" is the same
  mechanism, not a K=2-specific phase transition.
- **BDH's own architectural claims were never probed here**: activation
  sparsity, monosemantic neurons, synapse-level interpretability of S,
  weight-shared depth as iteration, the n≫d regime (the repo ran
  multiplier 32; the reference default is 128), Q=K symmetry, the
  unnormalized additive state.

**Working infrastructure inherited:** `n1/modeling_bdh.py` (state-explicit BDH
with clean `attend`/`attend_step`/read-only pass; verified equivalent to a
concatenated forward to ~1e-5), `review/gpt_rope.py` + `train2.py`
(answer-only knob, n=32 gate), the counterfactual-phase technique
(`review/attack_phase.py`), wrong-key probes, Wilson CIs, and a 4090 recipe
where 12k steps ≈ 20 min at 10M params.

---

## 2. Milestone 2a — independent thread ranking (pre-panel)

Written before reading the proposal panel's output. My priors:

**The single most valuable question:** *Is the Hebbian state a content-
addressable associative memory in practice — can BDH learn query-conditioned
selection when the recipe makes positional reading worthless, and does its
outer-product state give it any edge (acquisition speed, capacity, distance
robustness) over matched softmax attention?* Reasons this beats the
alternatives:

- It is the architecture's own load-bearing story (Hebbian binding: A fires
  with B → synapse strengthens → A recalls B). S = Σ kᵀv is *literally* an
  associative outer-product memory; the inductive bias is exactly this task.
  If the architecture cannot learn to use it this way at any feasible recipe,
  the working-memory narrative is in serious trouble at this scale.
- Every prior negative is void on this question (the recipes never required
  it), so it is genuinely open — not re-litigation.
- The RoPE spectrum gives BDH position-invariant channels (the quantized
  `get_freqs` spectrum spans ~16 decades; the slow pairs barely rotate at
  T≤512), so randomized distance does not structurally forbid success — it
  only removes the shortcut. The architecture has a path; the question is
  whether SGD finds it.
- A three-way outcome is informative in every branch: (BDH✓, GPT✓) → the
  state is not the enabler, but we get the first mechanistic substrate for
  probing *how* BDH does it; (BDH✓, GPT✗ or slower) → first real
  architecture-specific positive of the program; (BDH✗, GPT✓) → the
  unnormalized state's crosstalk actively hurts; embarrassment for the
  narrative, mechanistically checkable.

**Critical design constraint discovered while thinking this through: K=1 with
randomized distance does NOT test content addressing** — emitting the only
nonce in the episode is query-blind and distance-blind. Content addressing
requires K≥2 simultaneous bindings, exactly one probe per episode (or scored
per-probe with state snapshots), probed key uniform over K, fact order and
distances independently randomized, wrong-key/lure margins scored, and
held-out *pairings* (not untrained vocab).

**My pre-panel ladder:**

- **A (decisive): forced content addressing.** K∈{2,3}, randomized geometry,
  one probe, train-to-criterion with a generous cap, arms: BDH-32, BDH-128
  (reference n≫d regime), GPT-RoPE, GPT-abs, and a trained-under-window
  GPT-RoPE floor. Score EM + wrong-key margin + distance profile +
  distributional fallback.
- **B (mechanism, conditional on any A arm succeeding — and valuable even on
  the existing band-read checkpoints): where does a binding live?** ΔS
  attribution (present fact, diff state), synapse/neuron ablations, sparsity
  census vs the paper's ~5% claim, monosemanticity of the most binding-
  loaded neurons.
- **C (physics, no SGD): capacity of the store.** Untrained + trained
  encoders: write K random pairs through the actual update, read back, measure
  signal/crosstalk vs K and vs N (mult 8→128). Classic associative-memory
  capacity theory gives quantitative predictions (crosstalk ∼ √(K·s/N) for
  s-sparse codes). Directly tests "high-dimensional neuronal space" as a
  capacity claim, independent of learnability.
- **D (theory probes, cheap): eval-time iteration axis** (shared weights ⇒
  run L'≠L levels at eval; BDH-CQ's R in miniature), Q=K vs Q≠K ablation,
  RoPE-free BDH arm (is *any* position signal needed once distance is
  randomized?), denom/decay state variants under long-context interference.

Anti-goals: no scaling ladder past ~25M until a capability exists to scale;
no re-running Phase-2 graft anything; no fixed-step cross-architecture
verdicts, ever again.

## 3. Milestone 2b — what the research workflow established

Method: a five-reader fan-out (BDH paper full-text, BDH-CQ paper full-text,
code-level analysis, residue synthesis, ecosystem/literature sweep), then a
three-lens proposal panel (mechanist / capability-experimentalist /
theory-falsifier) working from the combined dossier. Full outputs:
[`p7/p7_dossier.md`](p7/p7_dossier.md),
[`p7/p7_proposal_mechanist.md`](p7/p7_proposal_mechanist.md),
[`p7/p7_proposal_capability.md`](p7/p7_proposal_capability.md),
[`p7/p7_proposal_theory.md`](p7/p7_proposal_theory.md).
What changed my picture, in decreasing order of consequence:

1. **The repo has been studying a starved, modified variant of the
   architecture.** The paper scales only n at fixed d=256 (25M ⇒ n=32768,
   n/d=128); the repo ran mult=32 (n=8192, n/d=32, N=1024/head) — and, worse,
   every N2 conclusion is about the **`denom`-normalized** read (a silent
   N1→N2 switch; not a no-op — Δlogit 22.1, EM 1.000→0.720 on eval swap),
   while the paper's state is the **unnormalized** Hebbian sum. The only
   paper-faithful (`raw`) trained checkpoints in existence here are three
   byte-level N1 models on a different task. So "BDH can't X" claims from
   this repo were about (starved n) × (wrong norm) × (shortcut-admitting
   recipe) — three scope violations deep.
2. **The paper makes exactly one sharp, untested, quantitative architectural
   prediction:** linear attention in n dimensions with prepared keys stores
   Õ(n) facts under weak key correlation, Ω̃(√n) unconditionally (Claim 7/8,
   App. C.2). Nobody — including Pathway — has measured the capacity law.
   And there is now a published null model to measure it against: sharp
   capacity thresholds for isotropic outer-product memories
   (arXiv:2605.05189), computable on CPU in minutes.
3. **The code analysis produced a mechanical account of Phase 6's band:**
   the Q=K RoPE read is a filter bank over token offset,
   score(Δt) = Σ_f A_f cos(2πfΔt − ψ_f). Nonnegative codes force ψ_f ∈
   [−π/2, π/2] with all-aligned cosines at Δt=0 — i.e. **the untrained
   geometry is a recency read**, and the trained band is a learned group
   delay. It also quantified the capacity intuition: the repo's codes are
   dense-ish (x_sparse 22–30% active, gate 3–7% ≈ the independence-null
   product), and for nonnegative codes crosstalk is a *coherent* positive
   bias (∝M stored items, not √M), giving M* ≈ N/a ≈ **4 items/head** at the
   repo's measured operating point. The K=2 collapse is what naive capacity
   physics predicts — no recipe story required. Corollary: **n-starvation is
   a live rival explanation for every negative in this repo.**
4. **The paper's own evidence for its signature claims is thinner than the
   repo assumed.** Working-memory-in-σ evidence = one activity-drop figure
   plus two post-hoc, correlational "concept synapses" (no intervention, no
   baseline given the same search budget); ~5% sparsity is stated
   inconsistently (x vs y) and measured at n=65536; the GPT-2 parity claim
   officially attaches to BDH-GPU′ (xLSTM-gated variant); no ablation of
   Q=K, RoPE-on-codes, gating, or layer sharing exists. **Zero replications
   or independent probes of any of it exist in public literature** (6 citing
   papers, none empirical about these claims). Phase 7 would be first.
5. **BDH-CQ is a system paper with a disclosed skeleton and a proprietary
   core** (S-update and recipe withheld; "linear attention is the simplest
   standalone realization" is their own licence for our stand-in). Its
   evaluation grammar — simultaneous-binding sweep 2→8, composition
   contrasts, supported-context rescues — is public and portable; its 96/96
   binding result at 150M brackets our question from above, and the 10–150M
   range is explicitly open territory.
6. **The panel converged hard.** All three lenses independently demanded:
   the same five preflight fixes (trainer honesty, position-offset reads,
   clean gate, scale-aware eps, emittable held-outs, randomized distance);
   key-sensitivity as a co-primary endpoint (the old positive's signature —
   EM 1.000 with key-sensitivity 0.000 — as the standing failure template);
   train-to-criterion with censoring rather than fixed budgets; ≥2 seeds
   with per-seed reporting; and the capacity null model pre-registered
   before training. Where they differ is emphasis: open-the-state surgery
   (mechanist), the head-to-head learnability + n-sweep (capability), the
   patch-stack ablations Q=K/RoPE/norm (theory).

## 4. Milestone 3 — the Phase 7 selection, and why

**The question Phase 7 asks:** *Is BDH's high-dimensional Hebbian state a
content-addressable working memory in practice — can the architecture learn
key-conditioned, distance-invariant, multi-fact recall once the positional
shortcut is structurally removed — and do the two axes the paper actually
bets on (n ≫ d; the unnormalized Hebbian sum) matter for it, in the
direction the paper predicts?*

Selection reasoning:

- It is the intersection of all three lenses: the capability head-to-head
  *is* the learnability face of the question; the capacity law and state
  anatomy are its physics face; raw-vs-denom and no-RoPE arms are its
  theory-falsification face. One task family, one instrument set, serves
  all three.
- Every prior negative is void on it (recipes never demanded it), so it is
  new science, not re-litigation; every prior *positive* is a shortcut on
  it, so the instruments that killed Phase 5 are exactly the controls here.
- It is the architecture's own load-bearing story (σ = working memory;
  Claim 7 capacity), attackable at 4090 scale, with a published null model,
  and with a fair chance of an *interesting positive* — the RoPE spectrum
  gives BDH ~50–60% quasi-position-invariant channels (verified §2), so the
  task is architecturally possible; the question is whether SGD finds it
  and what n buys.

**Core experiments (this pass; full pre-registration in
[`P7_DESIGN.md`](P7_DESIGN.md)):**

- **A — shortcut-proof content addressing, head-to-head.** Randomized
  episode geometry, K ∈ {1..4} facts, single uniformly-chosen probe,
  train-to-criterion. Arms: BDH mult-32 denom, BDH mult-32 **raw**
  (paper-faithful norm, first time on this task family), BDH mult-128 denom
  (first time in the paper's n≫d regime), BDH mult-32 **no-RoPE** (zeroed
  freqs — the "pure Hebbian" reduction), GPT-RoPE (positive control /
  ceiling; gates the whole phase), GPT data-truncated (a floor that
  actually floors). Co-primary endpoints: clean EM, key-sensitivity under
  full key sweep, wrong-key EM, distribution scoring.
- **B — capacity physics of the store.** Eval-time direct-write probe
  (write M facts through the real update, read each back position-
  correctly), on trained and untrained encoders, M = 1..32, vs the
  pre-registered Gaussian outer-product null at matched (N, D, measured a).
  Plus the activation-density census (x, y, gate) per arm — the first
  sparsity numbers ever taken on this lineage against the paper's ~5%.
- **C — state anatomy (conditional/cheap).** Write-ledger surgery on
  whichever arm content-addresses (else on the Phase-6 band-read
  checkpoints): fact-write deletion vs matched filler deletion, rotating-
  vs-quasi-static channel ablation, transplant with phase re-rotation.
  Identity test (no-op surgery ≡ plain forward) gates every number.
- **D — depth-as-iteration, free part.** Eval-time L-sweep 1..24 on all
  checkpoints (weight sharing makes depth an eval knob), with per-level
  ‖Δx‖ to detect fixed-point idling.

**Deferred, with reasons** (sequenced, not rejected): monosemanticity-with-
teeth (needs the mult-128 checkpoint this phase produces; full causal
battery is its own phase); BDH-CQ forced-channel training and the trained
R-axis (Phase 8 — meaningful only once base learnability under a valid
recipe is known); Q≠K encoder and decay-only factorial (stretch arms if
wall-clock allows); scaling past 25M (nothing to scale until a capability
exists).

**Anti-goals carried forward:** no fixed-step cross-architecture verdicts;
no claim without its mechanism-specific kill-control; no negative without a
passing positive control; every claim scope-tagged {norm} × {mult}; nothing
below n=200 eval episodes or 2 seeds promoted past "pilot".

---

## 5. Milestone 4 — what Phase 7 established (draft pending adversarial
## self-review; numbers in P7_RESULTS.md)

**The central answer (as restated by the R6 adversarial review).** The
Hebbian state *is* a learnable content-addressable working memory — the
capability the previous six phases never elicited exists, is
**demonstrated and replicated** (5 of 6 completed rope-BDH runs across
both norm variants and 3 seeds; cold acquisition at fixed budget a
lottery for denom, warm extensions 2-for-2 — see R1f's disclosure),
and lives demonstrably in S (full/reset/nofact =
0.945/0.00/0.01, `battery_bdh32d_f3_s0x.json`, reproduced under fresh
eval seeds; deleting a fact's ~7 writes ablates it; transplanting them
into a fresh state carries it at 0.98 with a donor-only floor of 0.000). What stood between the architecture and this capability was never
capacity or mechanism at 10M — it was the loss landscape: both
architectures sit in a query-blind basin under every recipe the old
program used, and both escape it under a distance curriculum that makes
binding the locally cheapest solution first. Query-conditioned selection
at this scale is **curriculum-bound, not architecture-bound** — and this
rhymes with why BDH-CQ needed its effort curriculum and target-is-loss
recipe.

**What is architecturally real, measured:**
1. *The store is physically weak at init and trainable past a fair
   baseline.* At init the state retrieves at chance even with perfect
   read keys (the template write burden + code geometry; a burden-
   matched independent-code null reproduces the curves, so the write
   *structure* is the binding constraint; n-scaling inert at matched
   density). Training executes the paper's "key preparation"
   (sparsification 55→20%, template down-weighting, decorrelation) and
   lifts trained retrieval **above** the burden-matched null (0.25 vs
   ~0.11 at M=32); behavioral M* = 4 facts at mult 32 by the
   pre-stated rule (pilot n).
2. *Rotation is a strong acquisition accelerant, plausibly a scaffold.*
   Phase 6 showed RoPE phases can be the whole learned solution; Phase 7
   shows the other side — with the positional encoding removed, no run
   left the query-blind basin within 24–48k steps (both seeds + one
   extension; censored ≠ cannot), while the content channels carry the
   key-specific signal once learned. The architecture's positional and
   content subspaces are functionally coupled during learning.
3. *The recipe selects the read structure.* Same architecture, three
   trained read types: narrowband delay filter (fixed distance),
   broadband query-blind retrieval (randomized distance), key-
   conditioned binding under a positional envelope (curriculum).
4. *Both norm variants learn; no norm-level speed or capacity ordering
   is supported at n=2 seeds* (criterion steps overlap; K8 spans
   .255–.825 uncorrelated with training length). The earlier
   speed-for-capacity tradeoff reading was withdrawn by the R6 review.
5. *Weight-shared depth is a dome peaked at the trained L*: L≤3 and
   L≥12 collapse to ~0 in every probed arm; near-depth robustness
   varies by arm. A pipeline for large deviations, not a loop.
6. *Acquisition, not converged competence, separates the architectures*:
   BDH needs ~1.5–4.6× the control's steps to criterion with ~2× seed
   variance (and cold-acquisition failures at fixed budget); at K≤4
   converged behavior is near parity, and no BDH behavioral advantage
   survived two-seed controls.

**Standing corrections to prior phases:** the old program's "content
addressing is the blocker" was true of its recipes, not of the
architecture; its K=2 negatives were unconverged and shortcut-confounded;
Phase 6's "positional addressing acquired instead of content addressing"
was a property of the fixed-distance family, one member of the read-
structure family above.

**What we still do not know (Phase 8 candidates):** whether n≫d buys
capacity after training (bdh128 in flight → H3); whether trained
variable-R unlocks iteration (BDH-CQ axis); whether monosemantic
synapse-level structure exists causally at mult 128 (the WriteSAE-style
battery, now feasible on this phase's checkpoints); whether the
curriculum lesson transfers to LM-scale pretraining mixes.
