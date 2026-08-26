# Chronology — BDH plasticity vs the KV cache

The full genealogy of this repo's experimental designs and results,
2026-08-12 → 2026-08-15, including the pivots in reasoning that shaped
each stage. Companion files: [`DESIGN.md`](DESIGN.md) (graft
pre-registration), [`N1_DESIGN.md`](N1_DESIGN.md),
[`N2_DESIGN.md`](N2_DESIGN.md), [`RESULTS.md`](RESULTS.md),
[`N1_RESULTS.md`](N1_RESULTS.md), [`N2_RESULTS.md`](N2_RESULTS.md),
[`ADVERSARIAL3.md`](ADVERSARIAL3.md),
[`references/prior_art_survey.md`](references/prior_art_survey.md),
[`references/community_bdh_repos.md`](references/community_bdh_repos.md).
The predecessor repo `/data/alchemical-rabbit/bdh-poc` (private on GitHub) is Phase 1.

## 0. The question and its decomposition

Original question: can BDH-style plastic associative memory (Dragon
Hatchling, arXiv:2509.26507) **replace, compress, or augment** the
long-term KV cache of a pretrained, frozen LM (Qwen3 family as goal
model)? Over five phases the question decomposed into a capability
ladder, because "working memory" dissolves into separate computational
phenomena once retrieval is not treated as the whole thing:

    binding acquisition → persistence → multiplicity → content
    addressing → transformation (latent iteration)

Every stage below either falsified a rung or localized a blocker.

## 1. Phase 1 — bdh-poc: graft ladder onto transformers (08-12 → 08-13)

Grafted the BDH write/read rule (sparse positive keys from hidden
states, Hebbian accumulation, read-out into logits) onto transformers,
with adversarial passes after each iteration. Ladder, all rungs negative
except one:

1–2. **Cache**: on a language-incapable toy (Qwen3.8-1.0B-A0.6B, ≈uniform
LM) the graft yields 71–100% novel-fact recall — but shuffled-memory and
random-key controls collapse it, and a model-free n-gram dict matches or
beats it whenever query surface overlaps the stored stream
(ITERATION3/ADVERSARIAL2). Verdict: kNN-style surface cache.
3. **Competence**: same graft on competent models adds nothing the model
already has.
4. **Routing**: residual injection can route content into a competent
model's computation, but an untrained read-out delivers the wrong slot.
5a. **Trained read-in**: no trained read-in map at a single site on a
frozen substrate fits (dead channel at init).
5b. **Co-adaptation**: from-scratch GPT (W=32 window) with a per-layer
Hebbian pathway = the only positive (beyond-window composition ≤0.62 in
2/3 seeds) — and it **lost retention mid-training**. Forced reliance was
the only recipe that ever created consumption.

Methodological inheritance (all used in later phases): pre-registration
with numeric bars; positive controls mandatory; deranged query order;
boring-baseline dict; instrument validation before interpretation;
document every failure.

## 2. Phase 2 — the frozen graft, properly controlled (08-14)

DESIGN.md pre-registered the claim, bars H0–H8, seven conditions
(fullKV, winKV, bdh, bdh-shuf, bdh-rk, dict, RAG), four probe forms
(same-format, same-cap, reformulated, reform-cap), stop rules. Subject:
frozen Qwen3-0.6B, byte-level Veldran nonce bindings, 512-token
StreamingLLM-style KV budget.

Instrument amendments found pre-results (§7b–7e): naive KV eviction
collapses the model (attention sinks — keep-first-8 fix); BPE merges a
trailing quote with the next char (probe redesign); chat-template tokens
at the generation boundary (skip-list); the fluency gate as first
designed measured context difference, not corruption (redesign); EM
window after observing reformulating behavior.

Results: **median retrieval rank 1, including reformulated queries;
generated EM 0.000 at every active β** (KL up to 0.9 — the boost acts,
recall doesn't); dict 0.44–1.00 same-format; interference/forgetting
unmeasurable at zero recall; updates vacuous; cross-prompt persistence
0.00 while dict occasionally lands.

Verdict: **interface failure** — the memory stores and content-addresses
(the pretrained geometry is semantic enough that a random-projection
Hebbian rule associates reformulated queries), but additive logit
injection is a vote after cognition has finished. The scale ladder
(9B/27B) was stopped: nothing about the failure suggests insufficient
semantic representation; scaling would expensively rediscover the same
interface problem.

## 3. Phase 3 — the reframe: community repos, BDH-CQ, adversarial pass 3
(08-15)

Inputs: five community repos (references/community_bdh_repos.md), the
four-day-old BDH-CQ paper (arXiv:2608.09888), and an external adversarial
commentary (gpt-5.6). ADVERSARIAL3.md adjudicates each claim and
self-critiques this repo.

What the ecosystem showed:

- **No one grafts onto frozen pretrained models.** jploski/bdh-transformers
  makes native BDH an HF citizen whose recurrent state *is* the cache;
  vision-bdh trains native BDH from scratch (Pre-LN + no-softmax finding,
  width-vs-depth question); all successful fast-weight systems
  (Infini-attention, MemoryLLM, DeltaNet/Titans) co-adapted model and
  memory. MemoryLLM's ablation (memory in one layer ≈ useless;
  throughout = works) is a published positive control for the interface
  failure.
- **BDH-CQ** demonstrates the strong version at 150M: inference inputs
  update recurrent memory; queries solved by **trained iterative latent
  reads** H_{r+1}=F_θ(H_r,S); 8 simultaneous bindings 96/96; but
  consumption is brittle (order>5 → 1/24; some compositions 0/72;
  conditional rule selection −43pp; unseen parameters 0%). Training is
  task-specific supervised (demonstrations → exact target = the loss; no
  filler dilution) — the inverse of any LM-pretraining recipe.
- **gpt-5.6's load-bearing corrections**: (i) bdh-attention is interface
  failure, not memory failure; (ii) N1 (then running) must not be read
  as a memory negative if its positive control fails — prerequisite
  first; (iii) the K=2 cliff prediction as a shortcut phase transition;
  (iv) P(y|x,ctx) → P(y) retreat as the collapse signature; (v) stop
  scaling cargo-cult-style.
- **Self-critique**: this repo had overstated N1 as "closed across three
  regimes"; corrected to *uncalibrated, not negative*. The
  pre-registration saved the experiment from its own interpretation.

## 4. Phase 4 — N1: native BDH, calibration science (08-14 → 08-15)

N1_DESIGN pre-registered: calibrate the GPT control first (answer-only
loss on recall episodes, ~64-nonce token vocab, ~10M params, ladder
gated by held-out EM ≥ 0.9), then the sharp BDH table.

- **Calibration lever real**: K=1 gate 0 → 1.0 by 3k steps (vs N1's
  original diluted recipe: 0.0 forever).
- **K=2 cliff**: 0.0625, flat under 2× steps.
- N1's original 3-seed zeros reclassified: prerequisite failure
  (gpt-full = 0 even with facts adjacent), not a memory negative.

## 5. Phase 5 — N2: decomposing the cliff, first narrow positive
(08-15)

- **Factorial** (trainK × evalK × target): the K=1 algorithm is
  **recency** (evalK=2: first-binding 0.0 / second-binding 1.0). K=2
  training doesn't extend it — it **mode-collapses**: evalK=1 drops to
  0.000 with fixed nonce outputs.
- **Collapse analysis**: KL(post‖prior) over nonces = 0.095 (collapsed)
  vs 0.37 (binding alive); collapse support disjoint from empirical
  frequency modes → learned attractors, i.e. SGD retreats from
  P(y|x,ctx) to the easiest unconditional estimator once recency stops
  being predictive. **Shortcut phase transition at K=2.**
- **Localizers**: positional K=2 ("first/second word") learnable
  (0.75–0.875); symbolic (`alpha = reso` / `alpha ?`) fails (≤0.125);
  content fails. ⇒ simultaneous multi-value storage exists;
  **query-conditioned selection is the blocker** — an
  addressing-acquisition failure, not storage or capacity per se.
- **D (persistence)**: at filler just beyond W=128, seed0 table
  bdh-full **0.792** vs bdh-reset 0.000 / bdh-nofact 0.083 / gpt-full
  0.042 / gpt-win 0.083 — the recurrent state transports the recency
  variable beyond the window while full attention cannot. First positive
  in the program; explicitly persistent-state transport, not associative
  memory. Seed1 table 0.042 → **seed-fragile at 10M**. 25M-wide GPT
  control uncalibrated (≤0.125) → cross-architecture contrast stays
  suggestive-only.

## 6. Final capability ladder and standing statements

    persistent single association (transport)   ~   seed0 .79 / seed1 .04
    multiple simultaneous associations          ~   positional .75 (1 seed)
    content addressing                          ✗   K=2 content & symbolic
    reformulation / updates / composition       ✗   Phases 1–2

Standing statements:

1. Hebbian plasticity as released **stores and retrieves but is not
   consumed**; consumption requires co-developed computation (Phase 1 5b,
   Phase 2, MemoryLLM ablation, BDH-CQ all agree).
2. The K=1 "success" is a recency heuristic; K=2 is a phase transition,
   not a smooth scaling curve — the addressing algorithm is the missing
   primitive.
3. The frozen-graft negative stands and is reinforced; N1 is a
   calibration result, not a memory negative.
4. BDH-CQ's positives live at 150M with target-is-loss training and
   trained latent iteration; nothing here contradicts them, and nothing
   here reaches them.

## 6b. Phase 6 — external adversarial review (08-15)

Full record: [`ADVERSARIAL_REVIEW.md`](ADVERSARIAL_REVIEW.md); scripts in
`review/`, measurements in `results/review/`. An outside pass reconstructed
this chain, re-ran the committed checkpoints, and ran one control the program
had not.

- **Reproduction is exact.** Both published D tables reproduce cell for cell.
  The reporting was never the problem.
- **Three harness defects, all suppressing.** (i) `eval_table.py` reads the
  carried-state query with RoPE phases restarted at 0, presenting every stored
  key at an offset never trained; (ii) seed 1's checkpoint records
  `n_layer: 12` for a 6-level model, and BDH's weight sharing lets it load
  silently; (iii) `gate_eval` passes the whole episode, so the answer sits in
  the context after a verbatim copy of the query. Corrected, **both seeds are
  200/200**, not 0.79 / 0.04 — the "seed-fragile" downgrade in §5 answered
  bugs, not the model.
- **The rung is misnamed.** Wrong-key probes score 1.000 and a sweep over all
  62 alternative nouns changes the argmax 0 times in 2976 probes, so it is not
  an association. The fact at the *trained offset* wins regardless of order, so
  it is not recency. Accuracy is band-pass in distance, and reading the query
  at a counterfactual RoPE position restores recall where the true position
  fails: the address is a **relative phase band**, and out of band the model
  falls back to an unconditional nonce prior — the same signature §5 attributed
  only to K=2.
- **The missing controls.** The same nanoGPT baseline with RoPE instead of
  learned absolute position embeddings, identical recipe and budget, reaches
  gate 1.0 by step 6000 and clean EM 1.000 — where the shipped control peaked
  at 0.125. And the shipped control itself, unmodified, reaches clean EM
  **1.000** at 36k steps instead of 12k, with a *broader* distance profile than
  BDH (0.995 at f=8, 0.840 at f=30) and the same query-blindness. So positional
  encoding governs how fast the shortcut is found, not whether it can be; D
  compared a converged BDH against an unconverged transformer at a fixed step
  budget. Standing statement 2's shortcut is positional addressing.
- **Phase 2's positive does not survive either.** The rank-1 retrieval
  diagnostic ran at `kv_budget=None`; under the 512-token budget it is median
  rank 24–26 of 227, at the non-target null.
- Four of the review's own nine claims were corrected by its own refutation
  pass; those corrections are carried in the review text.

## 6c. Phase 7 — the third pass: the valid experiment, run (08-15 → 08-16)

Full record: `P7_RESEARCH.md` (synthesis + thread selection),
`P7_DESIGN.md` (pre-registration + amendments F2/F3/§6d), `P7_RESULTS.md`
(R0–R7 + the R6 adversarial self-review); branch `fable-third-pass`,
PR #2 (genealogical, do not merge).

- **The recipe arc**: single-probe randomized-distance training leaves
  even the RoPE transformer query-blind (EM = 1/K, stored-nonce set
  tracked at 0.80 mass); multi-probe adds an elimination shortcut, same
  basin; a **distance curriculum** (binding locally cheapest first, then
  ramp) unlocks genuine key-conditioned binding in both architectures —
  faster than the flat recipe ever learned anything.
- **BDH binds**: K=4 EM 0.905–0.970 on held-out pairings across 3 of 4
  completed rope-BDH runs (both norms), query-blindness 0.00; the
  binding is in S (full/reset/nofact 0.945/0.00/0.01) and is a portable
  write-set (delete → 0.00, transplant → 0.98, donor floor 0.000).
- **Costs and caveats**: acquisition ~1.5–4.6× the control's steps,
  cold-acquisition lottery (denom 1/3); no-RoPE arms never left the
  blind basin (accelerant, plausibly scaffold); depth is a dome at
  trained L; norm-level speed/capacity orderings did not survive
  replication; one seed-1 checkpoint was overwritten by an undisclosed
  failed twin (disclosed in R1f after the review caught it).
- **Physics**: at init the state retrieves at chance even with perfect
  read keys (template write burden); training "prepares keys"
  (density 0.55→0.20→0.14 with n) and beats a burden-matched null;
  the n≫d store holds several-fold more at N=4096 (write-key 0.81 vs
  0.25 at M=32) while selection acquisition does not follow — storage
  scales, selection is curriculum-bound.
- **Method**: pre-registration with directional bars; three suppressive
  instrument traps avoided by construction (position-correct reads,
  emittable held-outs, criterion training with censoring); a 9-referee
  adversarial self-review corrected 12 claims before close (2 refuted,
  the capacity-null comparison reversed pro-thesis).

## 7. Next experiments (in order)

1. **Calibrate K=2 content addressing at scale** (25–50M, more data or
   better objective; wide-vs-deep contrast makes emergence architecture
   science) — the true BDH working-memory claim test.
2. **Robust persistence at scale** (seeds × scale until the transport
   rung stabilizes).
3. **BDH-CQ latent-iteration axis** (fixed S, vary R, transformation
   over stored bindings) only after 1.

## Appendix — file map

    DESIGN.md, RESULTS.md          Phase 2 graft experiment
    N1_DESIGN.md, N1_RESULTS.md    Phase 4 native calibration
    N2_DESIGN.md, N2_RESULTS.md    Phase 5 decomposition + D
    ADVERSARIAL3.md                Phase 3 adjudication + self-critique
    references/prior_art_survey.md       KV-cache/memory literature
    references/community_bdh_repos.md    five community repos, code-level
    n1/, n2/                       trainers, batteries, analyses
    results/                       JSONL logs, checkpoints, figures
