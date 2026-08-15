# Results: BDH-style Hebbian memory vs the KV cache of frozen Qwen3-0.6B

Date: 2026-08-14. Design, bars and stop rules: [`DESIGN.md`](DESIGN.md)
(pre-registered in commit `04a5357`, before any result). Prior art:
[`references/prior_art_survey.md`](references/prior_art_survey.md).

## Verdict

**The claim is falsified.** A BDH-style inference-time Hebbian memory,
written from the hidden states of a frozen Qwen3-0.6B reading a stream
under a 512-token KV budget, **does not restore any of the evicted
information** the model can no longer attend to — 0.000 exact-match recall
across all four probe forms, all injection strengths β ∈ {4…96}, all
trials. A model-free n-gram dictionary (the "boring baseline") achieves
0.44–1.00 on the same-format probes where the Hebbian memory achieves
nothing. **H1 is rejected; per the pre-registered stop rule, claim C is
dead at 0.6B.** E3–E6 below run as characterization diagnostics, carrying
no claim.

The falsification is *not* "the memory stores nothing". Pure retrieval
read-out (no generation) places the target token at **median rank 1** in
every probe form, including reformulated questions whose surface never
matches the stored facts. The failure is a **retrieval–consumption gap**:
the information is in the memory and addressable by content, but additive
logit injection at the unembedding cannot make a competent model consume
it. The mechanism that worked on bdh-poc's language-incapable toy model
(where the memory *supplied* recall the model lacked) supplies nothing
here, where it can only *compete* with the model's own strong formatting
and reformulation priors.

**Scale-up ladder, closed at rung one.** The pre-registered plan was
Qwen3-0.6B → Qwen3.5-9B → Qwen3.8-27B *only if the mechanism survives*.
It does not survive at 0.6B — and not from a scaling artifact (the
failure is architectural, located at read-in, and the survey shows every
mechanism of this family needed training to become usable at any scale),
so the ladder stops. The toy `Qwen3.8-1.0B-A0.6B` was disqualified as a
KV subject up front (DESIGN.md §3): its next-token distribution is
≈uniform, so it has no KV-cache function to replace.

## Setup

- **Subject**: `Qwen/Qwen3-0.6B` (frozen, bf16, RTX 4090). 28 layers,
  GQA 16/8, head_dim 128, 151936 vocab. KV cost ≈ 112 KB/token.
- **Stream**: 16 capitalized nonce-word facts over common nouns
  ("In the Veldran language, the word for \"boat\" is \"Like\". For
  example, …"), followed by deterministic neutral filler (1k–16k tokens).
- **Budget**: `winKV` = StreamingLLM-style 512 tokens (8 never-evicted
  sinks + 504 recent; DESIGN.md §7b — naive tail-only eviction collapses
  this model via the attention-sink phenomenon).
- **Memory**: 8192-neuron random-projection keys, Hebbian writes at every
  stream position, centered cosine read added to logits after a 10-token
  generation gate (DESIGN.md §7e).
- **Probes**: same-format prefix, same-format-cap, reformulated question,
  reformulated-cap. Query order deranged; primary metric first query.
- **EM12**: target token within first 12 generated tokens with no other
  stored nonce before it (window chosen so fullKV's reformulating answers
  pass; late repetition-echoes of boosted tokens are not credited).
- **Controls**: fullKV (upper bound), winKV (floor), bdh-shuf / bdh-rk
  (negative), n-gram dict with window-scan read (boring baseline),
  RAG prepending from a paraphrased copy of the facts (augmentation).

Six pre-results amendments (DESIGN.md §7b–7e) fixed instrument defects
found before TEST scoring; all bars unchanged.

## E0 — instrument validation: PASS

| check | result |
|---|---|
| fullKV EM (same-format, 1k filler) | 0.94 (all) / 1.00 (first) — bar ≥ 0.9 ✓ |
| winKV EM | 0.00 — bar ≤ 0.1 ✓ (facts truly evicted) |
| channel live at β=24 | mean KL 0.32 ✓ |
| empty-memory identity (amended H4a) | byte-identical to winKV ✓ |
| no-fact degeneration (amended H4b) | none ✓ |

## E1/E2 — replacement and probe forms

EM12(all), mean of 3 independent trials (TEST, β_bdh=0 by the
pre-registered pick rule — see supplementary sweep below for active β;
β_dict=32):

| condition | same | same_cap | reform | cap |
|---|---|---|---|---|
| **fullKV** (upper bound) | **0.958** | **0.896** | **0.667** | **0.333** |
| winKV (floor) | 0.000 | 0.000 | 0.000 | 0.000 |
| winKV+bdh (β=0, vacuous) | 0.000 | 0.000 | 0.000 | 0.000 |
| winKV+bdh-shuf | 0.000 | 0.000 | 0.000 | 0.000 |
| winKV+bdh-rk | 0.000 | 0.000 | 0.000 | 0.000 |
| winKV+dict | **0.438** | 0.000 | 0.000 | 0.000 |
| winKV+rag | 0.042 | 0.021 | 0.000 | 0.000 |

DEV sweep (disjoint vocabulary): `winKV+dict` reaches **1.000** EM at
β≥32 on same-format probes; `winKV+bdh` is 0.000 at every β ∈ {0…96}
while its channel KL rises 0 → 0.9 (the boost acts, recall does not).
DEV `winKV+rag`: 0.06.

Reading the table honestly:

- The dict's same-format success is real but bounded: it needs verbatim
  surface overlap, so it scores **zero** on every reformulated or
  case-shifted probe by construction. It is a surface cache, as
  bdh-poc's frozen-graft conclusion predicted.
- The dict's failures are instructive: template regurgitation with
  slot-swapped content ('the word for " " is "apple"'), and
  boost-driven repetition loops. EM12 was introduced after finding that
  full-generation scoring credited late echoes inside those loops.
- fullKV itself solves only 1/3 of cap probes — forcing the case of a
  nonce the model only ever saw quoted is hard even with full attention.
  Bars for the cap form must always be read relative to this ceiling.

## The retrieval–consumption gap (supplementary sweep)

Pure Hebbian read-out at the query hidden state, no generation involved:

| probe form | mean retrieval rank | median | mean margin |
|---|---|---|---|
| same | 1.8 | 1 | 0.028 |
| same_cap | 2.4 | 1 | 0.007 |
| reform | 1.4 | 1 | 0.022 |
| cap | 2.1 | 1 | 0.012 |

The memory's addressing is genuinely content-based — it survives complete
surface reformulation of the query, which is more than the n-gram dict can
do. But the margin between target and runner-up is ≤ 0.03 centered-cosine,
so even β=96 produces ≲ 3 logits of differential while the base model
holds the correct token at rank ~10–30 behind much larger gaps (ranks
14–22 under β=96 boost, never rank 1). Generation with the active memory
at β ∈ {16, 32, 64, 96}, all four probe forms: **EM = 0.000 everywhere**,
for real and shuffled memories alike. One measurable signature of
structure: at β ≥ 32 the real memory suppresses the model's repetition
loops (rep4 0.81→0.00 on same-format) while the shuffled memory does not —
the memory changes generation statistics without informing them.

## E3 — interference (diagnostic)

Confusable distractors (nonce values reused with other subjects,
interleaved into the filler) change nothing measurable, because the
memory arms have no recall for interference to act on:

| arm | fullKV same | fullKV reform | dict same | bdh same |
|---|---|---|---|---|
| plain | 1.00 | 0.56–0.62 | 0.50–0.56 | 0.00 |
| distractors | 1.00 | 0.62–0.69 | 0.50–0.62 | 0.00 |

Lure probes (4 keys per trial never defined): **0.00 hallucinated storage
in every condition** — under winKV, winKV+bdh and winKV+dict the model
answers with plausible English nouns ("fruit", "village", "corn",
"drum"), never a stored nonce, and the outputs are byte-identical across
conditions. The boost does not even bias the model toward the stored
vocabulary when nothing is owed.

## E4 — updates (diagnostic)

Fact at position p, explicit correction block after the filler
(**in-window** at query time), then probes. P(latest) / P(old), 2 trials:

| arm | same | reform |
|---|---|---|
| fullKV | 1.00 / 0.00 | 1.00 / 0.00 |
| winKV | 1.00 / 0.00 | 0.88–1.00 / 0.00 |
| winKV+bdh (d=1.0) | 1.00 / 0.00 | 0.88–1.00 / 0.00 |
| winKV+bdh (d=0.999, unnorm) | 1.00 / 0.00 | 0.88–1.00 / 0.00 |
| winKV+bdh (d=0.99, unnorm) | 1.00 / 0.00 | 0.88–1.00 / 0.00 |

The corrections are in the window, so even winKV reads them directly and
every arm answers with the latest value. The point of diagnostic
interest: the Hebbian store still holds the *old* bindings at full
strength (additive writes do not overwrite), yet P(old) = 0.00
everywhere — the stale associations cannot drag the model backward any
more than the fresh ones can pull it forward. Update failures predicted
by the FWP/Infini line never get the chance to appear; consumption, not
overwriting, is the binding constraint. When the correction is what the
window lacks, this design has nothing to offer by construction (the
correction is exactly the evicted-information case already settled).

## E5 — forgetting curve (diagnostic)

Filler length sweep 1k → 16k, EM(all), 2 trials:

![forgetting](results/fig_forgetting.png)

`fullKV` is flat at 0.94–1.00 across all lengths (Qwen3-0.6B's 40k
context handles 16k with room; no forgetting to match). `winKV` and
`winKV+bdh` are 0.00 at every length. H7 is vacuous: the memory cannot
forget what it never delivered.

## E6 — delayed relevance and persistence (diagnostic)

- **E6a (passphrase at stream start, 8k tokens before it matters):**
  bdh adds nothing (0/2 trials). Caveat: the probe wording invited the
  model to answer with the category word ("passphrase") rather than the
  value, so fullKV scored only 1/2 — the delayed-relevance probe is
  confounded at the positive-control level and this arm is reported as
  defective rather than interpreted.
- **E6b (two-hop, facts 4k apart):** every arm fails, fullKV included
  (answers with category labels; one value surfaces in one trial). No
  bdh effect in either direction.
- **E6c (cross-prompt persistence — the capability KV caches
  structurally lack):** facts taught in prompt 1, fresh chat in
  prompt 2. winKV 0.00 (by construction), **bdh 0.00 both trials**,
  dict 0.12 / 0.00 (one key of eight answered once, by verbatim
  surface match — the store persists even when the cache cannot). The
  one regime where the KV cache offers zero competition, the Hebbian
  memory still contributes nothing while the plain dictionary at least
  occasionally lands a hit.

![beta sweep](results/fig_beta_sweep.png)
![retrieval ranks](results/fig_retrieval_ranks.png)

## Storage accounting

Per TEST stream (4595 tokens: 16 facts + 4k filler); the 512-token budget
evicts ≈ **468 MB** of bf16 KV:

| store | size | vs evicted KV |
|---|---|---|
| Hebbian memory (≈225 distinct tokens × 8192 f32) | 7.4 MB | 63× smaller |
| n-gram dict (n≤8, 7704 entries, pickled) | 227 KB | ~2000× smaller |
| fixed-size σ-matrix variant (8192² f32, reference) | 256 MB | 1.8× larger |

The dict is three orders of magnitude smaller than the Hebbian store *and*
outperforms it on the only probe form where the memory scores anything at
all. Compression ratios are real but irrelevant without recall; reported
so the negative result is fully specified.

## Instrument failures encountered (all pre-results unless noted)

1. **Naive KV eviction collapses the model** (§7b). Keep-first-8-sinks
   fixes it — StreamingLLM's attention-sink phenomenon, reproduced here
   as an instrument-validation finding.
2. **Chat-template tokens at the generation boundary** (§7e) broke dict
   tail matching; special-token skip list added.
3. **Trailing-quote BPE merge** (§7e): `is "` at a probe end never
   token-matches `is "X` in stored text because the quote merges with the
   following character. Probes now end mid-quote.
4. **The fluency gate as first designed measured the wrong thing** (§7c):
   winKV vs fullKV agreement on a no-fact prompt is 0.06 with both
   outputs perfectly fluent — conditions with different context disagree
   by construction. Replaced by empty-memory identity + degeneration
   checks.
5. **EM scoring inflation** (found post-DEV on recorded generations,
   before TEST was scored): boost-driven repetition loops eventually echo
   the target token; full-generation scoring credited those. Restricted
   to a 12-token answer window; late echoes reported separately.
6. **`enable_thinking=False` renders an empty-think block** in this
   tokenizer's template — the inverse of the naive expectation; verified
   before use rather than assumed.
7. **β=0 selected for TEST by the pre-registered rule** because DEV-best
   EM was 0 everywhere; the supplementary sweep (dev2) was added to
   characterize bdh at active β rather than let a vacuous TEST arm stand
   as the only evidence.
8. KL = nan at dict β=96: log-KL on a zero-probability token under the
   boosted distribution; recorded as instrument artifact, not a result.
9. **Lure probes crashed the harness** (they have no target by design);
   fixed before the clean E3 run.
10. **E6a/b probes invite category-word echoes** ("What is the
    passphrase?" → "passphrase"): fullKV's positive control passed only
    1/2 on E6a. Reported as a defective probe rather than papered over;
    E6c (persistence) is unaffected.

## Interpretation

The survey found no prior zero-training Hebbian graft on a frozen
pretrained LLM; the closest mechanism (Infini-attention's
`M += σ(K)ᵀV` / `σ(Q)M`) only works after continued pre-training, and
its authors additionally needed a learned read-out gate and a delta-rule
write to tame interference. Our result says *why* the frozen graft fails
in a specific, located way:

1. **Write side is fine.** Hidden states of a competent model are usable
   content addresses (rank-1 retrieval, reformulation-tolerant). This
   extends bdh-poc's finding from a toy to a competent model.
2. **Store side is marginal.** Margins of 0.007–0.028 with 200 entries at
   8192 dims are already thin; the FWP/DeltaNet capacity results predict
   collapse as entries grow. We did not reach capacity; interference was
   not the binding constraint at this scale.
3. **Read-in side is the failure.** Additive logits at the unembedding
   compete with a model whose own distribution is strongly committed
   (formatting, reformulation, template regurgitation). bdh-poc's toy
   had no such prior — the memory was the only signal, so any signal
   won. On a model that can compute, the memory must *override*, and a
   diffuse whole-vocabulary boost cannot. DESIGN.md §8 anticipated
   exactly this candidate explanation for F2.

### What would have to change (not done here)

- A trained read-in channel at an earlier site (residual stream, per
  layer) — but bdh-poc iteration 5a found the frozen-substrate read-in
  map untrainable at the final layer, and MemoryLLM needed the mechanism
  trained into all layers.
- Delta-rule writes (Infini Linear+Delta) to fix updates/interference —
  moot until consumption works at all.
- Co-training the model with the memory — bdh-poc iteration 5b/adversarial2
  found co-training creates a usable interface in 2/3 seeds and then
  loses it mid-training. The ladder is uphill at every rung.

The honest summary: **BDH-style plastic associative memory, grafted
without training, is not a KV-cache substitute for a competent frozen
model. It stores and retrieves; it is not consumed. Where it is beaten by
a dictionary it is beaten; where a dictionary cannot go (reformulated
queries, cross-prompt persistence), it retrieves but cannot speak.**

For the task brief's four behaviors beyond retrieval: interference (E3)
and forgetting (E5) are unmeasurable on a mechanism with zero recall;
updates (E4) show stale bindings are harmless only because all bindings
are impotent; delayed relevance (E6) shows nothing, including in the
cross-prompt regime that KV caches structurally cannot reach — the
"augment" version of the claim fails along with "replace" and
"compress".

## Successor experiment: native BDH (N1, then N2)

N1 (N1_RESULTS.md) trained native BDH from scratch (~6.4M, 3 seeds,
byte-level episodes) and hit a prerequisite failure: gpt-full = 0 even
with facts adjacent, so bdh-full = 0 is uninformative about memory
(the control never learned novel binding either). Adversarial pass 3
(ADVERSARIAL3.md), informed by BDH-CQ (arXiv:2608.09888), reclassifies
the native regime as **uncalibrated, not negative**, and shows Pathway's
own positive recipe is precisely the inverse of N1's curriculum (the
binding target IS the loss; trained iterative reads; ≥150M). The
interface-failure finding of the frozen graft stands and is reinforced.
N2 (N2_DESIGN.md) calibrates the prerequisite first (answer-only loss,
small vocab, ≥10M, ladder gated by held-out EM), then runs the sharp
four-way table gpt-full / gpt-win / bdh-reset / bdh-full — the first
valid attack on the working-memory claim.
