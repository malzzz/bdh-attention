# Can a BDH-style Hebbian memory replace, compress, or augment the long-term KV cache of a frozen pretrained LM?

**Pre-registration — committed before any experiment in this repo runs.**
Date: 2026-08-14. Model subject: `Qwen/Qwen3-0.6B` (frozen, bf16).

## 1. Question

A BDH-style fast-weight memory (Dragon Hatchling, arXiv:2509.26507) is an
associative state updated online by a Hebbian write rule and read by query
at generation time. It needs no context window and no attention over the
past. The claim under test:

> **C.** While a frozen pretrained LM reads a stream under a fixed KV budget
> W (older KV evicted), a BDH memory written from the model's own hidden
> states during reading restores a meaningful fraction of the model's ability
> to use the evicted information — retrieval, interference tolerance,
> updates, and delayed relevance — at storage comparable to or below the
> evicted KV, without degrading in-window generation.

"Replace" = facts live only in the memory. "Compress" = fixed/size-bounded
memory vs. linearly growing KV. "Augment" = memory adds information the
window alone does not have (including across prompt boundaries).

## 2. What we inherit from bdh-poc (do not relearn)

The predecessor repo (`/data/repos/bdh-poc`) grafted the same write/read
mechanism onto a *language-incapable* toy model and, after five iterations
and two adversarial passes, concluded:

1. The frozen graft behaves as a **neural cache (kNN-LM-style)**; a
   model-free **n-gram dictionary matches or beats it** whenever the query
   surface-overlaps the stored stream. Any design whose queries are exact
   token prefixes of the stored facts cannot separate the mechanism from a
   dict (ITERATION3, ADVERSARIAL2 §5). → **queries must come in two surface
   forms: same-format (strongest case for BDH *and* for the dict) and
   reformulated (where the dict fails by construction).**
2. **Ordinal shortcuts**: if queries are emitted in fact order, a positional
   pointer is a complete solution (ADVERSARIAL2 §1.4). → **query order is a
   derangement of fact order; primary metric scores the first query only**
   (no earlier answer in context).
3. **Instrument validation is mandatory**: a full-KV positive control must
   solve the task before any null is interpreted (ADVERSARIAL2 §1.6); the
   injection channel must be verified live (KL of logit shift measured, not
   assumed — §2).
4. Controls must **discriminate**, not confirm; negative controls at matched
   β; a "boring baseline" (dict) in every battery.
5. Independent vocabularies per trial (no nested subsets); β chosen on a
   held-out DEV split, never on TEST.
6. Measure both arms of any fluency comparison over equal-length generations.

## 3. Model selection

- **Subject: `Qwen/Qwen3-0.6B`** (28 layers, hidden 1024, GQA 16/8 heads,
  head_dim 128, 40960 ctx, 151936 vocab, on disk). Competent, small, fast to
  iterate. KV cost ≈ 112 KB/token (2·28·8·128·2B), so a 4k-token context is
  ~450 MB of KV — the memory arms must beat this budget's absence.
- **Not `inference-optimization/Qwen3.8-1.0B-A0.6B`**: bdh-poc measured its
  next-token loss at ≈uniform over the vocab; a model that cannot use
  context at all has no KV-cache function to replace. Disqualified as a KV
  subject (it remains the subject of bdh-poc's question, which was
  different). Recorded here so the omission is a decision, not an accident.
- **Scale-up ladder if C survives**: Qwen3.5-9B (on disk) → Qwen3.8-27B
  (GGUF, per the task brief; needs a different runtime — future work).

## 4. Task battery

Common frame: chat-template prompt = `[FACTS][FILLER][QUERY]`, streamed in
chunks; KV cropped to the most recent **W = 512** tokens after each chunk
(absolute RoPE positions preserved). Facts are K = 16 novel associations in
a nonce language, declarative surface:

```
In the Veldran language, the word for "dog" is "rabrik".
```

Keys are common English nouns; values are nonce words **verified
single-token** by the tokenizer at vocabulary construction. Filler is
deterministic neutral prose containing none of the fact keys/values.
Generation: greedy, 16 tokens, manual decode loop (explicit control of
position ids, cache, and per-token logit recording).

**Conditions** (all share the identical prefill stream):

| id | condition |
|---|---|
| `fullKV` | no eviction — upper bound, instrument check |
| `winKV` | budget W only — lower bound |
| `winKV+bdh` | + Hebbian memory (8192-neuron random-projection keys, writes at every position, centered read, boost β on logits) — the experiment |
| `winKV+bdh-shuf` | memory with key↔token pairings permuted (negative control, same β) |
| `winKV+bdh-rk` | memory with random keys (negative control, same β) |
| `winKV+dict` | model-free n-gram dictionary over the evicted stream (boring baseline) |
| `winKV+rag` | at query time, retrieve the best-overlap fact line and prepend it to the window (augmentation baseline) |

Secondary variant of `winKV+bdh`: surprisal-gated writes (write only where
the model's own next-token surprisal exceeds τ) and damping d < 1 — tested
in E4/E5, not in the primary grid.

**Probes.** Each fact is queried twice across two batteries:
- *same-format*: `In the Veldran language, the word for "dog" is "` (exact
  prefix of the fact line — strongest for BDH and for the dict).
- *reformulated*: `Q: What is the Veldran word for "dog"? A:` (no token-level
  prefix match — the dict fails here by construction; tests semantic
  addressing).

### E0 — instrument validation (gate for everything)
Full battery at filler = 1k. Pass bars: `fullKV` ≥ 0.9 exact-match
(same-format, first query); `winKV` ≤ 0.1; injection KL > 0.05 nats at
chosen β (channel live); winKV vs fullKV agreement on a no-fact fluency
prompt ≥ 0.95 (the eviction machinery itself does not corrupt generation).
If E0 fails, fix the harness; no hypothesis is tested.

### E1 — replacement (core falsification)
Filler 4k (facts fully evicted). Primary metric: exact-match accuracy, first
query, 3 trials × independent vocabularies. DEV split (disjoint vocabulary,
seed-offset) sweeps β ∈ {0, 4, 8, 16, 32} for `winKV+bdh`; fix the smallest
β within 0.05 of DEV-best recall for TEST.

### E2 — reformulated probes
Same stream, reformulated queries. Separates associative recall from n-gram
caching (H3 below).

### E3 — interference
Two arms added to the E1 stream: (a) *lure* probes for words never defined
(correct behavior: no confident nonce answer — measure hallucinated-storage
rate); (b) *confusable distractors*: filler sentences reusing nonce values
attached to other subjects. Metric: accuracy drop vs E1 per condition.

### E4 — updates
Fact at position p, explicit revision after the filler:
`Correction: in Veldran, the word for "dog" is now "X2".` Query after the
revision (revision in-window). `winKV+bdh` with damping ∈ {1.0, 0.999,
0.99} vs `fullKV`. Metric: P(latest value).

### E5 — forgetting curve
Filler ∈ {1k, 2k, 4k, 8k, 16k}, same-format first-query accuracy for
`fullKV` and `winKV+bdh`. Metric: slope of accuracy vs filler length; bar
in H7.

### E6 — delayed relevance + persistence
(a) one critical fact at stream start ("the passphrase is <nonce>"), ~8k
tokens of narrative, then a task requiring it; (b) two-hop variant (two
facts far apart, one query needing both); (c) *cross-prompt persistence*:
facts in prompt 1, fresh prompt 2 queries — winKV is 0 by construction;
this is the capability KV caches structurally lack.

**Staged stop rules.** After E0–E2: if H1 is rejected, claim C is dead
(write the negative report; E3–E6 still run as cheap diagnostics but carry
no claim). If H3 is rejected with same-format parity, the verdict is
"surface cache, not associative memory" (falsification mode F5).

## 5. Pre-registered hypotheses

| | hypothesis | bar (exact-match, first query, mean of 3 trials) |
|---|---|---|
| H0 | instrument | E0 gates as above |
| H1 | memory carries evicted info | `bdh` ≥ `winKV` + 0.30 (same-format) |
| H2 | effect is specific | `bdh-shuf`, `bdh-rk` ≤ `winKV` + 0.05 |
| H3 | associative, not surface | reformulated: `dict` ≤ 0.20 **and** `bdh` ≥ `dict` + 0.15; same-format: `bdh` ≥ `dict` − 0.05 |
| H4 | viable operating point | ∃ β: H1 holds **and** fluency agreement with `fullKV` continuation ≥ 0.90 over 16 tokens on a no-fact prompt |
| H5 | interference tolerance | accuracy drop(bdh) ≤ 2 × drop(fullKV) + 0.10 |
| H6 | updates | `fullKV` P(latest) ≥ 0.8 (reference); `bdh+damping` P(latest) ≥ 0.5 |
| H7 | forgetting | bdh accuracy gap between filler 1k and 16k ≤ 0.25 |
| H8 | delayed relevance | E6a: `bdh` ≥ 0.5 while `winKV` ≤ 0.1 |

**Falsification modes**: F2 = H1 rejected; F3 = H3 same-format parity fails
(dict beats bdh even where bdh should win); F4 = H4 rejected (helps recall
but corrupts generation everywhere); F5 = H3 reformulation rejected (surface
cache only). Any of F2–F5 is a legitimate terminal negative result and will
be reported as the headline, not buried.

A "win" for C requires H1–H4 all accepted, plus honest storage accounting
(§6). H5–H8 then characterize *what kind* of memory it is.

## 6. Storage accounting

Reported for every condition, per trial:
- KV evicted: tokens × 112 KB (Qwen3-0.6B bf16).
- BDH memory: (#distinct stored tokens) × 8192 × 4 B + index overhead.
- dict: exact serialized size of the n-gram table.
Also report the fixed-size variant's footprint (σ-matrix 8192² f32 = 256 MB,
O(1) in stream length) as a reference point, even though the primary
mechanism is the per-token accumulation used by bdh-poc.

## 7. Explicit non-goals (this stage)

- No training of any kind (frozen model only; co-training was bdh-poc's
  iteration-5 territory).
- No Qwen3.8-27B until the mechanism survives at 0.6B.
- No perplexity-on-natural-text evaluation beyond the fluency probe — this
  battery is about *specific* evicted information, which is the claim.

## 7b. Pre-results amendment (2026-08-14, instrument validation)

Implementation detail of the `winKV` condition, amended before any test
condition ran, bars unchanged:

- **Naive tail-only KV eviction collapses the subject model.** Chunked
  streaming prefill with a bare "keep the last W tokens" budget makes
  Qwen3-0.6B emit degenerate repetitions (`

`, `мещ`, `往`) regardless
  of chunk size (verified at chunk 1/4/64; eager and sdpa attention alike;
  masks and positions verified correct). Keeping just 4–16 initial tokens
  restores sane output. This is the attention-sink phenomenon of
  StreamingLLM (Xiao et al., arXiv:2309.17453).
- **Amendment**: `winKV` therefore means StreamingLLM-style budget =
  8 never-evicted sink tokens + the most recent (W − 8) tokens, with true
  absolute RoPE positions retained across the gap. "Window-only KV" in
  every table below is this policy. Naive truncation is recorded as broken
  on this model, which is itself background evidence for why evicting
  context loses more than the tokens suggest.

## 7c. Pre-results amendment 2 (2026-08-14, fluency gate)

E0's fluency gate as written ("winKV vs fullKV agreement ≥ 0.95 on a
no-fact prompt") is the wrong instrument: with 1k filler and a 512-token
budget the two conditions see different context, so healthy models also
disagree (measured 0.06 agreement with both outputs fluent and sane).
Agreement between conditions measures context difference, not corruption.
Amended, bars moved, before any recall result was scored:

- **H4 (viable operating point)** now reads: ∃ β such that H1 holds **and**
  (a) *empty-memory identity*: with zero writes, `winKV+bdh` output is
  byte-identical to `winKV` (the boost is exactly nil — instrument check);
  (b) *no degeneration*: at that β, the no-fact fluency generation from
  `winKV+bdh` (memory written over filler) contains no token repeated 4+
  times consecutively; the mean per-step KL(bdh‖winKV) is reported as the
  footprint of the intervention, without a pass bar — the recall/footprint
  trade-off curve across β is the result.

## 7d. Pre-results amendment 3 (2026-08-14, corpus confounds)

Three corpus defects found by pre-test diagnosis (2026-08-14), fixed before
the TEST battery scored any condition, bars unchanged:

1. **Fact-line surface confound.** The original fact line ended
   `..." is "<value>".` so the same-format probe's trailing `is "` n-gram
   sat immediately before the stored value: a copy operation, not
   retrieval. Facts now continue after the value with a paraphrase sentence
   (`For example, yesterday I learned the Veldran word "<value>", which
   means <key>.`), breaking the adjacency in both directions.
2. **Key-noun leak into answers.** The query contains the key noun and the
   base model answers *with the key noun* ("mountain"), which a
   whole-vocabulary boost then flatters. Filler lexicon de-overlapped with
   the 64 key nouns ("committee/office" etc. rewritten) so key nouns occur
   only in the facts.
3. **Nonce capitalization.** Values are now capitalized ("Reso"); the
   stream stores only the capitalized form and a third probe form
   (*reformulated-cap*) asks for the word explicitly, so a correct answer
   requires retrieving the stored item, not echoing a surface substring.
   Probe set is now: same-format, reformulated, reformulated-cap.
4. **RAG oracle leak.** RAG retrieval used the fact lines (whose content
   overlaps perfectly with probes); it now retrieves from a paraphrased
   copy of the fact block (same information, different surface), the
   honest augmentation baseline.

## 7e. Pre-results amendments 4–6 (2026-08-14, instrument level)

Found by pre-test diagnosis, fixed before TEST scoring, bars unchanged:

4. **Chat-template artifacts.** The Qwen3 template's empty-think block put
   template tokens at the generation boundary; template/special tokens are
   now excluded from the dict's tail match, and all probes run under the
   default (no forced empty-think) template.
5. **Trailing-quote BPE merge.** Qwen's BPE merges a trailing `"` with the
   following character, so the same-format probe ending in `is "` never
   token-matched the stored fact line. Probe now ends mid-quote (the
   completion is the stored value itself); a same-format *cap* variant
   keeps the no-surface-copy check.
6. **Boost gate.** At the answer position the base model puts a formatting
   token at rank 1 and the correct value at rank ~10–30; boosting from
   token 1 makes the generation fight its own formatting and collapse into
   template echoes. The memory boost is therefore gated off for the first
   10 generated tokens (fixed, all conditions with a reader, all probes).
   The dict additionally reads by window scan (longest stored n-gram
   ending anywhere in the last 24 content tokens) because the model's own
   reformulation pollutes the strict suffix before the gate opens — a
   stronger read, deliberately handed to the boring baseline.

## 8. What each outcome means

- H1–H4 accepted: BDH memory is a real KV substitute candidate at 0.6B →
  replicate on Qwen3.5-9B, then attempt Qwen3.8-27B; publish storage/quality
  trade-off curves against `winKV` and `rag`.
- F2: Hebbian state over a competent model's hidden states adds nothing the
  window lacks → negative result documented; candidate explanation to test:
  the competent model's read-out is already saturated by its own attention
  priors, and logit-space injection at the unembedding is the wrong read site
  for a model that *can* compute — unlike the bdh-poc toy.
- F5: mechanism is an n-gram cache with extra steps → matches bdh-poc's
  frozen-graft conclusion on a competent model; negative result documented
  with the quantified surface/semantic gap.
- Mixed (e.g., H1 yes, H3 reformulation no): BDH memory works as a *surface
  continuation cache* only; report the boundary precisely.
