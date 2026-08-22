# E1b preregistration — forced-choice likelihood readout of the E1 episodes

**Status: PRE-REGISTRATION ONLY. Committed alone before any run, per the
Phase-9 convention. Nothing in this document is a result.**

## The question E1 left open

E1 (`results/p9/e1_pretrained.md`, `837fb12`) scored the Track-A families
against pretrained Qwen3.8-27B with greedy generation exact-match and found a
split by family: rec 0.641, u 0.336, ff 0.226 (value-trial), par 0.000, with
raw ≫ chat everywhere. Generation-EM is a *superset* behavior (retrieve AND
produce), so E1's preregistration stated explicitly that a fail cannot
separate memory from production. The acute case is **par = 0.000**: is parity
genuinely unrepresented, or does the model retrieve it and fail to produce
the answer format? The same question shadows the partial u/ff numbers.

E1b resolves this by re-reading the SAME episodes with an instrument that
removes production entirely: a single forward pass per episode, scoring the
model's likelihood over a closed candidate set at the probe position.

## Instrument operationalization (the load-bearing decision, stated up front)

> Render the episode exactly as E1 raw (`" ".join(ctx + probe)`). For the
> correct answer and each competitor, score
> `lp(c) = sum of log-prob of c's continuation tokens given the rendered
> prefix`, computed in ONE teacher-forced forward pass over
> `prefix + c`. Per episode: **forced-choice correct ⟺ lp(correct) strictly
> exceeds every competitor's lp** (ties scored incorrect, counted).
> Secondary: margin = lp(correct) − max competitor lp.

Continuation tokens are obtained by concatenation: `ids(prefix + c)` must
begin with `ids(prefix)`; the continuation is the suffix. If prefix-alignment
fails for a candidate (BPE boundary merge), the episode is a counted
"boundary anomaly" and excluded from the primary metric — the rule applies
identically to correct and competitors, so it cannot bias a family in either
direction. The anomaly count is reported.

No generation. No chat template. `raw` only — E1 established chat is
uniformly 0.000 and breaks the completion structure; re-testing it under a
different instrument adds nothing to the open question.

## Competitor sets (from episode structure, not text mining)

Frozen episode pools are IDENTICAL to E1 (same generators, same seeds,
same n), so E1 and E1b episode i are byte-identical:

- **u**: candidates = every value appearing in the episode's `events`
  (K=2, R=1 → 3 distinct values by construction). Competitors = values minus
  the answer. Chance 1/3. Secondary split by `probe_kind` (latest/retain),
  mirroring the E1 prereg obligation.
- **ff**: candidates = every value ever SET in the episode (`set_pairs`),
  answer = current register state. Competitors = values minus the answer.
  Chance = mean over episodes of 1/(1+k_i). **`<unset>` trials are excluded
  from the primary metric** (no correct answer exists to rank); count
  reported. This continues the E1 audit's conclusion that value trials are
  the honest FF metric.
- **par**: candidates = {"even", "odd"}; competitor = the other. Chance 1/2.
  Secondary split by k ∈ {2,4,8,16}.
- **rec**: candidates = the episode's K=4 `vals`; competitors = vals minus
  the answer. Chance 1/4.

All candidates are episode-internal, so the test is "does the model rank this
episode's correct binding above this episode's other bindings" — no
cross-episode leakage, no 400-way nonce lottery that would inflate accuracy
with irrelevant distractors.

## Conditions

- **Models:** validate the harness on Qwen3-0.6B locally (n=64, under
  `.gpu.lock`); then Qwen3.8-27B on the cloud A100-80GB, n=256 per family
  (same as E1; par = 64 per k). n is a config arg, never post-hoc.
- Eval-only, no training; weights disk-loaded, meta-safe.

## Pre-registered interpretation grid (family-level, joined to E1's numbers)

"Above chance" ⟺ Wilson 95% CI lower bound > family chance. Otherwise
"not demonstrated above chance."

| E1 generation-EM | E1b forced-choice | read |
|---|---|---|
| fail | above chance | **production-limited** — memory present, output path broken |
| fail | not above chance | **memory null** — sharpest possible negative |
| pass/partial | ≈ generation-EM | generation was not the bottleneck; E1 reads as memory directly |
| pass/partial | ≫ generation-EM | production is the dominant bottleneck for that family |

The primary read is **par**: FC at chance confirms the memory null; FC above
chance reinterprets par=0.000 as a production artifact and reopens the family
ordering. u/ff/rec are read through the same grid.

## Instrument checks (prereg obligations, before any family number is read)

1. Candidate round-trip: for every distinct candidate string (nonces +
   "even"/"odd"), `decode(encode(s)) == s`. Failure = instrument defect,
   recorded before results.
2. Boundary-anomaly count per family (episodes excluded by the prefix-
   alignment rule).
3. Competitor-set sizes per family (min/mean/max), confirming the chance
   levels above.

## What this does NOT license

Same as E1: no capability claim beyond the measured families; no
cross-instrument comparison with Track A's byte-gate numbers; no training.
Additionally: forced-choice is a *different* instrument from generation-EM —
the grid compares them by design, but a family's FC accuracy is never
presented as "the" number for that family; both instruments are reported.
FC measures ranking over candidates, which is weaker than calibrated
retrieval; above-chance FC establishes presence of the information, not its
quality or usability.

## Provenance obligations

Record in the run artifact: model id + revision + dtype + device; tokenizer
id; scoring config (continuation method, boundary rule, competitor
definition, per-family chance levels); episode generator versions + seeds +
n (identical to E1); the three instrument checks; per-family FC accuracy +
Wilson CI, mean margin, tie count, anomaly count; FF value/unset counts;
u probe_kind and par k secondary splits.
