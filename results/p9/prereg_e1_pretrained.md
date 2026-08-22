# E1 preregistration — Track-A instruments pointed at pretrained models

**Status: PRE-REGISTRATION ONLY. Committed alone before any run, per the
Phase-9 convention. Nothing in this document is a result.**

## The experiment (P9_REFRAME §6.1, Tier 1)

Point Track A's task-family gates at pretrained models: run the frozen
U / FF / PAR / REC episodes through a pretrained HF model, eval-only, no
training, and score whether the model passes each family. Three pre-stated
outcomes:

1. pretrained models **ace** the families → the from-scratch 10M controls are
   the anomaly, and PAR's inversion reads differently;
2. they **also fail** → the families are structurally strange (instrument-
   skeptical readings vindicated);
3. they **split by family** → localizes which control failures are scale
   artifacts.

## Instrument operationalization (the load-bearing decision, stated up front)

Track A's gate is byte/nonce-vocab **argmax-at-answer-position EM** over the
V3.1 vocabulary, built for from-scratch byte models. A pretrained Qwen is
**subword-tokenized** and has no V3.1 byte-position readout, so that exact
instrument does not transfer. This experiment therefore operationalizes the
gate as **greedy generation exact-match**:

> Render the episode as text (`" ".join(ctx + probe)`), encode with the
> model's tokenizer, greedily generate `len(answer)+6` tokens, decode, and
> score EM against the answer nonce.

This is a *different instrument* from Track A's byte-position gate and the
relationship must be stated, not elided: generation-EM requires the model to
both retrieve the binding **and** produce the value, so it is a superset
behavior; a model can fail generation-EM for production reasons even if its
internal state "knows" the binding. A generation-EM null therefore does NOT
by itself establish a memory null — see "What a null can and cannot say."

**Feasibility premise (verified, not assumed):** the answer values are
copyable ASCII pseudo-word nonces ('daduba', 'fika', …); keys are common
nouns; filler is natural prose. A pretrained model can tokenize and copy a
novel nonce string from context, so generation-EM is well-defined. If a
pilot shows the tokenizer fragments nonces inconsistently, that is recorded
as an instrument defect before any family number is read.

## Conditions

- **Models:** validate the harness on a small local model first
   (`Qwen3-0.6B`, present in /data/hf-cache); only then Qwen3.5-0.8B and the
   offloaded 27B. The 27B runs GPU-resident (disk-loaded weights, meta-safe —
   never read weights off an offloaded module) on the cloud; the small-model
   validation runs locally under the `.gpu.lock` flock.
- **Prompt format, two conditions, both reported:** `raw` (space-joined
   episode text, greedy completion) and `chat` (model chat template, if the
   model has one). Reporting both avoids an arbitrary format choice; a
   base model with no chat template runs `raw` only. Format is a reported
   condition, never averaged across.
- **Generation:** greedy (`do_sample=False`), `max_new_tokens =
   len(answer)+6`, decode with `skip_special_tokens=True`, strip.

## Episodes and families (frozen pools)

Episodes come from the existing frozen generators (no regeneration):
- **U** (binding/update): `p7.data_tasks.u_eval_episodes`, the R5 primary
   cell K=2, R=1, decor_frac=0.5, seed `777+100+10*2+1 = 898`. Reported split
   by `probe_kind` (latest / retain) as gate_u_latest / gate_u_retain.
- **FF** (flip-flop/erase): `ff_eval_episodes`, R=6, seed `777+200+6 = 983`.
   Answer is a value nonce **or** `<unset>`. Value trials scored as EM;
   `<unset>` trials scored as *abstain-correct* iff the generation does not
   begin with any nonce bound in that episode. Report the value/unset split
   (gate_ff_value / gate_ff_unset) separately; do not collapse them.
- **PAR** (parity counting): `par_eval_episodes`, k ∈ {2,4,8,16},
   seed `777+300+k`. PAR is a counting capability, distinct from binding —
   reported separately, not averaged with U/FF.
- **REC** (C-ii recall proxy): `p7.data.eval_episodes`, seed `777+K`,
   pool="heldout".

Episode count `n`: 64 per family for the local small-model validation; 256
(the gate fast-lane count) for the full pretrained run. n is a config arg,
never a post-hoc choice.

## Scoring

For each family × condition × model: gate EM = fraction of episodes scored
correct. Report per-family EM with a binomial 95% CI (Wilson). No averaging
across families, conditions, or models.

## Interpretation tiers (pre-stated, before results)

Per family: EM ≥ 0.80 → **pass**; 0.30 ≤ EM < 0.80 → **partial**; EM < 0.30 →
**fail**. Overall outcome read from the pattern: all pass → outcome 1; all
fail → outcome 2; mixed → outcome 3 (split). Tiers are a reading aid; the
measured EM + CI is the evidence, and the report states the numbers first.

## What a null can and cannot say (stated up front)

- A generation-EM **fail** does NOT establish a memory null: the model may
  retrieve the binding but fail to produce the nonce (production failure), or
  may not parse the synthetic task format (format failure). A fail is
  therefore "pretrained models do not pass this probe," not "the family is
  structurally strange."
- To separate memory from production/format on a fail, a follow-up (not this
  run) would probe the model's internal state or use a forced-choice readout.
  This run does not claim to make that separation.
- A generation-EM **pass** is stronger evidence of competence (the model must
  retrieve *and* produce), so an "ace" outcome is more diagnostic than a fail.

## What this does NOT license

No capability claim beyond the measured families; no extrapolation to
long-context or other tasks; no comparison to Track A's byte-gate numbers
(different instrument — any cross-instrument comparison is flagged as such,
never presented as like-for-like); no training or weight modification
(eval-only).

## Provenance obligations

Record, in the run artifact: model id + revision + dtype + device; tokenizer
id; prompt-format condition; generation config; episode generator versions
(p7/data_tasks.py, p7/data.py) + seeds + n; the nonce-tokenization check
result; and per-family EM + Wilson CI. Weights are read from disk
(disk-loaded, meta-safe), never off an offloaded module.
