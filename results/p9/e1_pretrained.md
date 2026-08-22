# E1 results — Track-A instruments on the pretrained Qwen3.8-27B

Preregistration: `results/p9/prereg_e1_pretrained.md` (committed alone,
`add2bf7`). Instrument = greedy generation exact-match (NOT Track A's
byte-position argmax gate; the relationship and null-interpretation caveats
are stated in the preregistration). Adapter: `p9/e1_pretrained.py`.

## Setup

- **Model:** Qwen3.8-27B, HF revision `1d4bf0f2…`, loaded as
  `Qwen3_5ForCausalLM`, bfloat16, GPU-resident on a RunPod A100-80GB
  (`8gxma6npm5b3n2`, $1.39/hr). HF safetensors index matched the local
  snapshot exactly (sha `987cab78…`), so this is the same model the campaign
  uses. `nonce_tokenization_roundtrip = True`; `has_chat_template = True`.
- **n = 256** per family per condition; families u / ff / par / rec;
  conditions raw (space-joined episode, greedy completion) and chat (model
  chat template). Greedy generation, `max_new_tokens = len(answer)+6`.
- Families are reported separately, never averaged. raw and chat are separate
  conditions, never averaged.

## Headline results (generation-EM, Wilson 95% CI)

| family | raw EM [CI] | chat EM [CI] |
|---|---|---|
| u (bind/update) | **0.336** [0.281, 0.396] | 0.000 [0.000, 0.015] |
| ff (flip-flop)  | 0.359 [0.303, 0.420] | 0.309 [0.255, 0.368] |
| par (parity)    | 0.000 [0.000, 0.015] | 0.000 [0.000, 0.015] |
| rec (recall)    | **0.641** [0.580, 0.697] | 0.000 [0.000, 0.015] |

## Audit finding: FF's `<unset>` abstain-scoring inflates its EM

The FF family mixes value trials and `<unset>` trials. Scoring `<unset>` as
"correct iff the generation does not begin with a nonce" is too permissive
for chat, whose verbose answers rarely start with a nonce. The value/unset
split shows it:

| family/cond | overall EM | value-trial EM | unset-trial EM (n=79) |
|---|---|---|---|
| ff/raw  | 0.359 | **0.226** [0.171, 0.293] | 0.658 |
| ff/chat | 0.309 | **0.000** [0.000, 0.021] | **1.000** |

So **ff/chat's 0.309 is entirely an abstain artifact** — its value-trial EM
is 0.0; all 79 unset trials scored correct because the chat answer didn't
start with a nonce. ff/raw's honest value-retrieval is **0.226**, not the
headline 0.359. **Use value-trial EM as the honest FF metric.** u and rec
have no `<unset>` trials, so their headline EMs stand as-is.

## Honest per-family table (value-trial EM where applicable)

| family | raw | chat |
|---|---|---|
| u   | 0.336 | 0.000 |
| ff  | **0.226** (value) | 0.000 (value; headline 0.309 is abstain artifact) |
| par | 0.000 | 0.000 |
| rec | 0.641 | 0.000 |

## Three-outcome read (prereg §interpretation)

Outcome is **a split by family** (outcome 3), not "all ace" and not "all
fail":

- **rec (recall) is the strongest** — 0.641. The pretrained model retrieves
  bound facts reasonably well.
- **u (bind/update) partial** — 0.336. Some in-context binding, well below
  ceiling.
- **ff (flip-flop) weaker** — 0.226 value-EM. Tracking SET/RESET state is
  harder than single binding.
- **par (parity) absent** — 0.000. Counting marker parity is not present.

**raw ≫ chat on every family** (chat is 0.0 everywhere). The chat template
breaks these synthetic prose tasks; the raw-completion condition is the
informative one. This was pre-declared as a reported condition, and the data
confirm it decisively.

## Interpretation caveats (per prereg "what a null can and cannot say")

Generation-EM is a *superset* behavior: the model must retrieve the binding
**and** produce the nonce. A fail can be a production/format failure, not a
memory null. So:

- par=0.0 is "the model does not pass the parity probe," not necessarily "no
  parity representation."
- u/ff partial could be production-limited as well as memory-limited.
- A follow-up with a forced-choice or internal-state readout (not this run)
  would be needed to separate memory from production.

What stands: a clear capability ordering — recall > binding > flip-flop >
parity — with the chat template uniformly harmful. The pretrained model has
usable in-context recall but weak binding/counting, on these synthetic tasks.

## Provenance

- Pod: RunPod A100-80GB PCIe `8gxma6npm5b3n2`, CA-MTL-3, $1.39/hr; deleted
  after the run (`runpodctl pod delete`, pod count 0).
- Model: HF `Qwen/Qwen3.8-27B` revision `1d4bf0f2…`, safetensors index sha
  matched local snapshot (`987cab78…`); loaded via AutoModelForCausalLM
  (`accelerate` required for device_map).
- Artifacts: `results/p9/e1_27b.json` (per-family + value/unset splits +
  sample rows), `results/p9/e1_27b.log` (run log).
- Adapter: `p9/e1_pretrained.py` (committed `537c2de`).
- vast note: three vast instances were SSH lemons (destroyed); RunPod's
  `--wait` (block until SSH reachable) avoided that failure mode.
