# bdh-attention — can a BDH-style Hebbian memory replace the KV cache?

Can a plastic associative memory in the style of
[The Dragon Hatchling (BDH)](https://arxiv.org/abs/2509.26507)
([code](https://github.com/pathwaycom/bdh), local clone
`/data/repos/bdh-reference`) **replace, compress, or augment the long-term
KV cache** of a pretrained, frozen language model?

This repo is the experiment. The design, hypotheses, bars and stop rules
are pre-registered in [`DESIGN.md`](DESIGN.md) — committed before any
result.

- **Subject**: `Qwen/Qwen3-0.6B`, frozen, bf16, RTX 4090.
- **Mechanism under test**: inference-time Hebbian writes (hidden-state
  keys → next-token bindings) accumulated while the model reads a stream
  under a 512-token KV budget; read out into the logits at generation.
  Ported from `/data/repos/bdh-poc` (see that repo's POSTMORTEM for the
  methodological lessons this design inherits).
- **Controls**: full KV, window-only KV, shuffled/random-key memories,
  a model-free n-gram dictionary, and retrieval-augmented prepending.
- **Battery**: retrieval, interference, updates, forgetting, delayed
  relevance, cross-prompt persistence (E0–E6 in DESIGN.md §4).

Prior art survey: [`references/prior_art_survey.md`](references/prior_art_survey.md).
Results and write-ups land in `results/` and top-level docs as they happen.

Run (uses the bdh-poc venv until this repo grows its own):

```bash
export HF_HOME=/data/hf-cache
/data/repos/bdh-poc/.venv/bin/python experiments/run_e0.py
```
