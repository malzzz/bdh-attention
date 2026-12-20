# BDH Attention

Can a plastic associative memory in the style of [The Dragon Hatchling (BDH)](https://arxiv.org/abs/2509.26507) ([code](https://github.com/pathwaycom/bdh)) replace, compress, or augment a language model's long-term KV cache?

This repository investigates that question through preregistered adversarial experiments: frozen-model grafts, native BDH training, matched transformer controls, binding and persistence batteries, capacity measurements, state surgery, and acquisition studies. The central lesson is that **storage, retrieval, selection, and consumption are different capabilities**. A memory can contain retrievable information while the model fails to use it, and a training recipe can determine whether a usable memory emerges at all.

## Current status across branches

The default `master` branch preserves the Phase 2–5 record. Later public branches contain important corrections and positive results, so the original headline in those early documents is not the final repository-wide conclusion.

- The **frozen-graft claim remains negative**: on Qwen3-0.6B, Hebbian retrieval placed targets at median rank 1, including reformulated queries, but additive logit injection produced zero exact-match recall at every active boost tested. This is an interface failure, not evidence that the state contained nothing.
- Early native-training zeros were **uncalibrated**, because the full-attention positive control also failed to learn binding. They are not valid falsifications of native working memory.
- Phase 7 later demonstrated a **learnable, causally isolated content-addressable working memory** under a distance curriculum, with K=4 held-out exact match around 0.90–0.97 in the reported successful arms. Acquisition was slower and less reliable than the matched transformer control. The loss landscape and training recipe were the blocker in the earlier regimes.
- Phase 10 found late, run-dependent acquisition rather than a classical memorize-then-generalize grokking signature. In a separate preregistered optimizer detour, Muon passed 4/4 seeds versus 1/4 for the historical AdamW recipe, with recipe-confound controls separately commissioned.

These results do not establish a drop-in KV-cache replacement for pretrained language models. They show that native plastic memory can be trained to support content addressing, and that architecture, curriculum, optimizer, and evaluation controls cannot be interpreted independently.

## Evidence genealogy

| Phase | Question and outcome | Evidence |
| --- | --- | --- |
| **1 — predecessor graft ladder** | Surface caching and transient forced-reliance learning; retention failed. The separate `bdh-poc` checkout is not included here. | Inherited design lessons in [DESIGN.md](DESIGN.md) |
| **2 — frozen graft on Qwen3-0.6B** | Retrieval without consumption. A model-free dictionary beats generated recall on surface-overlap probes. | [Design](DESIGN.md), [results](RESULTS.md), [raw outputs](results/) |
| **3 — adversarial reframing** | Community code and BDH-CQ distinguish native co-developed memory from frozen additive grafts. BDH-CQ uses target-is-loss training and trained iterative latent reads at 150M. | [Adversarial pass 3](ADVERSARIAL3.md), [community review](references/community_bdh_repos.md), [literature survey](references/prior_art_survey.md) |
| **4 — N1 native calibration** | The full-attention control fails even in-window binding, so the initial native-memory negative is reclassified as uncalibrated. | [N1 design](N1_DESIGN.md), [N1 results](N1_RESULTS.md) |
| **5 — N2 cliff decomposition** | K=1 success is recency; K=2 training retreats toward an unconditional output prior. Positional selection is learnable while content selection fails. The first persistence positive appears but initially looks seed-fragile. | [N2 design](N2_DESIGN.md), [N2 results](N2_RESULTS.md) |
| **6 — independent re-measurement** | Harness fixes make the persistence result reproduce on both seeds, but wrong-key probes show that it is not association. RoPE transformer controls also learn the task, invalidating the earlier cross-architecture contrast. | [`adversarial-review`](https://github.com/malzzz/bdh-attention/tree/adversarial-review) branch |
| **7 — shortcut-proof content addressing** | A distance curriculum enables native Hebbian content addressing, verified by reset, no-fact, query-blindness, wrong-key, and state-surgery controls. Acquisition remains a seed- and recipe-sensitive problem. | [`fable-third-pass`](https://github.com/malzzz/bdh-attention/tree/fable-third-pass), [Phase 7 results](https://github.com/malzzz/bdh-attention/blob/fable-phase10/P7_RESULTS.md) |
| **8 — engineering and acquisition** | The program expands to capacity, natural-text calibration, optimization, and acquisition engineering, with explicit validity gates and adverse reviews. | [Phase 8 design](https://github.com/malzzz/bdh-attention/blob/fable-phase10/P8_DESIGN.md), [Phase 8 evidence](https://github.com/malzzz/bdh-attention/tree/fable-phase10/results/p8) |
| **9 — provenance and retention geometry** | Analysis extends to a Qwen3.8-27B GDN checkpoint. The closing review separates durable results from withdrawn ones; its scope is one checkpoint, one corpus, and one sequence length. | [Phase 9 reframe](https://github.com/malzzz/bdh-attention/blob/fable-phase10/P9_REFRAME.md), [closing state](https://github.com/malzzz/bdh-attention/blob/fable-phase10/results/p9/PHASE9_CLOSE.md) |
| **10 — competence recipe** | Late acquisition is not classical grokking in the measured window. Write-address geometry co-varies with competence, and the optimizer detour identifies Muon as a reliability lever. | [Phase 10 notebook](https://github.com/malzzz/bdh-attention/blob/fable-phase10/P10_NOTEBOOK.md) |

Branch guide: `master` contains Phases 2–5; `adversarial-review` contains Phase 6; `fable-third-pass` contains Phase 7; `fable-phase8`, `fable-phase9`, and `fable-phase10` preserve the subsequent cumulative research states. The `fable-phase10` tip also carries the Phase 7–9 documents and the vendored optimizer provenance used by Phase 10.

## Default-branch contents

| Path | Contents |
| --- | --- |
| [`CHRONOLOGY.md`](CHRONOLOGY.md) | Phase 1–5 designs, results, and reasoning pivots |
| [`DESIGN.md`](DESIGN.md) / [`RESULTS.md`](RESULTS.md) | Frozen-graft preregistration, amendments, and verdict |
| [`N1_DESIGN.md`](N1_DESIGN.md) / [`N1_RESULTS.md`](N1_RESULTS.md) | Initial native experiment and its calibration failure |
| [`N2_DESIGN.md`](N2_DESIGN.md) / [`N2_RESULTS.md`](N2_RESULTS.md) | Shortcut decomposition, localizers, and persistence result |
| [`ADVERSARIAL3.md`](ADVERSARIAL3.md) | BDH-CQ and external-commentary adjudication |
| `bdh_kv/` | Frozen-graft implementation: Hebbian memory, dictionary baseline, injection, and streaming session |
| `experiments/` | Phase 2 E0–E6 battery and diagnostics |
| `n1/`, `n2/` | Native trainers, batteries, collapse and localizer analyses |
| `results/` | JSONL measurements, figures, and pre-amendment provenance |
| `references/` | Verified literature and community-code reviews |

Model checkpoints are excluded by `.gitignore`; the tracked results are measurements and figures rather than weights.

## Experimental method

The shared discipline is more important than any single headline:

- Numeric bars are preregistered before outcomes, with later amendments preserved.
- A failed positive control reclassifies an experiment instead of supplying a negative result.
- Full-history, windowed, reset, no-fact, shuffled, and wrong-key controls separate storage from consumption and association.
- A model-free n-gram dictionary is the standing surface-cache baseline.
- Deranged queries, held-out vocabulary, and reformulated probes block positional and lexical shortcuts.
- Raw outputs and instrument failures are retained, including results that weaken earlier interpretations.

The Phase 2 battery uses frozen Qwen3-0.6B with a 512-token StreamingLLM-style KV budget. Native N1/N2 experiments use smaller token vocabularies, answer-only loss, and staged curricula around 10M parameters. Later phases introduce their own models and scopes; read their reports before comparing numbers across phases.

## Reproduce the default-branch experiments

Install the Python dependencies in an isolated environment. Phase 2 requires the Qwen3-0.6B model and was timed on an RTX 4090 with bf16; native training also expects a compatible GPU. Hugging Face downloads use the standard cache, which can be relocated with `HF_HOME`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export HF_HOME="$PWD/.cache/huggingface"

python experiments/probe_plumbing.py      # Phase 2 instrument validation
python experiments/run_e1.py              # Phase 2 replacement battery
python n1/test_harness.py                 # native forward/recurrent equivalence
python n2/train.py --model gpt --k 1 --nonce-n 64 --help
```

The training scripts expose their full arguments through `--help`; use the preregistration and result documents to select the exact run configuration rather than an abbreviated example. The Phase 2 battery took under one hour at 0.6B on the recorded hardware, and N2 ladder runs took 10–25 minutes each at 10M. Those timings are hardware- and software-specific.

## Further work

The latest branches shift the next questions from whether native content addressing is possible to how reliably and efficiently it can be acquired:

1. Replicate acquisition and retention across more seeds, runtimes, scales, and optimizer controls.
2. Capture dense checkpoints around actual competence transitions to test what reorganizes at the transition.
3. Separate storage capacity, query-conditioned selection, and downstream transformation rather than treating them as one memory score.
4. Test BDH-CQ-style iterative latent reads only after the underlying binding and selection controls pass.
