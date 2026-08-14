# bdh-attention — can a BDH-style Hebbian memory replace the KV cache?

**Answer (2026-08-14, Qwen3-0.6B, frozen): no.** The memory stores the
evicted information and retrieves it at median rank 1 — including from
reformulated queries — but additive logit injection at the unembedding
cannot make a competent model consume it. A model-free n-gram dictionary
beats it on the only probe form where it scores at all. See
[`RESULTS.md`](RESULTS.md) for the full account and
[`DESIGN.md`](DESIGN.md) for the pre-registered design (committed before
any result, with six pre-results instrument amendments).

> Can a plastic associative memory in the style of
> [The Dragon Hatchling (BDH)](https://arxiv.org/abs/2509.26507)
> ([code](https://github.com/pathwaycom/bdh), local clone
> `/data/repos/bdh-reference`) **replace, compress, or augment the
> long-term KV cache** of a pretrained, frozen language model?

## What is here

- [`DESIGN.md`](DESIGN.md) — pre-registration: hypothesis bars H0–H8,
  conditions, stop rules, falsification modes, and amendments §7b–7e
  (instrument findings fixed before TEST scoring: attention-sink
  eviction, template-token artifacts, BPE quote merges, EM window).
- [`RESULTS.md`](RESULTS.md) — verdict, tables, the
  retrieval–consumption gap, storage accounting, and the full instrument
  failure log.
- [`references/prior_art_survey.md`](references/prior_art_survey.md) —
  survey of KV-cache compression, compressive/recurrent memory, and
  memory-augmented LLMs; closest mechanisms (Infini-attention,
  MemoryLLM, FWP/DeltaNet) and why the frozen-graft niche was unclaimed.
- `bdh_kv/` — the implementation: `HebbianMemory` (sparse positive keys,
  Hebbian writes, matrix-cached reads, lazy damping, corruption
  controls), `NgramDict` boring baseline, `MemoryInjector` (lm_head
  hooks, boost gate), `StreamSession` (chunked streaming prefill,
  sink-preserving KV eviction, cache cloning, instrumented greedy
  decode).
- `experiments/` — `probe_plumbing.py` (instrument validation),
  `debug_crop*.py`/`debug_chunk.py` (the attention-sink investigation),
  `run_e0.py` … `run_e6.py` (the battery), `run_e1_dev2.py`
  (retrieval-vs-consumption sweep), `diag_e1.py`.
- `results/` — JSONL for every run (`e1_dev`, `e1_test`, `e1_dev2`,
  `e3`–`e6`, …), plus `archive_pre_amendment/` for runs made before the
  corpus amendments (kept for provenance, never scored).

## Lineage

This repo is the successor question to `/data/repos/bdh-poc`, which
grafted the same mechanism onto a *language-incapable* toy model and,
after adversarial review, concluded the graft reduces to a neural cache
that a plain dict beats. bdh-poc's `POSTMORTEM.md` and `ADVERSARIAL2.md`
supply the methodological constraints this design inherits: mandatory
positive controls, deranged query order, two surface forms, boring
baselines, dev/test split for β, instrument validation before
conclusions. Its honesty-corner prediction — *"on a competent LM the
same module would compete with (rather than supply) in-context recall"*
— is confirmed here, and located: the competition is lost at read-in,
not at storage or addressing.

## Run

```bash
export HF_HOME=/data/hf-cache
/data/repos/bdh-poc/.venv/bin/python experiments/probe_plumbing.py
/data/repos/bdh-poc/.venv/bin/python experiments/run_e1.py
# ... run_e3.py … run_e6.py (see each file's --help)
```

RTX 4090, bf16; the full battery is well under an hour at 0.6B.
