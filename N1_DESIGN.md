# N1 design — native BDH under the adversarial battery

**Pre-registration. Committed before any N1 result.** Date: 2026-08-14.
Successor experiment to `RESULTS.md` (graft falsified) per
`references/community_bdh_repos.md` §4: test the Dragon Hatchling's
working-memory claim *inside its native architecture*, where the
recurrent Hebbian state is the only long-range information route.

## Question

> **N.** A BDH trained from scratch (sparse positive codes, Q=K linear
> attention, multiplicative gating, shared encoder/decoder) accumulates a
> fixed-size Hebbian state `S = Σ KᵀV` while reading an episode. Does that
> state support content-addressed recall of information that lies beyond
> any local window — including reformulated queries, updates, and load —
> where a window-matched GPT baseline fails?

This is the paper's central claim ("working memory entirely relies on
synaptic plasticity") tested at the only place it can still be tested.
No pretrained BDH weights exist anywhere; we train our own.

## Implementation (vendored, Apache-2.0, attribution kept)

- Model: `n1/modeling_bdh.py`, adapted from `jploski/bdh-transformers`
  (`modeling_bdh.py`, co-copyright Pathway): layer loop identical to
  official `pathwaycom/bdh` (encoder→ReLU codes; attention over codes
  with V=stream; encoder_v→ReLU; `x_sparse*y_sparse`; decoder; residual),
  recurrent state as first-class cache, chunked linear-attention prefill.
- **Stabilization arms** (the divergence both jploski's TODO and bdh-poc
  hit is pre-registered as an arm, not swept silently):
  - `raw` — official unnormalized cumulative sum (control);
  - `denom` — denominator state `z += K`, read `(Q·S)/(Q·z+ε)`
    (Infini-attention normalization);
  - `elu` — ELU+1 feature map replacing the raw codes in the attention
    (BDH-Explainer kernel), denominator included.
  Smoke runs pick the stable arm (no NaN through 2k steps AND best val
  loss); the choice is an implementation detail, logged like an amendment.
- Baseline: `n1/modeling_gpt.py`, nanoGPT-style causal transformer
  (takzen/BDH-research `gpt.py`, MIT), with an optional hard attention
  window W for the floor condition.
- Vocab: byte-level (256), as official BDH. No tokenizer degrees of
  freedom; EM scored on decoded bytes.

## Scale and curriculum (pre-registered)

- **Smoke**: D=128, nh=4, layers=4, mult=32 (~1.6M), 2k steps, 1 seed —
  stability + harness validation only.
- **Main**: D=512, nh=8, layers=6, mult=32 (~27M incl. embeddings),
  AdamW (β .9/.95, wd .1), cosine + warmup, bf16 AMP, grad clip 1.0;
  steps chosen after measuring throughput (cap ≈ 3 GPU-hours/run),
  3 seeds per architecture arm (BDH chosen-norm, GPT).
- **Curriculum** (byte episodes ≤ 1024):
  - *recall episodes* (50%): K fact lines `the word for "<key>" is
    "<value>".` (keys: common nouns; values: nonce byte-strings), filler
    64–512 bytes, then 1–K queries; **query order deranged relative to
    facts in 50% of episodes** (content addressing required, ADVERSARIAL2
    §1.4); query surface forms mixed: same-format completion and
    reformulated question;
  - *LM episodes* (50%): template prose (same lexicon family as
    bdh-attention filler) for byte-level LM competence.
  Training never shows the eval seeds' vocabularies (disjoint pools).

## Eval battery (conditions)

| id | condition |
|---|---|
| `gpt-full` | GPT baseline, full attention over episode — task-solvability upper bound |
| `gpt-win` | GPT with attention window W=128, facts outside — floor |
| `bdh-full` | BDH, state accumulated over facts+filler — the memory claim |
| `bdh-reset` | BDH, state zeroed after the filler (query sees only itself) — no-memory floor |
| `bdh-nofact` | BDH, state from a filler-only episode with the same query — specificity control |
| `dict` | n-gram dictionary over the episode bytes, same-format probes — boring baseline |

Probes: same-format, reformulated, and *reformulated-cap* analogues;
deranged query order; primary metric = first query; EM = exact value
bytes within the answer span (12-byte answer window, mirroring
bdh-attention EM12).

Arms at eval: additive write (trained) on all BDH conditions;
**delta-rule write** (`S += Kᵀ(V − retrieved)`, Infini Linear+Delta) as
an *eval-time* ablation in the update task only (it was not trained;
reported as mechanism diagnostic, not a headline).

## Hypotheses and bars

| | hypothesis | bar |
|---|---|---|
| N-H0 | instrument | `gpt-full` EM ≥ 0.9; `gpt-win` ≤ 0.1; no NaN arm survives smoke; BDH val loss within 0.5 nats of GPT at matched scale (parity, reported) |
| N-H1 | native working memory | `bdh-full` ≥ `bdh-reset` + 0.30 and ≥ 0.50 (same-format) |
| N-H2 | content addressing | `bdh-full` ≥ `bdh-reset` + 0.15 on reformulated probes |
| N-H3 | specificity | `bdh-nofact` ≤ `bdh-reset` + 0.05 |
| N-H4 | updates | additive `bdh-full` P(latest) ≥ 0.5 on revision episodes; delta-rule P(latest) reported vs additive |
| N-H5 | load | EM(K=8) ≥ 0.5 × EM(K=2) for `bdh-full` |

**Stop rules.** N-H0 fail → fix harness, no testing. N-H1 rejected on
main scale (3 seeds) → the native working-memory claim fails under the
adversarial battery; terminal negative for the plasticity program;
write-up documents it. N-H1 accepted → N-H2..H5 characterize *what kind*
of memory it is (surface cache vs content-addressed, exactly the
bdh-poc/bdh-attention question, now on native hardware).

## What would change our picture

- N-H1+N-H2 accepted: first positive in the program; BDH's state is a
  real content-addressed working memory when the architecture is native
  and trained — the graft failures were read-in/manifold failures, and
  "BDH as KV cache" is true only in the native sense (the state *is* the
  cache).
- N-H1 accepted, N-H2 rejected: native memory is a surface/continuation
  cache (the kNN verdict generalizes from graft to native).
- N-H1 rejected: the working-memory claim fails even at home; the
  program's negative results become architecture-wide.
