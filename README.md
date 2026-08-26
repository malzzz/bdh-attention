# bdh-attention — BDH plasticity vs the KV cache: full experimental genealogy

> **Amendment (2026-08-16, Phase 7).** A third pass (branch
> `fable-third-pass`, PR #2) ran the experiment this genealogy kept
> circling: content addressing under a shortcut-proof recipe. Headline,
> as restated by its own adversarial review (`P7_RESULTS.md` R6): **the
> Hebbian state is a learnable content-addressable working memory**
> (K=4 EM 0.90–0.97 held-out, query-blindness 0.00, binding carried
> entirely by S and surgically portable as a ~7-write set), and the
> blocker in Phases 1–6 was the **loss landscape, not the
> architecture** — both BDH and a matched transformer sit in a
> query-blind basin under every earlier recipe and both escape under a
> distance curriculum. Acquisition costs BDH ~1.5–4.6× the
> transformer's steps and is seed-lottery-prone; rotation is a strong
> acquisition accelerant; the n≫d store's physics scales as the paper
> predicts while selection acquisition does not automatically follow.
> Full chain: `P7_RESEARCH.md` → `P7_DESIGN.md` → `P7_RESULTS.md`;
> the text below is left as originally written.

> **Amendment (2026-08-15, post-review).** An independent adversarial pass
> re-measured this program from the committed checkpoints and ran the one
> control it never ran. Headline corrections, in full detail in
> [`ADVERSARIAL_REVIEW.md`](ADVERSARIAL_REVIEW.md):
> the D positive **reproduces exactly** but is **not seed-fragile** (both
> seeds reach 1.000 once two harness defects are fixed — `eval_table.py`
> restarts RoPE phases for the carried-state query, and seed 1's checkpoint
> args make it run at twice its trained depth); it is **not an association**
> (wrong-key probes score 1.000) and **not recency** (the fact at the trained
> offset wins regardless of order); and a plain transformer with RoPE instead
> of learned absolute position embeddings reaches **1.000 by step 6000**, and
> the repository's own absolute-position control reaches **1.000 at 36k steps**
> with a broader distance profile than BDH — so D compared a converged BDH
> against an unconverged transformer at a fixed step budget. The text below is
> left as originally written; corrections live in the review.

**Status (2026-08-15): the claim is falsified in every regime we could
calibrate, with one narrow, seed-fragile exception.** A BDH-style
Hebbian memory stores and content-addresses information (median
retrieval rank 1, even from reformulated queries) but is not *consumed*:
not as a frozen graft onto Qwen3-0.6B, not as a co-trained pathway, and
not as native architecture at 10M — except for a seed-fragile
persistent-state *transport* primitive (recency, not association). The
complete chronology of designs, results, and reasoning pivots lives in
[`CHRONOLOGY.md`](CHRONOLOGY.md).

> Can a plastic associative memory in the style of
> [The Dragon Hatchling (BDH)](https://arxiv.org/abs/2509.26507)
> ([code](https://github.com/pathwaycom/bdh)) **replace, compress, or
> augment the long-term KV cache** of a pretrained language model?

## Final capability ladder (10M scale, calibrated recipe)

```
persistent single association (transport)   ~   seed0 .79 / seed1 .04
multiple simultaneous associations          ~   positional .75 (1 seed)
content addressing                          ✗   K=2 content & symbolic
reformulation / updates / composition       ✗   graft regimes
```

Standing statement: *Hebbian plasticity as released stores and retrieves
but is not consumed; consumption requires co-developed computation; and
the missing primitive is query-conditioned selection among simultaneous
bindings — a phase transition at K=2, not a smooth scaling curve.*

## Genealogy in one paragraph

Phase 1 (`/data/alchemical-rabbit/bdh-poc`): graft ladder onto transformers — kNN-cache
verdict, one transient forced-reliance positive, retention failed.
Phase 2 (this repo, `RESULTS.md`): frozen graft on competent Qwen3-0.6B —
rank-1 retrieval, zero consumption, dict beats it → **interface
failure**. Phase 3 (`ADVERSARIAL3.md`): community repos + BDH-CQ
(arXiv:2608.09888) + external commentary reframe the program — no one
grafts onto frozen models; consumption in the only positive public
system (BDH-CQ, 150M) comes from target-is-loss training plus trained
iterative latent reads; N1 reclassified *uncalibrated, not negative*.
Phase 4 (`N1_RESULTS.md`): calibration science — answer-only loss makes
K=1 binding learnable in 3k steps; K=2 cliffs. Phase 5
(`N2_RESULTS.md`): the cliff decomposes into a shortcut phase transition
(K=1 = recency heuristic; K=2 training retreats to unconditional P(y));
positional selection learnable, content addressing not; D shows narrow
persistent-state transport (seed0 0.792 vs reset 0.000) that does not
replicate on seed1.

## What is here

| file | content |
|---|---|
| [`CHRONOLOGY.md`](CHRONOLOGY.md) | full genealogy: designs, results, reasoning pivots |
| [`DESIGN.md`](DESIGN.md) / [`RESULTS.md`](RESULTS.md) | Phase 2 graft: pre-registration (H0–H8, amendments §7b–7e) + verdict |
| [`N1_DESIGN.md`](N1_DESIGN.md) / [`N1_RESULTS.md`](N1_RESULTS.md) | Phase 4 native calibration |
| [`N2_DESIGN.md`](N2_DESIGN.md) / [`N2_RESULTS.md`](N2_RESULTS.md) | Phase 5 cliff decomposition + D |
| [`ADVERSARIAL3.md`](ADVERSARIAL3.md) | BDH-CQ/gpt-5.6 adjudication + self-critique |
| [`ADVERSARIAL_REVIEW.md`](ADVERSARIAL_REVIEW.md) | Phase 6 external pass: re-measurement, instrument defects, the RoPE control |
| `review/` | review scripts + the control trainer (`run_all.sh` reproduces every number) |
| [`references/prior_art_survey.md`](references/prior_art_survey.md) | KV-cache / memory literature (verified) |
| [`references/community_bdh_repos.md`](references/community_bdh_repos.md) | five community BDH repos, code-level |
| `bdh_kv/` | graft implementation (HebbianMemory, NgramDict, MemoryInjector, StreamSession) |
| `n1/`, `n2/` | native trainers, batteries, collapse/localizer analyses |
| `experiments/` | Phase-2 battery (E0–E6) + diagnostics |
| `results/` | JSONL logs, checkpoints, figures; `archive_pre_amendment/` kept for provenance |

## Method

Every phase pre-registered bars before results; positive controls are
gates (a failed control reclassifies the experiment rather than
counting as a negative); a model-free n-gram dict is the standing boring
baseline; deranged query order and held-out vocabularies block
shortcuts; every instrument failure is logged as an amendment.

## Run

```bash
export HF_HOME=/data/hf-cache
PY=/data/alchemical-rabbit/bdh-poc/.venv/bin/python
$PY experiments/probe_plumbing.py      # Phase 2 instrument validation
$PY experiments/run_e1.py              # Phase 2 battery
$PY n2/train.py --model gpt --k 1 --nonce-n 64 ...   # Phase 4/5 ladder
```

RTX 4090, bf16. Phase-2 battery < 1 h at 0.6B; N2 ladder runs 10–25 min
each at 10M.

## Next

1. Calibrate K=2 **content addressing** at 25–50M (wide-vs-deep) — the
   true BDH working-memory claim test.
2. Robust persistence at scale.
3. BDH-CQ latent-iteration axis (fixed S, vary R) after 1.
