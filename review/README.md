# `review/` — Phase 6 adversarial pass

Scripts behind [`../ADVERSARIAL_REVIEW.md`](../ADVERSARIAL_REVIEW.md).
Outputs land in [`../results/review/`](../results/review/).

Nothing here modifies the repository under test. Every re-measurement loads a
committed `results/n2/*.pt` checkpoint; the only new training is the three
control runs, which use a trainer differing from `n2/train.py` only in the
knobs under test.

```bash
export PYTHONPATH=/data/alchemical-rabbit/bdh-attention
./review/run_all.sh          # every measurement in the review (~25 min, 1x 4090)
```

| file | what it establishes |
|---|---|
| `mask_audit.py` | Per-token provenance over real `Streamer.batch` draws: binding answers are ~1% of loss-carrying tokens at every N2 stage. |
| `attack_d.py` | The four-way table under the committed protocol, under a position-correct read, at n=200, on held-out nonces, and with a wrong-key probe; plus a distance sweep. `--n-layer` overrides the depth `eval_table.py` reads from checkpoint args. |
| `attack_mech.py` | Distance sweep at fixed total length, and two-fact competition — recency vs a fixed learned offset. |
| `attack_l1.py` | The same two tests on `ckpt_gpt_k1_f0-0_s0.pt`, the checkpoint the "K=1 = recency" claim was derived from. Carries the `OldV` vocab shim (that checkpoint predates the 697→705 change). |
| `attack_phase.py` | Reads the query at a **counterfactual** absolute RoPE position with the context held fixed — the test that identifies the address as a phase band. |
| `attack_rel.py` | Slides the whole episode with the fact→query gap held fixed: is the address relative or absolute? |
| `probe_instruments.py` | Three harness checks: whether the gate's answer-in-context leak is exploited (it is not — it suppresses), whether `denom` vs `raw` is a no-op on trained weights (it is not), and what the model emits when the positional read misses. |
| `eval_clean.py` | Clean binding EM across architectures and distances, answer never in context. Loads `gpt`, `gptrope` and `bdh` checkpoints. |
| `gpt_rope.py` | The control the program never ran: the same nanoGPT baseline with RoPE instead of learned absolute position embeddings. |
| `train2.py` | `n2/train.py` plus `--answer-only` (mask the filler LM episodes out of the loss) and a `gptrope` model option. Gate is read at n=32 rather than the upstream n=8. |

## Control runs

Commented out at the bottom of `run_all.sh` (~2 GPU-hours). Logs for the runs
reported in the review are committed under `results/review/`:

| tag | question | result |
|---|---|---|
| `G3_gptrope` | Is the D contrast about plasticity or about positional encoding? | gate 1.0 by step 6000; clean EM 1.000 |
| `G2_gpt_abs36k` | Is the absolute-position control merely undertrained? | 0.00 at 22k steps |
| `G1_gpt_answeronly` | Does putting 100% of the loss on answers rescue it? | 0.031 at 12k — no |

Checkpoints are not committed (`.gitignore` excludes `*.pt`, consistent with
`results/n2/`). `run_all.sh`'s last step needs `G3_CKPT` pointing at a trained
RoPE control, or re-run it.
