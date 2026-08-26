#!/bin/bash
# N1 main runs. Usage: bash n1/run_main.sh <norm>
# norm chosen by smoke rule (no NaN + best vloss); raw is the official
# control; denom is the pre-declared fallback if raw NaNs at scale.
# Compute amendment (logged in N1 results): main scale set to ~6.5M BDH /
# ~10M GPT at 64M tokens so the 9-run program fits ~3-4 GPU-hours total.
set -e
NORM=${1:-raw}
cd "$(dirname "$0")/.."
export PYTHONPATH=/data/alchemical-rabbit/bdh-attention HF_HOME=/data/hf-cache
PY=/data/alchemical-rabbit/bdh-poc/.venv/bin/python

for SEED in 0 1 2; do
  echo "=== bdh $NORM seed $SEED"
  $PY -u n1/train.py --model bdh --norm $NORM --n-layer 6 --n-embd 256 \
    --n-head 8 --mult 32 --block 1024 --batch 8 --steps 8000 \
    --eval-freq 250 --seed $SEED --outdir results/n1/main
  echo "=== gpt full seed $SEED"
  $PY -u n1/train.py --model gpt --norm none --n-layer 8 --n-embd 256 \
    --n-head 8 --block 1024 --batch 8 --steps 8000 --eval-freq 250 \
    --seed $SEED --outdir results/n1/main
done
echo "=== gpt win seed 0"
$PY -u n1/train.py --model gpt --norm none --n-layer 8 --n-embd 256 \
  --n-head 8 --window 128 --block 1024 --batch 8 --steps 8000 \
  --eval-freq 250 --seed 0 --outdir results/n1/main
echo ALL MAIN RUNS DONE
