#!/bin/bash
cd "$(dirname "$0")/.."
export PYTHONPATH=/data/alchemical-rabbit/bdh-attention HF_HOME=/data/hf-cache
PY=/data/alchemical-rabbit/bdh-poc/.venv/bin/python
$PY -u n2/train.py --model gpt --k 1 --filler-lo 12 --filler-hi 16 --nonce-n 64 \
  --gate-pool train --steps 12000 --gate-every 1000 --seed 0 \
  --outdir results/n2 > results/n2/L1f2_gpt.log 2>&1 &
$PY -u n2/train.py --model bdh --k 1 --filler-lo 12 --filler-hi 16 --nonce-n 64 \
  --gate-pool train --steps 12000 --gate-every 1000 --seed 0 \
  --outdir results/n2 > results/n2/L1f2_bdh.log 2>&1 &
wait
echo L1F2 DONE
