#!/bin/bash
cd "$(dirname "$0")/.."
export PYTHONPATH=/data/alchemical-rabbit/bdh-attention HF_HOME=/data/hf-cache
PY=/data/alchemical-rabbit/bdh-poc/.venv/bin/python
$PY -u n2/train.py --model gpt --k 1 --filler-lo 128 --filler-hi 256 --nonce-n 64 \
  --gate-pool train --steps 6000 --gate-every 1000 --seed 0 \
  --outdir results/n2 > results/n2/L1f_gpt.log 2>&1 &
$PY -u n2/train.py --model bdh --k 1 --filler-lo 128 --filler-hi 256 --nonce-n 64 \
  --gate-pool train --steps 8000 --gate-every 1000 --seed 0 \
  --outdir results/n2 > results/n2/L1f_bdh.log 2>&1 &
$PY -u n2/train.py --model gpt --k 2 --mode positional --filler-lo 0 --filler-hi 0 \
  --nonce-n 64 --gate-pool train --steps 8000 --gate-every 1000 --seed 0 \
  --outdir results/n2 > results/n2/posK2.log 2>&1 &
$PY -u n2/train.py --model gpt --k 2 --mode symbolic --filler-lo 0 --filler-hi 0 \
  --nonce-n 64 --gate-pool train --steps 8000 --gate-every 1000 --seed 0 \
  --outdir results/n2 > results/n2/symK2.log 2>&1 &
wait
echo ALL FOUR DONE
