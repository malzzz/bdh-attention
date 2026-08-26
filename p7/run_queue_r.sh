#!/bin/bash
# Queue R: bdh32r_s0 as soon as ~11.5GB VRAM is free
PY=/data/alchemical-rabbit/bdh-poc/.venv/bin/python
cd /data/alchemical-rabbit/bdh-attention
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  [ "$free" -ge 11500 ] && break
  sleep 60
done
$PY p7/train.py --model bdh --mult 32 --norm raw --tag bdh32r_s0 --seed 0 > results/p7/bdh32r_s0.log 2>&1
echo "queue R complete"
