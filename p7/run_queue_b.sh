#!/bin/bash
# Queue B: bdh128d_s0 (cap 12k) -> bdh32d_s1 (each gated on VRAM)
PY=/data/alchemical-rabbit/bdh-poc/.venv/bin/python
cd /data/alchemical-rabbit/bdh-attention
wait_done() { until grep -q "^done tag=$1" "results/p7/$1.log" 2>/dev/null; do sleep 60; done; }
wait_mem() {
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    [ "$free" -ge "$1" ] && break
    sleep 60
  done
}
wait_done bdh32d_s0
wait_mem 10000
$PY p7/train.py --model bdh --mult 128 --norm denom --batch 8 --accum 2 --grad-ckpt --cap 12000 --tag bdh128d_s0 --seed 0 > results/p7/bdh128d_s0.log 2>&1
wait_mem 12000
$PY p7/train.py --model bdh --mult 32 --norm denom --tag bdh32d_s1 --seed 1 > results/p7/bdh32d_s1.log 2>&1
echo "queue B complete"
