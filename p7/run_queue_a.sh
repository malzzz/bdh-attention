#!/bin/bash
# Queue A: norope_s0 -> ropegpt_s1 -> bdh32r_s1 (each gated on VRAM)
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
wait_done ropegpt_s0; wait_done bdh32r_s0
wait_mem 12000
$PY p7/train.py --model bdh --mult 32 --norm denom --no-rope --tag bdh32dnorope_s0 --seed 0 > results/p7/bdh32dnorope_s0.log 2>&1
wait_mem 5000
$PY p7/train.py --model gptrope --tag ropegpt_s1 --seed 1 > results/p7/ropegpt_s1.log 2>&1
wait_mem 12000
$PY p7/train.py --model bdh --mult 32 --norm raw --tag bdh32r_s1 --seed 1 > results/p7/bdh32r_s1.log 2>&1
echo "queue A complete"
