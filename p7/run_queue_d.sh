#!/bin/bash
# Queue D (chain 2): on F2 criterion -> bdh32r_f3_s0 -> bdh128d_f3_s0 (12k)
PY=/data/alchemical-rabbit/bdh-poc/.venv/bin/python
cd /data/alchemical-rabbit/bdh-attention
until grep -q "criterion met" results/p7/ropegpt_f3_s0.log 2>/dev/null; do
  grep -q "^done" results/p7/ropegpt_f3_s0.log 2>/dev/null && exit 0
  sleep 60
done
wait_mem() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$1" ] && break; sleep 60; done; }
sleep 300   # let queue C claim its slot first
wait_mem 12000
$PY p7/train.py --model bdh --mult 32 --norm raw --recipe f3 --tag bdh32r_f3_s0 --seed 0 > results/p7/bdh32r_f3_s0.log 2>&1
wait_mem 10000
$PY p7/train.py --model bdh --mult 128 --norm denom --batch 8 --accum 2 --grad-ckpt --cap 12000 --recipe f3 --tag bdh128d_f3_s0 --seed 0 > results/p7/bdh128d_f3_s0.log 2>&1
echo "queue D complete"
