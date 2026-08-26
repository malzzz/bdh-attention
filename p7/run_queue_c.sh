#!/bin/bash
# Queue C (chain 1): on F2 criterion -> bdh32d_f3_s0 -> norope_f3_s0 -> ropegpt_f3_s1
PY=/data/alchemical-rabbit/bdh-poc/.venv/bin/python
cd /data/alchemical-rabbit/bdh-attention
until grep -q "criterion met" results/p7/ropegpt_f3_s0.log 2>/dev/null; do
  grep -q "^done" results/p7/ropegpt_f3_s0.log 2>/dev/null && exit 0  # cap-out without criterion: stop, human decides
  sleep 60
done
wait_mem() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$1" ] && break; sleep 60; done; }
wait_mem 12000
$PY p7/train.py --model bdh --mult 32 --norm denom --recipe f3 --tag bdh32d_f3_s0 --seed 0 > results/p7/bdh32d_f3_s0.log 2>&1
wait_mem 12000
$PY p7/train.py --model bdh --mult 32 --norm denom --no-rope --recipe f3 --tag bdh32dnorope_f3_s0 --seed 0 > results/p7/bdh32dnorope_f3_s0.log 2>&1
wait_mem 5000
$PY p7/train.py --model gptrope --recipe f3 --tag ropegpt_f3_s1 --seed 1 > results/p7/ropegpt_f3_s1.log 2>&1
echo "queue C complete"
