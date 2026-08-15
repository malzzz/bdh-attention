#!/bin/bash
# Queue C (chain 1): on F2 criterion -> bdh32d_f2_s0 -> norope_f2_s0 -> ropegpt_f2_s1
PY=/data/repos/bdh-poc/.venv/bin/python
cd /data/repos/bdh-attention
until grep -q "criterion met" results/p7/ropegpt_f2_s0.log 2>/dev/null; do
  grep -q "^done" results/p7/ropegpt_f2_s0.log 2>/dev/null && exit 0  # cap-out without criterion: stop, human decides
  sleep 60
done
wait_mem() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$1" ] && break; sleep 60; done; }
wait_mem 12000
$PY p7/train.py --model bdh --mult 32 --norm denom --recipe f2 --tag bdh32d_f2_s0 --seed 0 > results/p7/bdh32d_f2_s0.log 2>&1
wait_mem 12000
$PY p7/train.py --model bdh --mult 32 --norm denom --no-rope --recipe f2 --tag bdh32dnorope_f2_s0 --seed 0 > results/p7/bdh32dnorope_f2_s0.log 2>&1
wait_mem 5000
$PY p7/train.py --model gptrope --recipe f2 --tag ropegpt_f2_s1 --seed 1 > results/p7/ropegpt_f2_s1.log 2>&1
echo "queue C complete"
