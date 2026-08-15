#!/bin/bash
# Local queue: VRAM-gated F3 arms on the 4090
PY=/data/repos/bdh-poc/.venv/bin/python
cd /data/repos/bdh-attention
wait_mem() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$1" ] && break; sleep 60; done; }
wait_mem 7000
$PY p7/train.py --model bdh --mult 32 --norm raw --recipe f3 --tag bdh32r_f3_s0 --seed 0 > results/p7/bdh32r_f3_s0.log 2>&1
wait_mem 18500
$PY p7/train.py --model bdh --mult 128 --norm denom --recipe f3 --tag bdh128d_f3_s0 --seed 0 > results/p7/bdh128d_f3_s0.log 2>&1
$PY p7/train.py --model bdh --mult 32 --norm denom --recipe f3 --tag bdh32d_f3_s1 --seed 1 > results/p7/bdh32d_f3_s1.log 2>&1
echo "local queue complete"
