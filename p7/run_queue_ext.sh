#!/bin/bash
PY=/data/alchemical-rabbit/bdh-poc/.venv/bin/python
cd /data/alchemical-rabbit/bdh-attention
until grep -q "^done tag=bdh32r_f3_s1" results/p7/bdh32r_f3_s1.log 2>/dev/null; do sleep 60; done
while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge 7000 ] && break; sleep 60; done
$PY p7/train.py --model bdh --mult 32 --norm denom --no-rope --recipe f3 --resume results/p7/ckpt_bdh32dnorope_f3_s1.pt --tag bdh32dnorope_f3_s1x --seed 1 > results/p7/bdh32dnorope_f3_s1x.log 2>&1
echo "ext queue complete"
