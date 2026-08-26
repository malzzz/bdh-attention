#!/bin/bash
# Extension watcher (P7_DESIGN 6d): warm-restart bdh32d_f3_s0 if censored with k4>0.3
PY=/data/alchemical-rabbit/bdh-poc/.venv/bin/python
cd /data/alchemical-rabbit/bdh-attention
until grep -q "^done tag=bdh32d_f3_s0" results/p7/bdh32d_f3_s0.log 2>/dev/null; do sleep 60; done
K4=$(python3 -c "
import json
rows=[json.loads(l) for l in open('results/p7/bdh32d_f3_s0.jsonl')]
print(1 if max(r['gate_k4'] for r in rows[-4:]) > 0.3 else 0)")
if [ "$K4" = "1" ]; then
  while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge 7000 ] && break; sleep 60; done
  $PY p7/train.py --model bdh --mult 32 --norm denom --recipe f3 --resume results/p7/ckpt_bdh32d_f3_s0.pt --tag bdh32d_f3_s0x --seed 0 > results/p7/bdh32d_f3_s0x.log 2>&1
  echo "extension complete"
else
  echo "no extension: k4 <= 0.3"
fi
