#!/bin/bash
# N2 stage-0 ladder. Advance only at gate_em >= 0.9 (last gate line).
cd "$(dirname "$0")/.."
export PYTHONPATH=/data/alchemical-rabbit/bdh-attention HF_HOME=/data/hf-cache
PY=/data/alchemical-rabbit/bdh-poc/.venv/bin/python
R=results/n2

echo "=== L2 k=2 deranged"
$PY -u n2/train.py --model gpt --k 2 --filler-lo 0 --filler-hi 0 --nonce-n 64 \
  --gate-pool train --steps 6000 --gate-every 1000 --seed 0 \
  --resume $R/ckpt_gpt_k1_f0-0_s0.pt --outdir $R > $R/L2.log 2>&1
G=$(grep -o "gate_em.: [0-9.]*" $R/L2.log | tail -1 | grep -o '[0-9.]*$')
echo "L2 gate: $G"; python3 -c "import sys;sys.exit(0 if float('$G')>=0.9 else 1)" || { echo "L2 gate failed; stopping ladder"; exit 0; }

echo "=== L3 k=2 filler 32-128"
$PY -u n2/train.py --model gpt --k 2 --filler-lo 32 --filler-hi 128 --nonce-n 64 \
  --gate-pool train --steps 6000 --gate-every 1000 --seed 0 \
  --resume $R/ckpt_gpt_k2_f0-0_s0.pt --outdir $R > $R/L3.log 2>&1
G=$(grep -o "gate_em.: [0-9.]*" $R/L3.log | tail -1 | grep -o '[0-9.]*$')
echo "L3 gate: $G"; python3 -c "import sys;sys.exit(0 if float('$G')>=0.9 else 1)" || { echo "L3 gate failed; stopping ladder"; exit 0; }

echo "=== L4 k=8 filler 256-512"
$PY -u n2/train.py --model gpt --k 8 --filler-lo 256 --filler-hi 512 --nonce-n 64 \
  --gate-pool train --steps 8000 --gate-every 1000 --seed 0 \
  --resume $R/ckpt_gpt_k2_f32-128_s0.pt --outdir $R > $R/L4.log 2>&1
G=$(grep -o "gate_em.: [0-9.]*" $R/L4.log | tail -1 | grep -o '[0-9.]*$')
echo "L4 gate (train pool): $G"
echo "LADDER DONE"
