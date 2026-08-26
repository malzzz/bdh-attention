#!/bin/bash
# P10 grok-hunt: run 3 fresh f3 seeds to 60k with dense ckpts, criterion
# active (stops early on grokking), to find a run that groks to >=0.9 and
# capture its transition. Seeds 20000/20001/20002 (fresh, not used in the
# grok wave which used 10000-10004).
# This launcher owns the repo GPU lock for the complete serial sweep. If it is
# called from a process that already owns the lock, that caller must set
# BDH_GPU_LOCK_HELD=1 to avoid trying to acquire the same lock twice.
set -uo pipefail
ROOT=/data/alchemical-rabbit/bdh-attention
if [[ "${BDH_GPU_LOCK_HELD:-0}" != 1 ]]; then
  exec env BDH_GPU_LOCK_HELD=1 \
    flock -w 7200 "$ROOT/.gpu.lock" bash "$0" "$@"
fi
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/alchemical-rabbit/bdh-attention
PY=/data/alchemical-rabbit/bdh-poc/.venv/bin/python
OUT=results/p10/grok_hunt
mkdir -p "$OUT"
for SEED in 20000 20001 20002; do
  echo "[grokhunt] === seed $SEED start $(date -u +%FT%TZ) ==="
  $PY p7/train.py --model bdh --data episodes --recipe f3 \
     --seed-data "$SEED" --cap 60000 --lr-horizon 100000 --gate-every 500 \
     --dense-ckpt 20000 60000 1000 \
     --tag "grokhunt_$SEED" --outdir "$OUT" \
     > "$OUT/train_$SEED.log" 2>&1
  echo "[grokhunt] seed $SEED done $(date -u +%FT%TZ): $(grep 'done tag=' "$OUT/train_$SEED.log" | tail -1)"
done
echo "[grokhunt] ALL DONE $(date -u +%FT%TZ)"
