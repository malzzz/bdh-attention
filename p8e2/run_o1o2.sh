#!/bin/bash
# 8E.2 preconditions O1/O2 (prereg §5) using UNMODIFIED p7 code.
# One flock per command, each well under the 15-minute guidance.
set -u
cd /data/alchemical-rabbit/bdh-attention
PY=/data/alchemical-rabbit/bdh-poc/.venv/bin/python
LOCK=/data/alchemical-rabbit/bdh-attention/.gpu.lock
O=results/p8/8e2

for A in i1 i2; do
  CK=results/p8/fleet/ckpt_m128_$A.pt
  if [ ! -f $O/battery_m128_$A.json ]; then
    echo "== O1 $A"
    flock -w 7200 $LOCK -c "PYTHONPATH=. $PY p7/battery.py --ckpt $CK --n 200 \
      --out $O/battery_m128_$A.json" > $O/o1_$A.log 2>&1
    echo "   rc=$? $(date -Is)"
  fi
done

for A in i1 i2; do
  CK=results/p8/fleet/ckpt_m128_$A.pt
  for K in 2 4; do
    if [ ! -f $O/surgery_m128_${A}_k${K}.json ]; then
      echo "== O2 $A k$K"
      flock -w 7200 $LOCK -c "PYTHONPATH=. $PY p7/surgery.py --ckpt $CK \
        --k $K --n 100 --out $O/surgery_m128_${A}_k${K}.json" \
        > $O/o2_${A}_k${K}.log 2>&1
      echo "   rc=$? $(date -Is)"
    fi
  done
done

for A in i1 i2 s0; do
  if [ ! -f $O/o3_exactness_$A.json ]; then
    echo "== O3 $A"
    flock -w 7200 $LOCK -c "PYTHONPATH=. $PY p8e2/run_8e2.py o3 --arm $A --n 25" \
      > $O/o3_$A.log 2>&1
    echo "   rc=$? $(date -Is)"
  fi
done
echo "DONE-O1O2O3"
