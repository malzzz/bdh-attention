#!/bin/bash
# 8E.2 full battery, chunked into short lock-scoped invocations.
# Idempotent: every stage skips when its output file already exists.
# Order is by priority, so a truncated run still leaves the gates and the
# primary claim's evidence on disk.
set -u
cd /data/alchemical-rabbit/bdh-attention
PY=/data/alchemical-rabbit/bdh-poc/.venv/bin/python
LOCK=/data/alchemical-rabbit/bdh-attention/.gpu.lock
O=results/p8/8e2

gpu () {   # gpu <logfile> <args...>
  local lg=$1; shift
  echo "-- $(date -Is) $*"
  flock -w 7200 $LOCK -c "PYTHONPATH=. $PY p8e2/run_8e2.py $*" >> $O/$lg 2>&1
  echo "   rc=$?"
}

bash p8e2/run_o1o2.sh

# O4: level registration (pure post-processing of O2, no GPU, no lock).
# Runs BEFORE any selectivity statistic is computed (prereg §5 O4).
if [ ! -f $O/o4_level.json ]; then
  PYTHONPATH=. $PY p8e2/run_8e2.py o4 | tee $O/o4.log
fi
LSTAR=$(PYTHONPATH=. $PY -c "import json;print(json.load(open('$O/o4_level.json'))['lstar'])")
echo "l* = $LSTAR"

# 1. primary subject
gpu disc_i1.log  disc  --arm i1 --levels 0,1,2 --batch 32
gpu disc_i1.log  disc  --arm i1 --levels 3,4,5 --batch 32
gpu norms_i1.log norms --arm i1 --n 60
for C in 0 4 8 12 16; do
  gpu causal_i1.log causal --arm i1 --c0 $C --c1 $((C+4)) --nep 100
done

# 2. V-1 instrument-validity gate on the query-blind checkpoint.
#    Only l* is needed: V-1 gates on the causal clauses M3 and M7.
gpu disc_s0.log  disc  --arm s0 --levels 0,$LSTAR --batch 32
gpu norms_s0.log norms --arm s0 --n 60
for C in 0 4 8 12 16; do
  gpu causal_s0.log causal --arm s0 --c0 $C --c1 $((C+4)) --nep 100
done

# 3. replication subject (M8)
gpu disc_i2.log  disc  --arm i2 --levels 0,1,2 --batch 32
gpu disc_i2.log  disc  --arm i2 --levels 3,4,5 --batch 32
gpu norms_i2.log norms --arm i2 --n 60
for C in 0 4 8 12 16; do
  gpu causal_i2.log causal --arm i2 --c0 $C --c1 $((C+4)) --nep 100
done

# 4. N5 untrained arm, identical pipeline at the identical budget
gpu disc_untr.log disc --arm untr --levels 0,1,2 --batch 32
gpu disc_untr.log disc --arm untr --levels 3,4,5 --batch 32

# 5. C2 WriteSAE + N6 controls
gpu sae_i1.log   sae --arm i1   --batch 32 --nsae 400 --sae-causal --sae-nep 30
gpu sae_i2.log   sae --arm i2   --batch 32 --nsae 400 --sae-causal --sae-nep 30
gpu sae_untr.log sae --arm untr --batch 32 --nsae 400

PYTHONPATH=. $PY p8e2/analyze.py > $O/analyze.log 2>&1
echo "DONE-8E2 $(date -Is)"

# ---------------------------------------------------------------------
# 6. CORRECTION PASS (2026-08-16, added after adversarial verification).
#    Unregistered lanes: they score no pre-registered clause.  See
#    results/p8/8e2_monosemanticity.md §0 / §6A and the pre-registration's
#    append-only Amendment A1.
#      power   P1 positive control for causal.with_rows('zero')
#              + P2 the oracle reachability curve, to the whole level
#      n3reg   the N3 depth-preserving control AS PRE-REGISTERED
#      randsets  N2 matched-random sets backfilled into the causal JSONs
gpu2 () {   # gpu2 <logfile> <args...>
  local lg=$1; shift
  echo "-- $(date -Is) $*"
  flock -w 7200 $LOCK -c "PYTHONPATH=. $PY p8e2/run_power.py $*" >> $O/$lg 2>&1
  echo "   rc=$?"
}
for A in i1 i2 s0; do
  gpu2 power_$A.log power --arm $A --c0 0  --c1 10 --nep 100
  gpu2 power_$A.log power --arm $A --c0 10 --c1 20 --nep 100
  gpu2 n3reg_$A.log n3reg --arm $A --c0 0  --c1 10 --nep 100
  gpu2 n3reg_$A.log n3reg --arm $A --c0 10 --c1 20 --nep 100
done
PYTHONPATH=. $PY p8e2/run_power.py randsets --arms i1,i2,s0 | tee -a $O/randsets.log
PYTHONPATH=. $PY p8e2/analyze_power.py > $O/analyze_power.log 2>&1
echo "DONE-8E2-CORRECTION $(date -Is)"
