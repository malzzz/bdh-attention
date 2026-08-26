#!/bin/bash
# Adversarial review: every measurement in ADVERSARIAL_REVIEW.md, in order.
# Re-measurements load the committed N2 checkpoints; nothing here retrains them.
# The four control runs at the bottom are the new training (~2 GPU-hours).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=/data/alchemical-rabbit/bdh-attention
PY=${PY:-/data/alchemical-rabbit/bdh-poc/.venv/bin/python}
R=results/n2
O=results/review
mkdir -p $O

echo "== A. loss-mask composition (amendment A3-2 as delivered)"
$PY -u review/mask_audit.py > $O/mask_audit.txt 2>&1

echo "== B. four-way table: published protocol, corrected reads, n=200"
$PY -u review/attack_d.py --tag seed0 \
  --bdh-ckpt $R/ckpt_bdh_k1_cont_f12-16_s0.pt      > $O/table_seed0.txt 2>&1
$PY -u review/attack_d.py --tag "seed1-as-published(n_layer=12)" \
  --bdh-ckpt $R/ckpt_bdh_k1_cont_f12-16_s1.pt      > $O/table_seed1_as_published.txt 2>&1
$PY -u review/attack_d.py --tag "seed1-corrected(n_layer=6)" --n-layer 6 \
  --bdh-ckpt $R/ckpt_bdh_k1_cont_f12-16_s1.pt      > $O/table_seed1_corrected.txt 2>&1

echo "== C. mechanism: distance sweep + two-fact competition"
$PY -u review/attack_mech.py --ckpt $R/ckpt_bdh_k1_cont_f12-16_s0.pt \
  --tag BDH-D-seed0 --total-filler 14 --t2-gaps "14,0;0,14;7,7" > $O/mech_seed0.txt 2>&1
$PY -u review/attack_mech.py --ckpt $R/ckpt_bdh_k1_cont_f12-16_s1.pt \
  --tag BDH-D-seed1 --total-filler 14 --t2-gaps "7,7;14,0;0,14"  > $O/mech_seed1.txt 2>&1

echo "== D. is the K=1 algorithm recency? (the L1 checkpoint it was derived from)"
$PY -u review/attack_l1.py > $O/l1_recency.txt 2>&1

echo "== E. counterfactual RoPE-phase sweep, and relative vs absolute"
$PY -u review/attack_phase.py > $O/phase_sweep.txt 2>&1
$PY -u review/attack_rel.py   > $O/relative_address.txt 2>&1

echo "== F. instrument checks: gate leak, denom arm, error mode"
$PY -u review/probe_instruments.py all > $O/instruments.txt 2>&1

echo "== G. clean cross-architecture comparison"
$PY -u review/eval_clean.py --n 200 --ckpts \
  $R/ckpt_gpt_k1_cont_f12-16_s0.pt $R/ckpt_gpt_wide384_f12-16_s0.pt \
  $R/ckpt_bdh_k1_cont_f12-16_s0.pt $R/ckpt_bdh_k1_cont_f12-16_s1.pt \
  ${G3_CKPT:-$O/G3_gptrope_final.pt} > $O/clean_comparison.txt 2>&1

echo "DONE -> $O/"

# --- the control runs (not re-run by default; ~2 GPU-hours) --------------------
# G3  the control the program never ran: same recipe, RoPE instead of learned
#     absolute position embeddings.
# $PY -u review/train2.py --model gptrope --steps 12000 --seed 0 --tag G3_gptrope
# G2  is the absolute-position control merely undertrained? 3x the budget.
# $PY -u review/train2.py --model gpt --steps 36000 --gate-every 2000 --seed 0 --tag G2_gpt_abs36k
# G1  put 100% of the loss on answer tokens instead of the delivered ~1%.
# $PY -u review/train2.py --model gpt --answer-only --steps 12000 --seed 0 --tag G1_gpt_answeronly
