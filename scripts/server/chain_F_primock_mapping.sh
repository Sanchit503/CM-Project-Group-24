#!/usr/bin/env bash
# GPU job F: how should PriMock57 clinician marks become training labels? (docs/DECISIONS.md D1)
# Trains the "binary" and "disjoint" readings; "overlap" (grader v3) and "as_given" (grader v2) exist.
# The choice is made on DEV sets only (rule in D1); test sets are reported once, afterwards.
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_F_primock_mapping.sh > outputs/logs/chain_F.out 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/../.."
PY=./.venv/bin/python
export PYTHONUNBUFFERED=1
L=outputs/logs; mkdir -p $L
step() { echo "[$(date +%H:%M:%S)] == $1"; }

step "keep grader v3 (overlap reading)"
[ -d models/grader_v3_overlap ] || cp -r models/grader models/grader_v3_overlap
[ -d outputs/grader/main_v3_overlap ] || cp -r outputs/grader/main outputs/grader/main_v3_overlap

for m in binary disjoint; do
  step "train: PriMock reading '$m', all sources"
  $PY scripts/03_train_grader.py --primock-mapping $m --run map_$m --keep-model > $L/F_03_map_$m.log 2>&1
done

step "dev sets: every reading's grader on the same dev files"
for g in grader_v2 grader_v3_overlap grader_map_binary grader_map_disjoint; do
  for t in data/processed/labelled/primock_dev.jsonl data/processed/labelled/medval_dev.jsonl \
           data/processed/planted/dev.jsonl data/processed/planted/medec_dev.jsonl; do
    echo "## $g on $t" >> $L/F_dev_evals.log
    $PY scripts/dev_eval_grader_on.py --grader models/$g --test $t >> $L/F_dev_evals.log 2>&1
  done
done

step "CHAIN F DONE"
