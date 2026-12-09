#!/usr/bin/env bash
# GPU job G2: second round of judge variants on DEV data (docs/DECISIONS.md D11, round 2).
# Round 1 showed: statements cut false "unsupported" findings on correct notes, but statement-based
# omissions added many findings. Round 2 keeps the first and limits / drops the second.
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_G2_statement_round2.sh > outputs/logs/chain_G2.out 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/../.."
PY=./.venv/bin/python
export PYTHONUNBUFFERED=1
L=outputs/logs; mkdir -p $L
step() { echo "[$(date +%H:%M:%S)] == $1"; }
S="judge.statements.enabled=true judge.statements.replace_splits=true"
declare -A V
V[V5]="$S judge.statements.for_omissions=false"
V[V6]="$S judge.statements.max_omissions_per_unit=1"
for v in V5 V6; do
  step "variant $v: ${V[$v]}"
  $PY scripts/04b_judge_vs_clinicians.py --split dev --tag _dev_$v --set ${V[$v]} > $L/G2_04b_dev_$v.log 2>&1
  $PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/dev.jsonl \
      --tag _dev_$v --set ${V[$v]} > $L/G2_04_dev_$v.log 2>&1
done
step "CHAIN G2 DONE"
