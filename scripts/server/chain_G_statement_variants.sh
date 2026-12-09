#!/usr/bin/env bash
# GPU job G: does rewriting QA units as plain statements help the Compare step? (docs/DECISIONS.md D11)
# DEV data only (PriMock57 dev consultations; ACI-Bench dev conversations with planted errors), so the
# choice of judge settings never looks at a test set. The chosen setting is then run once on test.
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_G_statement_variants.sh > outputs/logs/chain_G.out 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/../.."
PY=./.venv/bin/python
export PYTHONUNBUFFERED=1
L=outputs/logs; mkdir -p $L
step() { echo "[$(date +%H:%M:%S)] == $1"; }

S="judge.statements.enabled=true"
declare -A V
V[V0]=""
V[V1]="judge.skip_question_premises=true"
V[V2]="judge.skip_question_premises=true $S"
V[V3]="$S judge.statements.replace_splits=true"
V[V4]="$S judge.statements.replace_splits=true judge.statements.for_contradiction=true"

for v in V0 V1 V2 V3 V4; do
  step "variant $v: ${V[$v]:-baseline}"
  $PY scripts/04b_judge_vs_clinicians.py --split dev --tag _dev_$v --set ${V[$v]} > $L/G_04b_dev_$v.log 2>&1
  $PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/dev.jsonl \
      --tag _dev_$v --set ${V[$v]} > $L/G_04_dev_$v.log 2>&1
done

step "CHAIN G DONE"
