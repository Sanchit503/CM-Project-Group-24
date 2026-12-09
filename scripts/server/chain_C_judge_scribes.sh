#!/usr/bin/env bash
# GPU job C (after A and B): judge the scribe notes with the new grader, then scores + H1/H2 code.
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_C_judge_scribes.sh > outputs/logs/chain_C.out 2>&1 &
# DRESS REHEARSAL on PriMock57 (acted English consultations), not a project result.
set -u
cd "$(dirname "$0")/../.."
PY=./.venv/bin/python
export PYTHONUNBUFFERED=1
L=outputs/logs; mkdir -p $L
step() { echo "[$(date +%H:%M:%S)] == $1"; }
IDS=$($PY -c "import json; print(' '.join(sorted({json.loads(l)['encounter'] for l in open('data/processed/labelled/primock_test.jsonl')})))")

step "judge scribe notes A, B (model grader and rule baseline)"
$PY scripts/07_judge_notes.py --dataset primock57 --scribes A B --ids $IDS > $L/C_07_judge.log 2>&1
$PY scripts/07_judge_notes.py --dataset primock57 --scribes A B --ids $IDS --grader rules > $L/C_07_judge_rules.log 2>&1
step "scores + H1/H2 code"
$PY scripts/08_score_and_test.py --dataset primock57 --scribes A B > $L/C_08_scores.log 2>&1
step "CHAIN C DONE"
