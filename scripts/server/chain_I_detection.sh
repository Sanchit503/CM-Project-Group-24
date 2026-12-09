#!/usr/bin/env bash
# GPU job I: detection modes for ONE judge (grader), docs/DECISIONS.md D14.
#   1. every variant on DEV data   2. rule D14 picks the winner (by code)   3. the winner once on TEST data
# Run one per judge, so both run at the same time:
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_I_detection.sh all_sources  > outputs/logs/chain_I_all_sources.out  2>&1 < /dev/null &
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_I_detection.sh human_marked > outputs/logs/chain_I_human_marked.out 2>&1 < /dev/null &
set -u
G=$1
cd "$(dirname "$0")/../.."
PY=./.venv/bin/python
export PYTHONUNBUFFERED=1
L=outputs/logs; mkdir -p $L
step() { echo "[$(date +%H:%M:%S)] == $1"; }
GD="models/grader_$G"

$PY scripts/dev_apply_rules.py detect --print-variants > $L/I_variants_$G.txt
while read -r v ov; do
  step "DEV, judge $G, variant $v: ${ov:-current settings}"
  $PY scripts/04b_judge_vs_clinicians.py --split dev --grader-dir $GD --tag _dev_${G}_$v --set $ov \
      > $L/I_04b_dev_${G}_$v.log 2>&1 < /dev/null
  $PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/dev.jsonl \
      --grader-dir $GD --tag _dev_${G}_$v --set $ov > $L/I_04_dev_${G}_$v.log 2>&1 < /dev/null
done < $L/I_variants_$G.txt

$PY scripts/dev_apply_rules.py detect --grader $G > $L/I_rule_$G.log 2>&1
W=$($PY -c "import json; d=json.load(open('outputs/decisions/D14_detection_$G.json')); print(d['winner'])")
WSET=$($PY -c "import json; d=json.load(open('outputs/decisions/D14_detection_$G.json')); print(' '.join(d.get('winner_overrides') or []))")
step "rule D14 for judge $G: winner $W ('${WSET:-current settings}')"

IDS=$($PY -c "import json; print(' '.join(sorted({json.loads(l)['encounter'] for l in open('data/processed/labelled/primock_test.jsonl')})))")
step "TEST, judge $G with $W: judge vs clinicians, planted errors, dress rehearsal"
$PY scripts/04b_judge_vs_clinicians.py --grader-dir $GD --tag _test_${G}_D14 --set $WSET > $L/I_04b_test_$G.log 2>&1
$PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/test.jsonl \
    --grader-dir $GD --tag _test_${G}_D14 --set $WSET > $L/I_04_test_$G.log 2>&1
$PY scripts/07_judge_notes.py --dataset primock57 --scribes A B --ids $IDS --judge-tag _${G}_D14 \
    --set $WSET judge.grader_dir=$GD > $L/I_07_$G.log 2>&1
$PY scripts/08_score_and_test.py --dataset primock57 --scribes A B --judge-tag _${G}_D14 > $L/I_08_$G.log 2>&1
step "CHAIN I ($G) DONE"
