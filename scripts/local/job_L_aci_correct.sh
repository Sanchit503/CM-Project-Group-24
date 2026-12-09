#!/usr/bin/env bash
# Job L: correct doctor-written sentences as "no error" examples (docs/DECISIONS.md D17), for BOTH judges.
#   1. retrain both judges with the aci_correct source      2. variants B / A0 / A1 on DEV data, per judge
#   3. rule D17 picks each judge's winner (by code)          4. each winner once on TEST data
# Runs on the laptop (Windows, Git Bash) or the GPU server:
#   bash scripts/local/job_L_aci_correct.sh > outputs/logs/job_L.out 2>&1
set -u
cd "$(dirname "$0")/../.."
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe; else PY=./.venv/bin/python; fi
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
L=outputs/logs; mkdir -p $L
step() { echo "[$(date +%H:%M:%S)] == $1"; }

step "train judge all_sources + aci_correct"
$PY scripts/03_train_grader.py --sources planted medec primock medval primock_omit aci_correct \
    --run all_sources_aci --keep-model --single > $L/L_03_all_sources_aci.log 2>&1 || echo "FAILED: training all_sources_aci"
step "train judge human_marked + aci_correct"
$PY scripts/03_train_grader.py --sources primock medval medec aci_correct \
    --run human_marked_aci --keep-model --single > $L/L_03_human_marked_aci.log 2>&1 || echo "FAILED: training human_marked_aci"

IDS=$($PY -c "import json; print(' '.join(sorted({json.loads(l)['encounter'] for l in open('data/processed/labelled/primock_test.jsonl')})))")
for G in all_sources human_marked; do
  $PY scripts/dev_apply_rules.py aci --grader $G --print-variants > $L/L_variants_$G.txt
  while read -r v GD ov; do
    step "DEV, judge $G, variant $v ($GD): $ov"
    $PY scripts/04b_judge_vs_clinicians.py --split dev --grader-dir $GD --tag _dev_${G}_D17_$v --set $ov \
        > $L/L_04b_dev_${G}_$v.log 2>&1 < /dev/null || echo "FAILED: 04b dev $G $v"
    $PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/dev.jsonl \
        --grader-dir $GD --tag _dev_${G}_D17_$v --set $ov > $L/L_04_dev_${G}_$v.log 2>&1 < /dev/null || echo "FAILED: 04 dev $G $v"
  done < $L/L_variants_$G.txt

  $PY scripts/dev_apply_rules.py aci --grader $G > $L/L_rule_$G.log 2>&1
  W=$($PY -c "import json; print(json.load(open('outputs/decisions/D17_aci_correct_$G.json'))['winner'])")
  WGD=$($PY -c "import json; print(json.load(open('outputs/decisions/D17_aci_correct_$G.json'))['winner_grader_dir'])")
  WSET=$($PY -c "import json; print(' '.join(json.load(open('outputs/decisions/D17_aci_correct_$G.json')).get('winner_overrides') or []))")
  step "rule D17 for judge $G: winner $W ($WGD; $WSET)"

  step "TEST, judge $G with $W: judge vs clinicians, planted errors, dress rehearsal"
  $PY scripts/04b_judge_vs_clinicians.py --grader-dir $WGD --tag _test_${G}_D17 --set $WSET > $L/L_04b_test_$G.log 2>&1
  $PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/test.jsonl \
      --grader-dir $WGD --tag _test_${G}_D17 --set $WSET > $L/L_04_test_$G.log 2>&1
  rm -rf outputs/judge/primock57/A_${G}_D17 outputs/judge/primock57/B_${G}_D17
  $PY scripts/07_judge_notes.py --dataset primock57 --scribes A B --ids $IDS --judge-tag _${G}_D17 \
      --set $WSET judge.grader_dir=$WGD > $L/L_07_$G.log 2>&1
  $PY scripts/08_score_and_test.py --dataset primock57 --scribes A B --judge-tag _${G}_D17 > $L/L_08_$G.log 2>&1
done
step "JOB L DONE"
