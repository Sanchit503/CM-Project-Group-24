#!/usr/bin/env bash
# GPU job L: correct doctor-written sentences as "no error" examples (docs/DECISIONS.md D17), for ONE judge.
# Run one per judge, both at once:
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_L_aci_correct.sh all_sources  > outputs/logs/chain_L_all_sources.out  2>&1 < /dev/null &
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_L_aci_correct.sh human_marked > outputs/logs/chain_L_human_marked.out 2>&1 < /dev/null &
# 1. (all_sources run only) rebuild the labelled data (+ aci_correct) and compare with the laptop build
# 2. retrain this judge with aci_correct   3. variants B / A0 / A1 on DEV   4. rule D17   5. winner once on TEST
set -u
G=$1
cd "$(dirname "$0")/../.."
PY=./.venv/bin/python
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
L=outputs/logs; mkdir -p $L
step() { echo "[$(date +%H:%M:%S)] == $1"; }

if [ "$G" = "all_sources" ]; then
  rm -f $L/L_rebuild.done
  step "rebuild human-labelled examples (+ aci_correct) and compare every file with the laptop build"
  $PY scripts/02b_build_labelled.py > $L/L_02b.log 2>&1
  (cd data/processed/labelled && sha256sum *.jsonl | sort -k2) > $L/L_sha_server.txt
  # compare hash + file name only: Windows sha256sum writes "<hash> *name", Linux "<hash>  name"
  diff -q <(sed "s/ \*/  /" $L/L_sha_laptop.txt) $L/L_sha_server.txt && echo "labelled data: IDENTICAL to laptop build" \
      || echo "labelled data: DIFFERS from laptop build (see L_sha_*.txt)"
  touch $L/L_rebuild.done
  SRC="planted medec primock medval primock_omit aci_correct"
else
  until [ -f $L/L_rebuild.done ]; do sleep 20; done
  SRC="primock medval medec aci_correct"
fi

step "train judge $G + aci_correct (sources: $SRC)"
$PY scripts/03_train_grader.py --sources $SRC --run ${G}_aci --keep-model --single > $L/L_03_${G}_aci.log 2>&1 \
    || echo "FAILED: training ${G}_aci"

$PY scripts/dev_apply_rules.py aci --grader $G --print-variants > $L/L_variants_$G.txt
while read -r v GD ov; do
  step "DEV, judge $G, variant $v ($GD): $ov"
  $PY scripts/04b_judge_vs_clinicians.py --split dev --grader-dir $GD --tag _dev_${G}_D17_$v --set $ov \
      > $L/L_04b_dev_${G}_$v.log 2>&1 < /dev/null || echo "FAILED: 04b dev $G $v"
  $PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/dev.jsonl \
      --grader-dir $GD --tag _dev_${G}_D17_$v --set $ov > $L/L_04_dev_${G}_$v.log 2>&1 < /dev/null \
      || echo "FAILED: 04 dev $G $v"
done < $L/L_variants_$G.txt

$PY scripts/dev_apply_rules.py aci --grader $G > $L/L_rule_$G.log 2>&1
W=$($PY -c "import json; print(json.load(open('outputs/decisions/D17_aci_correct_$G.json'))['winner'])")
WGD=$($PY -c "import json; print(json.load(open('outputs/decisions/D17_aci_correct_$G.json'))['winner_grader_dir'])")
WSET=$($PY -c "import json; print(' '.join(json.load(open('outputs/decisions/D17_aci_correct_$G.json')).get('winner_overrides') or []))")
step "rule D17 for judge $G: winner $W ($WGD; $WSET)"

IDS=$($PY -c "import json; print(' '.join(sorted({json.loads(l)['encounter'] for l in open('data/processed/labelled/primock_test.jsonl')})))")
step "TEST, judge $G with $W: judge vs clinicians, planted errors, dress rehearsal"
$PY scripts/04b_judge_vs_clinicians.py --grader-dir $WGD --tag _test_${G}_D17 --set $WSET > $L/L_04b_test_$G.log 2>&1
$PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/test.jsonl \
    --grader-dir $WGD --tag _test_${G}_D17 --set $WSET > $L/L_04_test_$G.log 2>&1
rm -rf outputs/judge/primock57/A_${G}_D17 outputs/judge/primock57/B_${G}_D17
$PY scripts/07_judge_notes.py --dataset primock57 --scribes A B --ids $IDS --judge-tag _${G}_D17 \
    --set $WSET judge.grader_dir=$WGD > $L/L_07_$G.log 2>&1
$PY scripts/08_score_and_test.py --dataset primock57 --scribes A B --judge-tag _${G}_D17 > $L/L_08_$G.log 2>&1
step "CHAIN L ($G) DONE"
