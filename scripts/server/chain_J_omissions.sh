#!/usr/bin/env bash
# GPU job J: omissions (docs/DECISIONS.md D15) for ONE judge. Run one per judge, both at once:
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_J_omissions.sh all_sources  > outputs/logs/chain_J_all_sources.out  2>&1 < /dev/null &
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_J_omissions.sh human_marked > outputs/logs/chain_J_human_marked.out 2>&1 < /dev/null &
# 1. (all_sources run only) rebuild the human-labelled data, now with primock_omit examples
# 2. retrain this judge's grader with primock_omit          3. omission variants on DEV
# 4. rule D15 picks the winner (by code)                    5. the winner once on TEST
set -u
G=$1
cd "$(dirname "$0")/../.."
PY=./.venv/bin/python
export PYTHONUNBUFFERED=1
L=outputs/logs; mkdir -p $L
step() { echo "[$(date +%H:%M:%S)] == $1"; }

if [ "$G" = "all_sources" ]; then
  rm -f $L/J_rebuild.done
  step "rebuild human-labelled examples (+ primock_omit); existing files must not change"
  sha256sum data/processed/labelled/primock_*.jsonl data/processed/labelled/medval_*.jsonl | grep -v primock_omit | sort -k2 > $L/J_sha_before.txt
  $PY scripts/02b_build_labelled.py > $L/J_02b.log 2>&1
  sha256sum data/processed/labelled/primock_*.jsonl data/processed/labelled/medval_*.jsonl | grep -v primock_omit | sort -k2 > $L/J_sha_after.txt
  diff -q $L/J_sha_before.txt $L/J_sha_after.txt && echo "existing labelled files: IDENTICAL" || echo "existing labelled files: CHANGED (see J_sha_*.txt)"
  touch $L/J_rebuild.done
  SRC="planted medec primock medval primock_omit"
else
  until [ -f $L/J_rebuild.done ]; do sleep 20; done
  SRC="primock medval medec primock_omit"
fi

step "train judge $G with primock_omit (sources: $SRC)"
$PY scripts/03_train_grader.py --sources $SRC --run ${G}_omit --keep-model --single > $L/J_03_${G}_omit.log 2>&1

D14S=$($PY -c "import json; print(' '.join(json.load(open('outputs/decisions/D14_detection_$G.json')).get('winner_overrides') or []))")
step "judge $G keeps its D14 detection settings: '${D14S:-current settings}'"
$PY scripts/dev_apply_rules.py omit --print-variants > $L/J_variants_$G.txt
while read -r v suffix ov; do
  [ "$suffix" = "-" ] && suffix=""
  GD="models/grader_${G}${suffix}"
  step "DEV, judge $G, variant $v ($GD): ${ov:-no omission change}"
  $PY scripts/04b_judge_vs_clinicians.py --split dev --grader-dir $GD --tag _dev_${G}_D15_$v --set $D14S $ov \
      > $L/J_04b_dev_${G}_$v.log 2>&1 < /dev/null
  $PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/dev.jsonl \
      --grader-dir $GD --tag _dev_${G}_D15_$v --set $D14S $ov > $L/J_04_dev_${G}_$v.log 2>&1 < /dev/null
done < $L/J_variants_$G.txt

$PY scripts/dev_apply_rules.py omit --grader $G > $L/J_rule_$G.log 2>&1
W=$($PY -c "import json; print(json.load(open('outputs/decisions/D15_omissions_$G.json'))['winner'])")
WGD=$($PY -c "import json; print(json.load(open('outputs/decisions/D15_omissions_$G.json'))['winner_grader_dir'])")
WSET=$($PY -c "import json; print(' '.join(json.load(open('outputs/decisions/D15_omissions_$G.json')).get('winner_overrides') or []))")
step "rule D15 for judge $G: winner $W ($WGD; '${WSET:-current settings}')"

IDS=$($PY -c "import json; print(' '.join(sorted({json.loads(l)['encounter'] for l in open('data/processed/labelled/primock_test.jsonl')})))")
step "TEST, judge $G with $W: judge vs clinicians, planted errors, dress rehearsal"
$PY scripts/04b_judge_vs_clinicians.py --grader-dir $WGD --tag _test_${G}_D15 --set $WSET > $L/J_04b_test_$G.log 2>&1
$PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/test.jsonl \
    --grader-dir $WGD --tag _test_${G}_D15 --set $WSET > $L/J_04_test_$G.log 2>&1
$PY scripts/07_judge_notes.py --dataset primock57 --scribes A B --ids $IDS --judge-tag _${G}_D15 \
    --set $WSET judge.grader_dir=$WGD > $L/J_07_$G.log 2>&1
$PY scripts/08_score_and_test.py --dataset primock57 --scribes A B --judge-tag _${G}_D15 > $L/J_08_$G.log 2>&1
step "CHAIN J ($G) DONE"
