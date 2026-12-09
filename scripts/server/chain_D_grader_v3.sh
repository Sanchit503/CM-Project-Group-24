#!/usr/bin/env bash
# GPU job D: grader v3 = PriMock57 "!" read as {major, critical} instead of critical (see docs/DECISIONS.md, D1).
# Retrains the grader and re-runs every check that depends on it. v2 results are kept under *_v2.
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_D_grader_v3.sh > outputs/logs/chain_D.out 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/../.."
PY=./.venv/bin/python
export PYTHONUNBUFFERED=1
L=outputs/logs; mkdir -p $L
step() { echo "[$(date +%H:%M:%S)] == $1"; }

step "keep v2 (PriMock '!' -> critical) results"
[ -d models/grader_v2 ] || cp -r models/grader models/grader_v2
[ -d outputs/grader/main_v2 ] || cp -r outputs/grader/main outputs/grader/main_v2
[ -f outputs/grader/summary_v2.md ] || mv outputs/grader/summary.md outputs/grader/summary_v2.md
[ -d outputs/judge/primock57_grader_v2 ] || { [ -d outputs/judge/primock57 ] && mv outputs/judge/primock57 outputs/judge/primock57_grader_v2; }
[ -d outputs/results/primock57_grader_v2 ] || { [ -d outputs/results/primock57 ] && mv outputs/results/primock57 outputs/results/primock57_grader_v2; }
[ -d data/processed/labelled_v2 ] || cp -r data/processed/labelled data/processed/labelled_v2

step "rebuild human-labelled examples with the new PriMock mapping"
$PY scripts/02b_build_labelled.py > $L/D_02b_labelled.log 2>&1

step "main grader v3, all sources"
$PY scripts/03_train_grader.py > $L/D_03_main.log 2>&1
step "ablation: planted + MEDEC only"
$PY scripts/03_train_grader.py --sources planted medec --run planted_medec > $L/D_03_planted_medec.log 2>&1
step "ablation: human-labelled only"
$PY scripts/03_train_grader.py --sources primock medval medec --run real_only > $L/D_03_real_only.log 2>&1
step "ablation: no MEDEC"
$PY scripts/03_train_grader.py --sources planted primock medval --run no_medec > $L/D_03_no_medec.log 2>&1
step "ablation: no scripted planting (only errors made and marked by people/other authors)"
$PY scripts/03_train_grader.py --sources primock medval --run no_planted_no_medec > $L/D_03_primock_medval.log 2>&1

step "v1 and v2 graders on the new test sets (same measures)"
for g in grader_v1 grader_v2; do
  for t in primock_test medval_test; do
    $PY scripts/dev_eval_grader_on.py --grader models/$g --test data/processed/labelled/$t.jsonl > $L/D_${g}_on_$t.log 2>&1
  done
done

step "leave-one-family-out (planted families)"
$PY scripts/03_train_grader.py --skip-main --lofo --lofo-epochs 2 > $L/D_03_lofo.log 2>&1

step "judge vs clinicians: v3, v2, v1, rules"
$PY scripts/04b_judge_vs_clinicians.py --tag _v3 > $L/D_04b_v3.log 2>&1
$PY scripts/04b_judge_vs_clinicians.py --grader-dir models/grader_v2 --tag _v2 > $L/D_04b_v2.log 2>&1
$PY scripts/04b_judge_vs_clinicians.py --grader-dir models/grader_v1 --tag _v1 > $L/D_04b_v1.log 2>&1
$PY scripts/04b_judge_vs_clinicians.py --grader rules --tag _rules > $L/D_04b_rules.log 2>&1

step "judge end-to-end on planted ACI errors (v1 test set), grader v3"
$PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/test.jsonl --tag _v3 > $L/D_04_e2e_v3.log 2>&1

IDS=$($PY -c "import json; print(' '.join(sorted({json.loads(l)['encounter'] for l in open('data/processed/labelled/primock_test.jsonl')})))")
step "dress rehearsal: judge scribe notes A, B with grader v3 and rules, then scores"
$PY scripts/07_judge_notes.py --dataset primock57 --scribes A B --ids $IDS > $L/D_07_judge.log 2>&1
$PY scripts/07_judge_notes.py --dataset primock57 --scribes A B --ids $IDS --grader rules > $L/D_07_judge_rules.log 2>&1
$PY scripts/08_score_and_test.py --dataset primock57 --scribes A B > $L/D_08_scores.log 2>&1

step "CHAIN D DONE"
