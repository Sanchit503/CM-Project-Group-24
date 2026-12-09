#!/usr/bin/env bash
# Grader v2 experiment chain (run from the project root in Git Bash).
#   v1 = first training data (2 unchanged examples per note); v2 = 5, drug sentences first.
# Keeps v1 data/model so both can be compared on the SAME v1 test set.
set -u
PY=./.venv/Scripts/python
export PYTHONUNBUFFERED=1
L=outputs/logs
mkdir -p $L
[ -d data/processed/planted_v1 ] || cp -r data/processed/planted data/processed/planted_v1
[ -d models/grader_v1 ] || cp -r models/grader models/grader_v1
[ -d outputs/grader/main_v1 ] || cp -r outputs/grader/main outputs/grader/main_v1
[ -f outputs/grader/summary_v1.md ] || cp outputs/grader/summary.md outputs/grader/summary_v1.md

echo "== rebuild planted v2";      $PY scripts/02_build_planted.py            > $L/v2_02_planted.log 2>&1
echo "== train main v2";           $PY scripts/03_train_grader.py             > $L/v2_03_main.log 2>&1
echo "== v1 vs v2 on v1 test";     { $PY scripts/dev_eval_grader_on.py --grader models/grader_v1 --test data/processed/planted_v1/test.jsonl;
                                     $PY scripts/dev_eval_grader_on.py --grader models/grader    --test data/processed/planted_v1/test.jsonl; } > $L/v2_compare_on_v1_test.log 2>&1
echo "== end-to-end v2";           $PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/test.jsonl --tag _v2 > $L/v2_04_e2e.log 2>&1
echo "== ablation no MEDEC (v2)";  $PY scripts/03_train_grader.py --no-medec  > $L/v2_03_no_medec.log 2>&1
echo "== LOFO (v2, 2 epochs)";     $PY scripts/03_train_grader.py --skip-main --lofo --lofo-epochs 2 > $L/v2_03_lofo.log 2>&1
echo "CHAIN DONE"
