#!/usr/bin/env bash
# GPU job A: grader + judge experiments. Run on the GPU server through the broker:
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_A_grader_judge.sh > outputs/logs/chain_A.out 2>&1 &
# The GPU is released when this script ends.
set -u
cd "$(dirname "$0")/../.."
PY=./.venv/bin/python
export PYTHONUNBUFFERED=1
L=outputs/logs; mkdir -p $L
step() { echo "[$(date +%H:%M:%S)] == $1"; }

step "reproducibility: rebuild the human-labelled examples and compare with the laptop build"
sha256sum data/processed/labelled/*.jsonl | sort -k2 > $L/labelled_sha_laptop.txt
$PY scripts/02b_build_labelled.py > $L/A_02b_labelled.log 2>&1
sha256sum data/processed/labelled/*.jsonl | sort -k2 > $L/labelled_sha_server.txt
diff -q $L/labelled_sha_laptop.txt $L/labelled_sha_server.txt && echo "labelled data: IDENTICAL" || echo "labelled data: DIFFERS (see sha files)"

step "planted v2 (v1 kept in data/processed/planted_v1)"
$PY scripts/02_build_planted.py > $L/A_02_planted_v2.log 2>&1

step "main grader, all sources"
$PY scripts/03_train_grader.py > $L/A_03_main.log 2>&1
step "ablation: planted + MEDEC only (the original design)"
$PY scripts/03_train_grader.py --sources planted medec --run planted_medec > $L/A_03_planted_medec.log 2>&1
step "ablation: human-labelled only"
$PY scripts/03_train_grader.py --sources primock medval medec --run real_only > $L/A_03_real_only.log 2>&1
step "ablation: no MEDEC"
$PY scripts/03_train_grader.py --sources planted primock medval --run no_medec > $L/A_03_no_medec.log 2>&1

step "old v1 grader on the new human-labelled test sets"
for t in primock_test medval_test; do
  $PY scripts/dev_eval_grader_on.py --grader models/grader_v1 --test data/processed/labelled/$t.jsonl > $L/A_v1_on_$t.log 2>&1
done

step "leave-one-family-out (planted families)"
$PY scripts/03_train_grader.py --skip-main --lofo --lofo-epochs 2 > $L/A_03_lofo.log 2>&1

step "judge vs clinicians (real errors): new grader, v1 grader, rules"
$PY scripts/04b_judge_vs_clinicians.py --tag _v2 > $L/A_04b_v2.log 2>&1
$PY scripts/04b_judge_vs_clinicians.py --grader-dir models/grader_v1 --tag _v1 > $L/A_04b_v1.log 2>&1
$PY scripts/04b_judge_vs_clinicians.py --grader rules --tag _rules > $L/A_04b_rules.log 2>&1

step "judge end-to-end on planted ACI errors (same v1 test set as before), new grader"
$PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/test.jsonl --tag _v2 > $L/A_04_e2e_v2.log 2>&1

step "CHAIN A DONE"
