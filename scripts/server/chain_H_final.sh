#!/usr/bin/env bash
# GPU job H: final grader + judge, using the choices the rules in docs/DECISIONS.md made on DEV data
# (outputs/decisions/D1b_primock_mapping.json, D11_judge_variant.json; D10 is applied inside this job).
# Test sets are run once here, after every choice is made.
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_H_final.sh > outputs/logs/chain_H.out 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/../.."
PY=./.venv/bin/python
export PYTHONUNBUFFERED=1
L=outputs/logs; mkdir -p $L
step() { echo "[$(date +%H:%M:%S)] == $1"; }

MAP=$($PY -c "import json; print(json.load(open('outputs/decisions/D1b_primock_mapping.json'))['winner'])")
step "choice from dev rule D1b: PriMock reading = $MAP"

[ -f outputs/grader/summary.md ] && mv outputs/grader/summary.md outputs/grader/summary_before_H.md
step "main grader, all sources, PriMock reading $MAP"
$PY scripts/03_train_grader.py --primock-mapping $MAP > $L/H_03_main.log 2>&1
step "ablations (D10), same reading, models kept for the choice"
$PY scripts/03_train_grader.py --primock-mapping $MAP --sources planted medec --run planted_medec --keep-model > $L/H_03_planted_medec.log 2>&1
$PY scripts/03_train_grader.py --primock-mapping $MAP --sources primock medval medec --run real_only --keep-model > $L/H_03_real_only.log 2>&1
$PY scripts/03_train_grader.py --primock-mapping $MAP --sources planted primock medval --run no_medec --keep-model > $L/H_03_no_medec.log 2>&1
$PY scripts/03_train_grader.py --primock-mapping $MAP --sources primock medval --run no_planted_no_medec --keep-model > $L/H_03_primock_medval.log 2>&1
$PY scripts/dev_apply_rules.py sources > $L/H_rule_sources.log 2>&1
WIN=$($PY -c "import json; print(json.load(open('outputs/decisions/D10_grader_sources.json'))['winner'] or 'main')")
step "D10 winner: $WIN"
if [ "$WIN" != "main" ]; then
  rm -rf models/grader_main_all && cp -r models/grader models/grader_main_all
  rm -rf models/grader && cp -r models/grader_$WIN models/grader
fi

step "keep both graders by name (team's request, 28 Nov): all sources, and human-marked errors only"
ALL=models/grader; [ "$WIN" != "main" ] && ALL=models/grader_main_all
rm -rf models/grader_all_sources models/grader_human_marked
cp -r $ALL models/grader_all_sources
cp -r models/grader_real_only models/grader_human_marked      # PriMock57 + MedVAL + MEDEC, no scripted planting

step "leave-one-family-out (all sources, reading $MAP)"
$PY scripts/03_train_grader.py --primock-mapping $MAP --skip-main --lofo --lofo-epochs 2 > $L/H_03_lofo.log 2>&1

step "wait for job G (judge variants on dev), then apply rule D11"
until grep -q "CHAIN G DONE" $L/chain_G.out 2>/dev/null; do sleep 30; done
$PY scripts/dev_apply_rules.py judge > $L/H_rule_judge.log 2>&1
JSET=$($PY -c "import json; print(' '.join(json.load(open('outputs/decisions/D11_judge_variant.json')).get('winner_overrides') or []))")
step "choice from dev rule D11: judge overrides = '${JSET:-none (V0)}'"

step "TEST: judge vs clinicians (final grader): chosen judge settings, old settings (V0), rule grader"
$PY scripts/04b_judge_vs_clinicians.py --tag _final --set $JSET > $L/H_04b_final.log 2>&1
$PY scripts/04b_judge_vs_clinicians.py --tag _final_V0 > $L/H_04b_final_V0.log 2>&1
$PY scripts/04b_judge_vs_clinicians.py --grader rules --tag _final_rules --set $JSET > $L/H_04b_final_rules.log 2>&1
step "TEST: judge end-to-end on planted ACI errors (v1 test set): chosen settings and V0"
$PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/test.jsonl --tag _final --set $JSET > $L/H_04_final.log 2>&1
$PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/test.jsonl --tag _final_V0 > $L/H_04_final_V0.log 2>&1

IDS=$($PY -c "import json; print(' '.join(sorted({json.loads(l)['encounter'] for l in open('data/processed/labelled/primock_test.jsonl')})))")
step "dress rehearsal: judge scribe notes A, B (final grader + rules), then scores"
rm -rf outputs/judge/primock57/A outputs/judge/primock57/B outputs/judge/primock57/A_rules outputs/judge/primock57/B_rules
$PY scripts/07_judge_notes.py --dataset primock57 --scribes A B --ids $IDS --set $JSET > $L/H_07_judge.log 2>&1
$PY scripts/07_judge_notes.py --dataset primock57 --scribes A B --ids $IDS --grader rules --set $JSET > $L/H_07_judge_rules.log 2>&1
$PY scripts/08_score_and_test.py --dataset primock57 --scribes A B > $L/H_08_scores.log 2>&1

step "TEST, both named graders side by side: judge vs clinicians, end-to-end, dress rehearsal"
for G in all_sources human_marked; do
  $PY scripts/04b_judge_vs_clinicians.py --grader-dir models/grader_$G --tag _final_$G --set $JSET > $L/H_04b_$G.log 2>&1
  $PY scripts/04_eval_judge_end_to_end.py --max-per-note 6 --test-file data/processed/planted_v1/test.jsonl \
      --grader-dir models/grader_$G --tag _final_$G --set $JSET > $L/H_04_$G.log 2>&1
  $PY scripts/07_judge_notes.py --dataset primock57 --scribes A B --ids $IDS --judge-tag _$G \
      --set $JSET judge.grader_dir=models/grader_$G > $L/H_07_$G.log 2>&1
  $PY scripts/08_score_and_test.py --dataset primock57 --scribes A B --judge-tag _$G > $L/H_08_$G.log 2>&1
done

step "CHAIN H DONE"
