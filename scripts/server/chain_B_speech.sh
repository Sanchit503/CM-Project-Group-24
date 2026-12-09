#!/usr/bin/env bash
# GPU job B: speech side. Run on the GPU server through the broker:
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_B_speech.sh > outputs/logs/chain_B.out 2>&1 &
# Scribes run on the PriMock57 TEST consultations only (grader training used the train ones).
# PriMock57 = acted English consultations: a dress rehearsal of the pipeline, not a project result.
set -u
cd "$(dirname "$0")/../.."
PY=./.venv/bin/python
export PYTHONUNBUFFERED=1
L=outputs/logs; mkdir -p $L
step() { echo "[$(date +%H:%M:%S)] == $1"; }

step "Hindi WER normaliser check (Eka Care Hindi clips, Whisper large-v3)"
$PY scripts/dev_hindi_wer_check.py --max-clips 400 > $L/B_hindi_wer.log 2>&1

IDS=$($PY -c "import json; print(' '.join(sorted({json.loads(l)['encounter'] for l in open('data/processed/labelled/primock_test.jsonl')})))")
step "scribes A (Whisper + Llama 3.1 8B) and B (Whisper + Qwen2.5 7B) on PriMock57 test consultations: $IDS"
$PY scripts/06_run_scribes.py --dataset primock57 --ids $IDS --scribes A B --asr-language en > $L/B_06_scribes.log 2>&1

step "CHAIN B DONE"
