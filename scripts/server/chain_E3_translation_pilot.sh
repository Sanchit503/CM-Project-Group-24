#!/usr/bin/env bash
# GPU job E3: translation pilot again (earlier runs failed: sentencepiece missing, token path, IndicTrans2 cache bug; all fixed).
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_E3_translation_pilot.sh > outputs/logs/chain_E3.out 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/../.."
PY=./.venv/bin/python
export PYTHONUNBUFFERED=1
L=outputs/logs; mkdir -p $L
step() { echo "[$(date +%H:%M:%S)] == $1"; }
step "translation pilot: IndicTrans2 1B vs LLM (Qwen2.5 7B), 100 Eka Hindi units, scripted checks"
$PY scripts/05_translate.py pilot --source eka_hi --backends indictrans2 llm --n 100 > $L/E3_translate_pilot.log 2>&1
step "CHAIN E3 DONE"
