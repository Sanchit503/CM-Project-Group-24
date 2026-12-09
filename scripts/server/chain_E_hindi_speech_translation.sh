#!/usr/bin/env bash
# GPU job E: Hindi speech models and the translation pilot, on Eka Care's real Hindi clips
# (development material, never test data).
#   cd ~/medscribe && nohup gpurun -g 1 bash scripts/server/chain_E_hindi_speech_translation.sh > outputs/logs/chain_E.out 2>&1 < /dev/null &
# Same 320 clips (<= 30 s, seed 0) as the Whisper run, so the numbers compare directly.
set -u
cd "$(dirname "$0")/../.."
PY=./.venv/bin/python
export PYTHONUNBUFFERED=1
L=outputs/logs; mkdir -p $L
step() { echo "[$(date +%H:%M:%S)] == $1"; }

step "Hindi WER: IndicConformer, CTC decoder"
$PY scripts/dev_hindi_wer_check.py --max-clips 400 --asr indicconformer --decoder ctc > $L/E_wer_indicconformer_ctc.log 2>&1
step "Hindi WER: IndicConformer, RNNT decoder"
$PY scripts/dev_hindi_wer_check.py --max-clips 400 --asr indicconformer --decoder rnnt > $L/E_wer_indicconformer_rnnt.log 2>&1
step "Hindi WER: Parrotlet-a 2.5 Pro (scribe E speech model)"
$PY scripts/dev_hindi_wer_check.py --max-clips 400 --asr parrotlet > $L/E_wer_parrotlet.log 2>&1

step "translation pilot: IndicTrans2 1B vs LLM (Qwen2.5 7B), 100 Eka Hindi units, scripted checks"
$PY scripts/05_translate.py pilot --source eka_hi --backends indictrans2 llm --n 100 > $L/E_translate_pilot.log 2>&1

step "CHAIN E DONE"
