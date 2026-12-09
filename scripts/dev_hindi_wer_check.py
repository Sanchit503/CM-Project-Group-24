"""DEVELOPMENT CHECK (not a project result): does the Hindi WER normaliser work?

Data: Eka Care medical ASR evaluation set, Hindi part (MIT): real Hindi /
code-mixed medical clips with reference text. Conversation clips write English
words in Latin letters; narration clips write them in Devanagari, so both
script directions occur.

Runs one speech model (default Whisper large-v3, language=hi) on the clips, then reports, per clip type:
  raw WER          - plain jiwer, no normalisation
  normalised WER   - prep/normalize.py, seed word map only
  normalised WER+  - plus a Latin->Devanagari map learned on the OTHER half of the clips
  CER              - on normalised text

  python scripts/dev_hindi_wer_check.py --max-clips 400 --asr whisper
  python scripts/dev_hindi_wer_check.py --max-clips 400 --asr indicconformer --decoder rnnt
  python scripts/dev_hindi_wer_check.py --max-clips 400 --asr parrotlet
The clip sample is fixed (seed 0), so every model sees the same clips.
Out: outputs/dev_checks/hindi_wer_<asr>[_<decoder>].json, hindi_wer_rows_<...>.csv
"""
import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401
from medscribe.config import load_config, p  # noqa: E402
from medscribe.prep.normalize import Normalizer, build_lexicon_from_pairs  # noqa: E402
from medscribe.scribe.asr import SR, build_asr  # noqa: E402


def decode(audio_cell) -> np.ndarray:
    import soundfile as sf

    raw = audio_cell["bytes"] if isinstance(audio_cell, dict) else audio_cell
    wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SR:
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-clips", type=int, default=120)
    ap.add_argument("--asr", default="whisper", choices=["whisper", "indicconformer", "parrotlet"])
    ap.add_argument("--decoder", default=None, choices=[None, "ctc", "rnnt"], help="IndicConformer only")
    args = ap.parse_args()
    import jiwer

    cfg = load_config()
    files = sorted(p("data/raw/eka_asr_eval_hi").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files]).reset_index(drop=True)
    df = df[df["duration"] <= 30].sample(frac=1.0, random_state=0).head(args.max_clips)
    if args.decoder:
        cfg["scribes"]["asr"][args.asr]["decoder"] = args.decoder
    tag = args.asr + (f"_{args.decoder}" if args.decoder else "")
    asr = build_asr(args.asr, cfg)
    hyps = []
    audios = [decode(a) for a in df["audio"]]
    for i in range(0, len(audios), 8):
        part = audios[i:i + 8]
        hyps.extend(asr.batch(part) if hasattr(asr, "batch") else [asr(a) for a in part])
        print(f"{min(i + 8, len(audios))}/{len(df)}", flush=True)
    df["hyp"] = hyps
    half = np.arange(len(df)) % 2
    base = Normalizer("lexicon")
    rows = []
    for h in (0, 1):
        train = df[half != h]
        learned = build_lexicon_from_pairs(list(zip(train["text"], train["hyp"])), min_count=2)
        plus = Normalizer("lexicon", lexicon=learned)
        for r in df[half == h].itertuples():
            ref, hyp = r.text, r.hyp
            rr = " ".join(ref.split())
            rows.append({
                "clip": r.file_name, "context": r.recording_context, "learned_map_size": len(learned),
                "wer_raw": jiwer.wer(rr, " ".join(hyp.split()) or "-"),
                "wer_norm": jiwer.wer(base(ref), base(hyp) or "-"),
                "wer_norm_plus": jiwer.wer(plus(ref), plus(hyp) or "-"),
                "cer_norm": jiwer.cer(base(ref), base(hyp) or "-"),
                "ref": ref, "hyp": hyp})
    out = pd.DataFrame(rows)
    d = p("outputs/dev_checks")
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / f"hindi_wer_rows_{tag}.csv", index=False, encoding="utf-8-sig")
    summ = {"n_clips": len(out), "model": cfg["scribes"]["asr"][args.asr]["model"], "asr": tag,
            "note": "development check on Eka Care clips, not a project result",
            "by_context_mean": out.groupby("context")[["wer_raw", "wer_norm", "wer_norm_plus", "cer_norm"]].mean()
            .round(3).to_dict("index"),
            "overall_mean": out[["wer_raw", "wer_norm", "wer_norm_plus", "cer_norm"]].mean().round(3).to_dict()}
    (d / f"hindi_wer_{tag}.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
