"""Step 1: run the scribes (speech-to-text + note-writer) on a dataset.

  python scripts/06_run_scribes.py --dataset primock57 --ids day1_consultation01 --scribes S --smoke
  python scripts/06_run_scribes.py --dataset displace-m --scribes A B C D        (16 GB GPU)

Speech-to-text output is cached per speech model (A and B share Whisper), so
each audio file is transcribed once per speech model. Note-writers are loaded
one at a time to fit in GPU memory.

Out: outputs/scribes/<dataset>/asr_<asr>/<rec>.json
     outputs/scribes/<dataset>/<scribe>/<rec>.json   {asr_text, note, ...}
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401
from medscribe.config import load_config, p  # noqa: E402
from medscribe.data import loaders  # noqa: E402
from medscribe.scribe.asr import build_asr, load_audio, mix_channels, transcribe  # noqa: E402


def encounters(name, ids):
    if name == "primock57":
        return loaders.load_primock57(ids)
    if name == "displace-m":
        e = loaders.load_displace_m()
        return [x for x in e if not ids or x.eid in ids]
    raise ValueError(name)


def audio_of(enc):
    chans = enc.meta.get("audio_channels")
    if chans and len(chans) > 1:
        return mix_channels(list(chans.values()))
    return load_audio(enc.audio_path)


def free_gpu():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="primock57")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--scribes", nargs="+", default=["A", "B", "C", "D"])
    ap.add_argument("--smoke", action="store_true", help="define scribe S = whisper + small LLM (laptop test)")
    ap.add_argument("--asr-language", help="override ASR language (e.g. 'en' for PriMock57)")
    args = ap.parse_args()
    cfg = load_config()
    systems = dict(cfg["scribes"]["systems"])
    if args.smoke:
        systems["S"] = ["whisper", "smoke"]
    if args.asr_language:
        for k in cfg["scribes"]["asr"]:
            cfg["scribes"]["asr"][k]["language"] = args.asr_language
    encs = encounters(args.dataset, args.ids)
    out_root = p(f"outputs/scribes/{args.dataset}")
    print(f"{len(encs)} recordings, scribes {args.scribes}")

    # 1) speech-to-text, once per speech model
    for asr_name in sorted({systems[s][0] for s in args.scribes}):
        d = out_root / f"asr_{asr_name}"
        d.mkdir(parents=True, exist_ok=True)
        todo = [e for e in encs if not (d / f"{e.eid}.json").exists()]
        if not todo:
            continue
        asr = build_asr(asr_name, cfg)
        for e in todo:
            t0 = time.time()
            res = transcribe(asr, audio_of(e), cfg["scribes"]["chunk_seconds"], cfg["scribes"]["chunk_search_seconds"])
            res.update({"recording": e.eid, "asr": asr_name, "seconds": round(time.time() - t0, 1)})
            (d / f"{e.eid}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  [{asr_name}] {e.eid}: {len(res['text'].split())} words in {res['seconds']}s")
        del asr
        free_gpu()

    # 2) note-writing, one LLM at a time
    from medscribe.scribe.notewriter import NoteWriter

    by_llm = {}
    for s in args.scribes:
        by_llm.setdefault(systems[s][1], []).append(s)
    for llm_name, scribes in by_llm.items():
        model_id = cfg["scribes"]["notewriter"][llm_name]["model"]
        nw = None
        for s in scribes:
            asr_name = systems[s][0]
            d = out_root / s
            d.mkdir(parents=True, exist_ok=True)
            for e in encs:
                f = d / f"{e.eid}.json"
                if f.exists():
                    continue
                if nw is None:
                    nw = NoteWriter(model_id, cfg["scribes"]["note_max_new_tokens"])
                asr = json.loads((out_root / f"asr_{asr_name}" / f"{e.eid}.json").read_text(encoding="utf-8"))
                t0 = time.time()
                res = nw(asr["text"])
                res.update({"recording": e.eid, "scribe": s, "asr": asr_name, "notewriter": model_id,
                            "asr_text": asr["text"], "seconds": round(time.time() - t0, 1)})
                f.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"  [{s}] {e.eid}: note {len(res['note'].split())} words, {res['input_tokens']} input tokens")
        del nw
        free_gpu()


if __name__ == "__main__":
    main()
