"""Mine OUR speech models' real confusions on the DISPLACE-M dev pool and turn
them into planting material for the grader (answers "a drug misheard as
another drug" with real Hindi-speech data, not guesses).

Run after scripts/06_run_scribes.py has transcribed the dev-pool recordings
(recordings without a clinician summary; never the test set).

  python scripts/09_mine_own_asr_confusions.py --asr whisper indicconformer

Steps
  1. align human transcript vs our ASR output (same normaliser as WER)
  2. keep substitutions; map to English where possible:
       Hindi number words  -> digits ("दो" -> "2", "दस" -> "10")
       Latin-script words  -> as-is (code-mixed drug names, "fever", "BP", ...)
       Devanagari words    -> kept only if in the medical lexicon after
                              romanisation (seed list; extend by hand)
  3. save data/processed/lexicons/asr_confusions_displace.json in the same
     format as the ACI-Bench table; build_dataset merges every
     asr_confusions_*.json it finds when use_asr_confusions is on.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401
from medscribe import lexicons as L  # noqa: E402
from medscribe.config import p  # noqa: E402
from medscribe.data import loaders  # noqa: E402
from medscribe.planting.asr_confusions import build_table, save_table  # noqa: E402
from medscribe.prep.normalize import HINDI_NUMBERS, Normalizer  # noqa: E402

LATIN = set("abcdefghijklmnopqrstuvwxyz")


def to_english(phrase: str) -> str | None:
    words = []
    for w in phrase.split():
        if w in HINDI_NUMBERS.values() or w.isdigit():
            words.append(w)
        elif set(w) <= LATIN | set("-'"):
            words.append(w)
        else:
            return None          # untranslatable Devanagari word: skip the pair
    return " ".join(words)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", nargs="+", default=["whisper", "indicconformer"])
    args = ap.parse_args()
    import jiwer

    _, dev = loaders.split_displace(loaders.load_displace_m())
    norm = Normalizer("none")          # keep scripts apart here: we want what the model actually wrote
    counts = Counter()
    for asr in args.asr:
        for e in dev:
            f = p(f"outputs/scribes/displace-m/asr_{asr}/{e.eid}.json")
            if not f.exists():
                continue
            hyp = json.loads(f.read_text(encoding="utf-8"))["text"]
            r, h = norm(" ".join(t.text for t in e.turns)).split(), norm(hyp).split()
            for c in jiwer.process_words(" ".join(r), " ".join(h)).alignments[0]:
                if c.type != "substitute" or c.ref_end_idx - c.ref_start_idx > 2 or c.hyp_end_idx - c.hyp_start_idx > 2:
                    continue
                ref = to_english(" ".join(r[c.ref_start_idx:c.ref_end_idx]))
                hy = to_english(" ".join(h[c.hyp_start_idx:c.hyp_end_idx]))
                if ref and hy and ref != hy:
                    counts[(ref, hy)] += 1
    med_vocab = set(L.clinical_words()) | {str(i) for i in range(1, 1001)}
    table = build_table(counts, med_vocab)
    out = save_table(table, "asr_confusions_displace.json")
    print(f"{len(dev)} dev-pool recordings, {sum(counts.values())} usable substitutions, "
          f"{len(table)} reference phrases -> {out}")


if __name__ == "__main__":
    main()
