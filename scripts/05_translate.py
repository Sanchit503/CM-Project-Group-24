"""Step 0: translation (Hindi / code-mixed -> English) for the judge.

Pilot (decide the translator BEFORE the full run):
  python scripts/05_translate.py pilot --source eka_hi --backends indictrans2 llm --n 10
  -> outputs/translation/pilot_sheet.csv : one row per QA unit, one column per translator,
     plus empty columns for the Hindi-speaking checker:
       negation_ok / numbers_ok / medicine_names_ok / speaker_ok (y/n), comment
     Pass bar (from the brief): no reversed negation and no changed number or
     medicine name in the sample.

Full run (DISPLACE-M):
  python scripts/05_translate.py full --backend indictrans2
  -> data/processed/translations/<recording>.json

Spot-check after the full run (20 excerpts x ~20 turns):
  python scripts/05_translate.py spotcheck
  -> outputs/translation/spotcheck_sheet.csv
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401
from medscribe.config import load_config, p  # noqa: E402
from medscribe.data import loaders  # noqa: E402
from medscribe.data.schema import QAUnit, Turn  # noqa: E402
from medscribe.prep.qa_units import build_qa_units, guess_asker  # noqa: E402
from medscribe.prep.translate import build_translator  # noqa: E402

DEVANAGARI = re.compile(r"[ऀ-ॿ]")

# --- scripted pilot checks (a first filter; the Hindi-speaking checker still decides) ---------------
HI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
HI_NEG = re.compile(r"(?<![ऀ-ॿ])(नहीं|नहि|नही|ना|न|मत|बिना)(?![ऀ-ॿ])")
EN_NEG = re.compile(r"\b(no|not|never|none|nothing|without|neither|nor|nil|negative|absent|den(y|ies|ied))\b|n't\b", re.I)
NUM = re.compile(r"\d+(?:[.,]\d+)?")
LATIN_WORD = re.compile(r"\b[A-Za-z][A-Za-z-]{2,}\b")
# Devanagari code points leaking into English as text, e.g. "f093Cheel" or "़" (seen in the first pilot)
ESCAPE_ARTIFACT = re.compile(r"\\u[0-9A-Fa-f]{4}|09[0-7][0-9A-Fa-f]")
EN_NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())} | {"once": 1, "twice": 2, "thrice": 3}
# "कभी ना कभी" / "कभी न कभी" = "sometimes": contains ना / न but is not a negation (D16)
NOT_NEGATION_IDIOMS = re.compile(r"कभी\s*(?:ना|न)\s*कभी")
# Hindi written in English letters instead of translated ("Yeh nahi bolna hai ... mere ko ...", D16)
ROMAN_HINDI = re.compile(r"\b(hai|hain|nahi|nahin|mein|toh|raha|rahi|kya|kar|karte|aap|mujhe|mere|bahut|bohot|tha|thi|kuch)\b",
                         re.I)


def auto_checks(hindi: str, english: str) -> dict:
    """Did the numbers, the English-letter words (medicine names, terms) and the negation survive?
    None = nothing of that kind in the Hindi text."""
    hi = hindi.translate(HI_DIGITS)
    en = english.lower()
    nums = NUM.findall(hi)
    latin = LATIN_WORD.findall(hi)
    en_nums = set(NUM.findall(english.translate(HI_DIGITS)))
    en_nums |= {str(v) for w, v in EN_NUMBER_WORDS.items() if re.search(rf"\b{w}\b", en)}
    return {
        "auto_numbers_kept": all(n in en_nums for n in nums) if nums else None,
        "auto_latin_words_kept": all(w.lower() in en for w in latin) if latin else None,
        "auto_negation_kept": bool(EN_NEG.search(english)) if HI_NEG.search(NOT_NEGATION_IDIOMS.sub(" ", hindi)) else None,
        "auto_no_escape_artifact": not ESCAPE_ARTIFACT.search(english),
        "auto_translated": len(ROMAN_HINDI.findall(english)) < 3,
        "auto_numbers_lost": " ".join(n for n in nums if n not in en_nums),
        "auto_latin_words_lost": " ".join(w for w in latin if w.lower() not in en),
    }


AUTO_KEYS = ("auto_numbers_kept", "auto_latin_words_kept", "auto_negation_kept", "auto_no_escape_artifact",
             "auto_translated")


def _auto_summary(chk: pd.DataFrame) -> dict:
    return {c: {"n_units_with_it": int(chk[c].notna().sum()),
                "share_kept": round(float(chk[c].dropna().astype(bool).mean()), 3) if chk[c].notna().any() else None}
            for c in AUTO_KEYS}


def _same_medicines(a: list[str], b: list[str]) -> bool:
    from rapidfuzz import fuzz

    return all(any(fuzz.ratio(x, y) >= 85 for y in b) for x in a) and all(any(fuzz.ratio(y, x) >= 85 for x in a) for y in b)


def eka_hi_units(n: int, seed: int = 0) -> list[QAUnit]:
    """Pilot material before DISPLACE-M: Eka Care Hindi medical clips (real recordings,
    MIT). Each clip's reference text becomes a one-turn unit; conversation clips first."""
    files = sorted(p("data/raw/eka_asr_eval_hi").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=["text", "recording_context", "file_name"]) for f in files])
    df = df[df["text"].str.len() > 20]
    conv = df[df["recording_context"].str.contains("conversation", case=False, na=False)]
    pool = pd.concat([conv, df[~df.index.isin(conv.index)]]).head(max(n * 5, 50))
    rows = pool.sample(n=min(n, len(pool)), random_state=seed)
    return [QAUnit(uid=f"eka{i}", turns=[Turn(speaker="speaker", text=t, seg_id=fn)])
            for i, (t, fn) in enumerate(zip(rows["text"], rows["file_name"]))]


def displace_units(n: int, seed: int = 0) -> list[QAUnit]:
    encs = loaders.load_displace_m()
    rng = random.Random(seed)
    units = [u for e in encs for u in build_qa_units(e.turns, prefix=f"{e.eid}_")]
    return rng.sample(units, min(n, len(units)))


def pilot(args, cfg):
    units = eka_hi_units(args.n) if args.source == "eka_hi" else displace_units(args.n)
    sheet = pd.DataFrame({"unit": [u.uid for u in units], "hindi": [u.text() for u in units]})
    auto = {}
    for b in args.backends:
        tr = build_translator(cfg, b, small=args.small)
        res = tr.translate_units(units)
        sheet[f"en_{b}"] = ["\n".join(f"{t['speaker']}: {t['en']}" for t in r["turns"]) for r in res]
        sheet[f"en_{b}_unit"] = [r["unit_en"] for r in res]
        # check the spoken text only (u.text() also carries the "speaker:" labels)
        chk = pd.DataFrame([auto_checks(" ".join(t.text for t in u.turns), r["unit_en"]) for u, r in zip(units, res)])
        for c in chk.columns:
            sheet[f"{b}_{c}"] = chk[c]
        auto[b] = {c: {"n_units_with_it": int(chk[c].notna().sum()),
                       "share_kept": round(float(chk[c].dropna().astype(bool).mean()), 3) if chk[c].notna().any() else None}
                   for c in AUTO_KEYS}
        del tr
        import gc

        import torch
        gc.collect()
        torch.cuda.empty_cache()
    if len(args.backends) >= 2:
        # medicine names in Hindi are written in Devanagari, so no letter check sees them. Instead: does each
        # translator's English name the same medicines? (judge's NER model; a disagreement = one of them changed it)
        from medscribe.judge.extract import Extractor

        ex = Extractor(cfg["judge"]["ner_model"])
        meds = {}
        for b in args.backends:
            facts = ex.facts([str(x) for x in sheet[f"en_{b}_unit"]])
            meds[b] = [sorted({f.term.lower() for f in fs if f.etype == "Medication"}) for fs in facts]
            sheet[f"{b}_medicines"] = [", ".join(m) for m in meds[b]]
        b0, b1 = args.backends[:2]
        sheet["auto_translators_disagree_on_medicine"] = [not _same_medicines(x, y) for x, y in zip(meds[b0], meds[b1])]
        auto["units_where_translators_name_different_medicines"] = int(sheet["auto_translators_disagree_on_medicine"].sum())
    for col in ["negation_ok", "numbers_ok", "medicine_names_ok", "speaker_ok", "comment"]:
        sheet[col] = ""
    out = p("outputs/translation")
    out.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out / "pilot_sheet.csv", index=False, encoding="utf-8-sig")
    (out / "pilot_auto_checks.json").write_text(json.dumps(
        {"n_units": len(units), "source": args.source,
         "note": "scripted checks only (digits, English-letter words, presence of a negation word): "
                 "a first filter, not the pass/fail decision, which stays with the Hindi-speaking checker",
         "by_backend": auto}, indent=1), encoding="utf-8")
    print(json.dumps(auto, indent=1))
    print(f"wrote {out / 'pilot_sheet.csv'} ({len(sheet)} units). Give it to the Hindi-speaking checker.")


def full(args, cfg):
    tr = build_translator(cfg, args.backend)
    out = p("data/processed/translations")
    out.mkdir(parents=True, exist_ok=True)
    for e in loaders.load_displace_m():
        f = out / f"{e.eid}.json"
        if f.exists():
            continue
        asker = guess_asker(e.turns)
        units = build_qa_units(e.turns, asker=asker, prefix=f"{e.eid}_")
        res = {"recording": e.eid, "asker_guess": asker, "backend": args.backend, "units": tr.translate_units(units)}
        if e.reference_note and DEVANAGARI.search(e.reference_note):      # Hindi clinician summary -> translate
            sents = [s for s in re.split(r"(?<=[।.!?])\s+", e.reference_note) if s.strip()]
            res["summary_en"] = " ".join(tr.translate_units([QAUnit("s", [Turn("summary", s, seg_id=str(i))])])[0]
                                         ["unit_en"] for i, s in enumerate(sents))
        f.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{e.eid}: {len(units)} units")


def recheck(args, cfg):
    """Re-score a saved pilot sheet with the current checks, after applying the current IndicTrans2
    post-processing (repair_decimals, the same function the translator now runs) to its saved outputs.
    No re-translation, no GPU. The previous sheet and summary are kept with a suffix."""
    from medscribe.prep.translate import repair_decimals

    out = p("outputs/translation")
    sheet = pd.read_csv(out / "pilot_sheet.csv")
    (out / f"pilot_sheet_{args.keep_suffix}.csv").write_bytes((out / "pilot_sheet.csv").read_bytes())
    (out / f"pilot_auto_checks_{args.keep_suffix}.json").write_bytes((out / "pilot_auto_checks.json").read_bytes())
    old = json.loads((out / "pilot_auto_checks.json").read_text(encoding="utf-8"))
    spoken = [" ".join(ln.split(":", 1)[-1].strip() for ln in str(h).splitlines()) for h in sheet["hindi"]]
    backends = [c[3:-5] for c in sheet.columns if c.startswith("en_") and c.endswith("_unit")]
    auto = {}
    for b in backends:
        if b == "indictrans2":
            sheet[f"en_{b}_unit"] = [repair_decimals(h, str(e)) for h, e in zip(spoken, sheet[f"en_{b}_unit"])]
            sheet[f"en_{b}"] = [repair_decimals(h, str(e)) for h, e in zip(spoken, sheet[f"en_{b}"])]
        chk = pd.DataFrame([auto_checks(h, str(e)) for h, e in zip(spoken, sheet[f"en_{b}_unit"])])
        for c in chk.columns:
            sheet[f"{b}_{c}"] = chk[c]
        auto[b] = _auto_summary(chk)
    if "units_where_translators_name_different_medicines" in old.get("by_backend", {}):
        auto["units_where_translators_name_different_medicines"] = old["by_backend"]["units_where_translators_name_different_medicines"]
    sheet.to_csv(out / "pilot_sheet.csv", index=False, encoding="utf-8-sig")
    (out / "pilot_auto_checks.json").write_text(json.dumps(
        {**{k: v for k, v in old.items() if k != "by_backend"}, "by_backend": auto,
         "rechecked": f"saved outputs re-scored with the current checks; IndicTrans2 outputs passed through "
                      f"repair_decimals (docs/DECISIONS.md D16). Before: pilot_auto_checks_{args.keep_suffix}.json"},
        indent=1), encoding="utf-8")
    print(json.dumps(auto, indent=1))


def spotcheck(args, cfg):
    files = sorted(p("data/processed/translations").glob("*.json"))
    rng = random.Random(0)
    rows = []
    for k in range(args.excerpts):
        data = json.loads(rng.choice(files).read_text(encoding="utf-8"))
        turns = [t for u in data["units"] for t in u["turns"]]
        start = rng.randrange(max(1, len(turns) - args.turns))
        ex = turns[start:start + args.turns]
        rows.append({"excerpt": k, "recording": data["recording"], "start_turn": start,
                     "hindi": "\n".join(f"{t['speaker']}: {t['hi']}" for t in ex),
                     "english": "\n".join(f"{t['speaker']}: {t['en']}" for t in ex),
                     "n_medical_mistakes": "", "mistakes_described": ""})
    out = p("outputs/translation")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "spotcheck_sheet.csv", index=False, encoding="utf-8-sig")
    print(f"wrote {out / 'spotcheck_sheet.csv'}; report mistakes per excerpt and per turn checked.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("pilot")
    a.add_argument("--source", default="eka_hi", choices=["eka_hi", "displace"])
    a.add_argument("--backends", nargs="+", default=["indictrans2", "llm"])
    a.add_argument("--n", type=int, default=10)
    a.add_argument("--small", action="store_true", help="use the 200M IndicTrans2 (laptop)")
    b = sub.add_parser("full")
    b.add_argument("--backend", default=None)
    c = sub.add_parser("spotcheck")
    c.add_argument("--excerpts", type=int, default=20)
    c.add_argument("--turns", type=int, default=20)
    r = sub.add_parser("recheck", help="re-score the saved pilot sheet with the current checks (no GPU)")
    r.add_argument("--keep-suffix", default="before_recheck", help="suffix for the kept copy of the old files")
    args = ap.parse_args()
    cfg = load_config()
    {"pilot": pilot, "full": full, "spotcheck": spotcheck, "recheck": recheck}[args.mode](args, cfg)


if __name__ == "__main__":
    main()
