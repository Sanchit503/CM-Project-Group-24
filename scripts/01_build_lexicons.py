"""Step: mine word lists and real ASR confusions from ACI-Bench.

Outputs (data/processed/lexicons/):
  mined_drugs.json          drug names the NER finds in ACI-Bench notes
  medical_vocab.json        all medical words found (drugs, diseases, symptoms, tests)
  asr_confusions_aci.json   real ASR confusions: ACI-Bench raw ASR vs corrected transcript

Run:  python scripts/01_build_lexicons.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401  (sets HF_HOME)
from medscribe import lexicons as L  # noqa: E402
from medscribe.config import load_config, p  # noqa: E402
from medscribe.data.loaders import load_aci_asr_pairs, load_aci_bench  # noqa: E402
from medscribe.planting.asr_confusions import build_table, mine_pairs, save_table  # noqa: E402

STOP = {"medication", "medications", "medicine", "medicines", "drug", "drugs", "pill", "pills", "tablet",
        "tablets", "dose", "doses", "prescription", "it", "this", "that", "something", "meds", "med",
        "therapy", "treatment", "shot", "shots", "injection", "injections", "cream", "supplement",
        "supplements", "vitamin", "vitamins", "otc", "over-the-counter", "regimen", "refill", "refills",
        # NER false positives seen in ACI-Bench notes (foods, devices, non-drug words)
        "ace wrap", "anti", "cigarettes", "club soda", "diabetic", "iced", "insect", "juice", "kool", "needles",
        "orange juice", "protein", "salt", "salty", "seltzer", "shrimp", "sodas", "solution", "sweets", "toner",
        "triglycerides", "sunscreen", "inflammatory", "inflammatories", "stents", "sulfate", "immunosuppression",
        "epsiode", "lucenti", "persa", "nebulizer", "insulin pump", "injectable form", "chemotherapy",
        "immunotherapy", "fiber supplement", "potassium supplement", "sulfacetamide wash", "camila"}
MED_TYPES = {"Medication", "Disease_disorder", "Sign_symptom", "Diagnostic_procedure", "Therapeutic_procedure",
             "Biological_structure", "Lab_value"}


def main():
    cfg = load_config()
    from transformers import pipeline
    # "first" aggregation works on whole words, so we do not get sub-word fragments ("adol").
    ner = pipeline("token-classification", model=cfg["judge"]["ner_model"], aggregation_strategy="first",
                   device=0, stride=128)   # long notes read in overlapping windows
    encs = load_aci_bench()
    # common words = frequent in the dialogues; never treat these as drug names / medical terms
    word_freq = Counter(w for e in encs for w in set(re.findall(r"[a-z]+", e.transcript().lower())))
    from spacy.lang.en.stop_words import STOP_WORDS
    common = {w for w, n in word_freq.items() if n >= 0.15 * len(encs)} | set(STOP_WORDS)
    drugs, vocab, diseases = Counter(), Counter(), Counter()
    notes = [e.reference_note for e in encs]
    for note, ents in zip(notes, ner(notes, batch_size=8)):
        low = note.lower()
        for e in ents:
            w = re.sub(r"[^a-z0-9\- ]", "", e["word"].lower()).strip()
            if len(w) < 3 or w in STOP or not re.search(r"[a-z]", w):
                continue
            if not re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", low):
                continue          # not a whole word in the text -> fragment
            if e["entity_group"] == "Medication" and len(w.split()) <= 2 and w.replace(" ", "").isalpha() \
                    and not (set(w.split()) & common):
                drugs[w] += 1
            if e["entity_group"] in MED_TYPES:
                vocab[w] += 1
            if e["entity_group"] == "Disease_disorder" and len(w) >= 4 and not (set(w.split()) <= common):
                diseases[w] += 1
    out_dir = p("data/processed/lexicons")
    out_dir.mkdir(parents=True, exist_ok=True)
    mined = sorted(w for w, n in drugs.items() if len(w) >= 4)
    (out_dir / "mined_drugs.json").write_text(json.dumps(mined, indent=0), encoding="utf-8")
    (out_dir / "mined_diseases.json").write_text(json.dumps(sorted(diseases), indent=0), encoding="utf-8")
    print(f"mined {len(diseases)} disease terms")
    curated = set(L.all_drugs()) | set(L.SYMPTOMS) | set(L.DIAGNOSES) | set(mined) | set(L.BODY_SITES) \
        | {"left", "right", "upper", "lower"}
    med_vocab = curated | {w for phrase in vocab for w in phrase.split() if len(w) >= 5 and w not in common}
    med_vocab = {w for w in med_vocab if w not in STOP_WORDS}
    (out_dir / "medical_vocab.json").write_text(json.dumps(sorted(med_vocab), indent=0), encoding="utf-8")
    print(f"mined {len(mined)} drug names from ACI-Bench notes, medical vocab {len(med_vocab)} words")
    print("  sample drugs:", mined[:25])

    pairs = load_aci_asr_pairs()
    print(f"ASR / corrected transcript pairs: {len(pairs)}")
    counts = mine_pairs([(ref, asr) for _id, asr, ref in pairs])
    table = build_table(counts, med_vocab)
    f = save_table(table)
    med = {k: v for k, v in table.items() if v["medical"]}
    print(f"confusion table: {len(table)} reference phrases ({len(med)} medical) -> {f}")
    top = sorted(((sum(v['hyps'].values()), k, v['hyps']) for k, v in med.items()), reverse=True)[:30]
    for n, k, hyps in top:
        print(f"  {k!r:28} -> {dict(sorted(hyps.items(), key=lambda x: -x[1])[:3])}")


if __name__ == "__main__":
    main()
