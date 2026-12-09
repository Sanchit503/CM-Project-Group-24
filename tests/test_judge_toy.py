"""Toy checks of Extract + Compare (no grader needed). Made-up text, as in the brief's
worked example. Run:  python tests/test_judge_toy.py   (CPU is fine)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401
from medscribe.config import load_config  # noqa: E402
from medscribe.data.schema import Turn  # noqa: E402
from medscribe.judge.compare import Comparer  # noqa: E402
from medscribe.judge.extract import Extractor  # noqa: E402
from medscribe.prep.qa_units import build_qa_units  # noqa: E402

cfg = load_config()
ex = Extractor(cfg["judge"]["ner_model"])
cmp_ = Comparer(cfg)

turns = [Turn("asha", "Do you have fever?", seg_id="0"), Turn("patient", "No.", seg_id="1"),
         Turn("asha", "Any cough?", seg_id="2"), Turn("patient", "Yes, cough for three days.", seg_id="3"),
         Turn("asha", "Are you taking any medicine?", seg_id="4"),
         Turn("patient", "Paracetamol 500 mg twice a day.", seg_id="5")]
units = build_qa_units(turns, asker="asha")
texts = [u.text() for u in units]
ufacts = ex.facts(texts, [u.uid for u in units], qa_turns=[[(t.speaker, t.text) for t in u.turns] for u in units],
                  asker="asha")
print("UNITS:", texts)
for u, fs in zip(units, ufacts):
    print(" ", u.uid, [(f.term, f.etype, "ABSENT" if f.negated else "present", f.value) for f in fs])
assert any(f.term.lower() == "fever" and f.negated for f in ufacts[0]), "fever should be ABSENT (yes/no rule)"

cases = {
    "good": "Complaints: Cough for three days. No fever.\nMedicines: Paracetamol 500 mg twice a day.",
    "bad": "Complaints: Fever present. Cough for three days.\nMedicines: Paracetamol 50 mg twice a day. Amoxicillin 500 mg.",
}
for name, note in cases.items():
    sents = [s for s in note.replace("Complaints:", "").replace("Medicines:", "").split(". ") if s.strip()]
    sents = [s.strip().rstrip(".") + "." for s in sents]
    nf = ex.facts(sents)
    fnd = cmp_.check_note(sents, texts, nf, ufacts, "\n".join(texts))
    print(f"\n[{name}]")
    for f in fnd:
        print(f"  {f.kind:12s} {f.reason:38s} | {f.claim}   (entail {f.nli.get('entail', 0):.2f}, contra {f.nli.get('contra', 0):.2f})")
    if name == "good":
        assert not fnd, "correct note should have no findings"
    else:
        claims = " ".join(f.claim for f in fnd)
        assert "Fever present" in claims and "50 mg" in claims and "Amoxicillin" in claims
om = cmp_.check_omissions(["Cough for three days."], [], texts, ufacts, "Cough for three days.")
print("\nomissions when note only says 'Cough for three days.':", [(f.reason, f.claim) for f in om])
assert any("paracetamol" in f.reason.lower() for f in om)
print("\nALL TOY CHECKS PASSED")
