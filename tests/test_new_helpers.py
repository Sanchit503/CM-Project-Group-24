"""Fast checks of helpers added on 28 Nov 2026 (no models needed). Run:  python tests/test_new_helpers.py"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import medscribe  # noqa: E402,F401
from medscribe.config import apply_overrides, load_config  # noqa: E402
from medscribe.judge.statements import PROMPT_VERSION, StatementWriter, parse_statements  # noqa: E402
from medscribe.planting.labelled_sources import PRIMOCK_MAPPINGS  # noqa: E402

# statements: list markers removed, NONE and fragments dropped, duplicates removed, full stop added
assert parse_statements("1. The patient has no fever.\n- The patient has had a cough for 3 days\nNONE\n* ok\n"
                        "2) The patient has no fever.") == ["The patient has no fever.",
                                                            "The patient has had a cough for 3 days."]
assert parse_statements("NONE") == []
# cache key depends on prompt version, speaker and text
k1, k2 = StatementWriter.key("a", "doctor"), StatementWriter.key("a", "asha")
assert k1 != k2 and len(k1) == 40 and PROMPT_VERSION

# config overrides: nested keys, YAML values
c = apply_overrides(load_config(), ["judge.statements.enabled=true", "judge.statements.max_premises=6",
                                    "judge.skip_question_premises=yes"])
assert c["judge"]["statements"]["enabled"] is True and c["judge"]["statements"]["max_premises"] == 6
assert c["judge"]["skip_question_premises"] is True

# PriMock readings: the evaluation reading must be what both definitions imply
o = PRIMOCK_MAPPINGS["overlap"]
assert o["critical"] == ["major", "critical"] and o["non-critical"] == ["minor", "major"]
assert set(PRIMOCK_MAPPINGS["binary"]["critical"]) == {"minor", "major", "critical"}
assert not set(PRIMOCK_MAPPINGS["disjoint"]["critical"]) & set(PRIMOCK_MAPPINGS["disjoint"]["non-critical"])

# translation pilot scripted checks
spec = importlib.util.spec_from_file_location("tr", ROOT / "scripts" / "05_translate.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
r = tr.auto_checks("बुखार नहीं है, Augmentin 650 mg दिन में २ बार", "No fever, Augmentin 650 mg twice a day")
assert r["auto_numbers_kept"] and r["auto_latin_words_kept"] and r["auto_negation_kept"], r
r = tr.auto_checks("बुखार नहीं है 5 दिन", "Fever for 3 days")
assert r["auto_numbers_kept"] is False and r["auto_negation_kept"] is False and r["auto_numbers_lost"] == "5", r
r = tr.auto_checks("खांसी है तीन दिन से", "Cough for three days")
assert r["auto_numbers_kept"] is None and r["auto_negation_kept"] is None, r
# H2 verdict (D13): a tie in WER is not an ordering; a flip needs a reliable paired danger difference.
# Made-up numbers, only to check the logic.
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from medscribe.analysis.hypotheses import h2  # noqa: E402

rng = np.random.default_rng(1)
rows = [{"recording": f"r{r}", "scribe": s, "wer": w + rng.normal(0, .01), "rouge_l": 0.2, "n_critical": 0,
         "n_major": int(max(0, dz / 3 + rng.normal(0, 2))), "n_minor": 0, "n_none": 0}
        for r in range(12) for s, (w, dz) in {"A": (0.18, 29), "B": (0.18, 25.5), "C": (0.30, 10)}.items()]
out = h2(pd.DataFrame(rows), {"critical": 10, "major": 3, "minor": 1, "none": 0}, [])
pw = {f["pair"]: f for f in out["pairwise"]}
assert not pw["A vs B"]["reliable_flip_vs_wer"] and pw["A vs C"]["reliable_flip_vs_wer"], pw
assert out["result"] == "supported"
out = h2(pd.DataFrame([r for r in rows if r["scribe"] != "C"]), {"critical": 10, "major": 3, "minor": 1, "none": 0}, [])
assert out["result"].startswith("not supported"), out["result"]
# D15: summaries written as lines are split by line (they used to become one blob)
from medscribe.text import split_note, split_sentences  # noqa: E402

lines = "No fever\nPMH: asthma\nDH: metformin 500mg BD"
assert len(split_sentences(lines)) == 1 and [s.text for s in split_note(lines)] == \
    ["No fever", "PMH: asthma", "DH: metformin 500mg BD"], [s.text for s in split_note(lines)]
# D15 training-label matching: shared words AND meaning, or one very strong signal
from medscribe.planting.labelled_sources import _label_match  # noqa: E402

assert _label_match("Allergic to amoxicillin.", "Allergy to Amoxicillin .", 0.96)
assert not _label_match("No blood in stool.", "no blood in vomit", 0.72)
assert not _label_match("No chest pain.", "No pain in ears.", 0.70)
# D16: bare list numbers are not summary lines; real one-line facts stay
from medscribe.text import summary_lines  # noqa: E402

plan = "Imp: migraine\nPlan:\n1.\tChange COCP to POP\n2.\tKeep headache diary\nNo fever\nDH: nil. NKDA\nEczema\nx2"
assert [s for s in split_note(plan) if s.text.strip() in ("1.", "2.")], "split_note leaves '1.' fragments"
assert summary_lines(plan) == ["Imp: migraine", "Change COCP to POP", "Keep headache diary", "No fever", "DH: nil.",
                               "NKDA", "Eczema"], summary_lines(plan)
# known limitation (not changed): a whole line in capitals ("NKDA") is read as a section heading and skipped
assert "NKDA" not in summary_lines("No fever\nNKDA")

# D16: IndicTrans2 "2. 5 mg" -> "2.5 mg", only for decimals that are in the Hindi source
from medscribe.prep.translate import repair_decimals  # noqa: E402

assert repair_decimals("लेटोवल 2.5 एमजी", "Letoval 2. 5 mg") == "Letoval 2.5 mg"
assert repair_decimals("लेटोवल २.५ एमजी", "Letoval 2. 5 mg") == "Letoval 2.5 mg"          # Devanagari digits
assert repair_decimals("दिन 2 को 5 मरीज़", "On day 2. 5 patients came") == "On day 2. 5 patients came"
assert repair_decimals("12.5 और 2.5", "take 12. 5 mg and 2. 5 mg") == "take 12.5 mg and 2.5 mg"

# D16: translation checks - "kabhi na kabhi" (sometimes) is not a negation; romanised Hindi = not translated
r = tr.auto_checks("बट इन जनरल मुझे ऐसे कभी ना कभी हो जाता है", "But in general, I get it sometimes.")
assert r["auto_negation_kept"] is None and r["auto_translated"], r
r = tr.auto_checks("ये नहीं बोलना है", "Yeh nahi bolna hai, mere ko na stomach mein ache raha hai")
assert r["auto_translated"] is False, r
print("all new-helper checks passed")
