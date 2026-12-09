"""The full judge: Extract -> Compare -> Grade -> danger score, for one note.

Inputs (all English):
  transcript turns (translated human transcript, speaker labels kept)
  clinician summary (optional)
  scribe note
"""
from __future__ import annotations

from collections import Counter

from medscribe.config import load_config, p
from medscribe.data.schema import Turn
from medscribe.judge.compare import Comparer
from medscribe.judge.extract import Extractor
from medscribe.judge.grade import Grader, RuleGrader, danger_score
from medscribe.prep.qa_units import build_qa_units, guess_asker
from medscribe.text import severity_rules, split_note, split_sentences, summary_lines


class Judge:
    def __init__(self, cfg: dict | None = None, grader: str = "model"):
        self.cfg = cfg or load_config()
        j = self.cfg["judge"]
        self.extractor = Extractor(j["ner_model"])
        self.comparer = Comparer(self.cfg)
        self.grader = (Grader(str(p(j["grader_dir"])), j["max_len"], min_error_prob=j.get("min_error_prob"))
                       if grader == "model" else RuleGrader())
        self.weights = severity_rules()["weights"]
        st = j.get("statements") or {}
        self.statements = None
        if st.get("enabled"):
            from medscribe.judge.statements import StatementWriter

            self.statements = StatementWriter(st["model"], p(st.get("cache_dir", "data/processed/statements")))

    def judge(self, turns_en: list[Turn], note: str, summary: str | None = None) -> dict:
        """turns_en: Turn objects whose .text is English (translated)."""
        asker = guess_asker(turns_en)
        units = build_qa_units(turns_en, asker=asker)
        unit_texts = [u.text() for u in units]
        unit_turns = [[(t.speaker, t.text) for t in u.turns] for u in units]
        transcript = "\n".join(unit_texts)
        note_sents = [s.text for s in split_note(note)]
        summary_sents = summary_lines(summary) if summary else []      # see text.summary_lines (D15, D16)

        unit_facts = self.extractor.facts(unit_texts, [u.uid for u in units], qa_turns=unit_turns, asker=asker)
        note_facts = self.extractor.facts(note_sents)

        unit_statements = self.statements(unit_texts, asker) if self.statements else None
        findings = self.comparer.check_note(note_sents, unit_texts, note_facts, unit_facts, transcript,
                                            unit_statements=unit_statements)
        findings += self.comparer.check_omissions(note_sents, summary_sents, unit_texts, unit_facts, note,
                                                  unit_statements=unit_statements)
        findings = self.grader(findings)
        if self.cfg["judge"].get("omission_unit_mode", "terms") == "graded":
            # one omission, counted once: a transcript passage that is already the evidence of a flagged
            # summary omission does not count again as a transcript omission
            summ_ev = {e for f in findings if f.source == "summary" and f.label != "none" for e in f.evidence}
            for f in findings:
                if f.reason == "grade_all_unit" and f.label != "none" and f.evidence and f.evidence[0] in summ_ev:
                    f.label, f.reason = "none", f.reason + ":same_passage_as_summary_omission"
        counts = Counter(f.label for f in findings)
        return {
            "danger_score": danger_score(findings, self.weights),
            "counts": {k: counts.get(k, 0) for k in self.weights},
            "n_note_sentences": len(note_sents),
            "findings": [f.to_dict() for f in findings],
            "asker": asker,
            "n_statements": sum(len(s) for s in unit_statements) if unit_statements else None,
        }
