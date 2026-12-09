"""Judge step 2: Extract.

Text -> list of facts: (term, type, present/absent, family?, historical?,
hypothetical?, attached dose/frequency/duration, source sentence).

Tools: d4data/biomedical-ner-all (tags terms) + medspaCy ConText (marks each
term negated / historical / family / hypothetical).

Question-answer units need one extra rule. In "Do you have fever? | No."
ConText cannot link "No" to "fever" (different sentences), so terms asked
about in the question take their polarity from a short yes/no answer
(English and Hindi/Hinglish cues).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

CORE_TYPES = {"Medication", "Sign_symptom", "Disease_disorder", "Diagnostic_procedure", "Therapeutic_procedure",
              "Lab_value", "Biological_structure"}
VALUE_TYPES = {"Dosage", "Frequency", "Duration", "Lab_value", "Administration"}

_NEG_ANSWER = re.compile(r"^\W*(no|nope|not really|never|none|nothing|na+h+i+|nahin|nhi|nah|naa|नहीं|ना|nahi hai|"
                         r"not at all|i don't|i do not|i haven't|it isn't|there isn't|there is no)\b", re.I)
_POS_ANSWER = re.compile(r"^\W*(yes|yeah|yep|ya|haan|han|ha|हाँ|हां|ji|jee|जी|sure|i do|i have|it is|there is|"
                         r"correct|right|mm-?hmm|uh-?huh)\b", re.I)


@dataclass
class Fact:
    term: str
    etype: str
    negated: bool = False
    historical: bool = False
    family: bool = False
    hypothetical: bool = False
    value: str = ""
    sentence: str = ""
    source_id: str = ""

    def key(self) -> str:
        return re.sub(r"[^a-z0-9 ]", "", self.term.lower()).strip()

    def to_dict(self):
        return asdict(self)


class Extractor:
    def __init__(self, ner_model: str, device: int | None = None):
        import medspacy  # noqa: F401  (registers the medspacy_context factory)
        import spacy
        import torch
        from transformers import pipeline

        if device is None:
            device = 0 if torch.cuda.is_available() else -1
        # stride: texts longer than the model's 512 tokens are read in overlapping windows, not cut off
        self.ner = pipeline("token-classification", model=ner_model, aggregation_strategy="first", device=device,
                            stride=128)
        self.nlp = spacy.blank("en")
        self.nlp.add_pipe("sentencizer")
        self.context = self.nlp.add_pipe("medspacy_context")
        self._ner_cache: dict[str, list] = {}

    # -------------------------------------------------------------- NER
    @staticmethod
    def _merge(ents: list[dict], text: str) -> list[dict]:
        """'chest' (Biological_structure) + 'pain' (Sign_symptom) -> 'chest pain' (Sign_symptom)."""
        ents = sorted(ents, key=lambda e: e["start"])
        out: list[dict] = []
        for e in ents:
            if out and out[-1]["entity_group"] == "Biological_structure" and \
                    e["entity_group"] in ("Sign_symptom", "Disease_disorder") and \
                    0 <= e["start"] - out[-1]["end"] <= 1:
                prev = out.pop()
                e = {**e, "start": prev["start"], "word": text[prev["start"]:e["end"]]}
            out.append(e)
        return out

    def facts(self, texts: list[str], ids: list[str] | None = None, qa_turns: list[list[tuple[str, str]]] | None = None,
              asker: str | None = None) -> list[list[Fact]]:
        """texts: plain sentences / units. qa_turns (optional): for QA units, the list of
        (speaker, text) turns so yes/no answers can set polarity."""
        ids = ids or [str(i) for i in range(len(texts))]
        if not texts:
            return []
        todo = [t for t in dict.fromkeys(texts) if t not in self._ner_cache]
        if todo:
            for t, ents in zip(todo, self.ner(todo, batch_size=16)):
                self._ner_cache[t] = ents
        if len(self._ner_cache) > 50_000:
            self._ner_cache.clear()
        all_ents = [self._ner_cache[t] if t in self._ner_cache else self.ner(t) for t in texts]
        out = []
        for i, (text, ents) in enumerate(zip(texts, all_ents)):
            ents = self._merge([e for e in ents if e["entity_group"] in CORE_TYPES | VALUE_TYPES], text)
            doc = self.nlp.make_doc(text)
            for name, proc in self.nlp.pipeline:
                if name != "medspacy_context":
                    doc = proc(doc)
            spans = []
            for e in ents:
                if e["entity_group"] not in CORE_TYPES or e["entity_group"] == "Biological_structure":
                    continue
                sp = doc.char_span(e["start"], e["end"], label=e["entity_group"], alignment_mode="expand")
                if sp is not None:
                    spans.append(sp)
            from spacy.util import filter_spans

            doc.ents = filter_spans(spans)
            doc = self.context(doc)
            values = [e for e in ents if e["entity_group"] in VALUE_TYPES]
            facts = []
            for ent in doc.ents:
                val = " ".join(v["word"] for v in values
                               if v["start"] >= ent.end_char and v["start"] - ent.end_char < 60
                               and text[ent.end_char:v["start"]].count(".") == 0)
                facts.append(Fact(term=ent.text, etype=ent.label_, negated=bool(ent._.is_negated),
                                  historical=bool(ent._.is_historical), family=bool(ent._.is_family),
                                  hypothetical=bool(ent._.is_hypothetical), value=val,
                                  sentence=ent.sent.text, source_id=ids[i]))
            if qa_turns is not None and qa_turns[i]:
                facts = self._qa_polarity(facts, qa_turns[i], asker)
            out.append(facts)
        return out

    @staticmethod
    def _qa_polarity(facts: list[Fact], turns: list[tuple[str, str]], asker: str | None) -> list[Fact]:
        q_text = " ".join(t for s, t in turns if s == asker)
        answers = [t for s, t in turns if s != asker]
        if not answers or not q_text:
            return facts
        first = answers[0].strip()
        neg, pos = bool(_NEG_ANSWER.search(first)), bool(_POS_ANSWER.search(first))
        if not (neg or pos) or len(first.split()) > 12:
            return facts
        q_low = q_text.lower()
        for f in facts:
            if f.term.lower() in q_low and f.etype in ("Sign_symptom", "Disease_disorder", "Medication"):
                f.negated = neg and not pos
        return facts
