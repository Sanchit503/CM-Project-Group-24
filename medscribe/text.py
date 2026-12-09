"""Small text helpers shared by planting, the judge and the scorers."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import yaml

from medscribe.config import p

# --------------------------------------------------------------------------
# Note splitting
# --------------------------------------------------------------------------
_HEADING_RE = re.compile(r"^\s*([A-Z][A-Z /&\-]{2,60})\s*:?\s*$")
_INLINE_HEADING_RE = re.compile(r"^\s*(complaints?|history|medicines?|medications?|advice|follow[- ]?up|plan|assessment)\s*:\s*(.*)$", re.I)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_ABBREV_END = re.compile(r"\b(dr|mr|mrs|ms|vs|e\.g|i\.e|approx|no|st)\.$", re.I)
_TITLE_RE = re.compile(r"^(clinical|medical|consultation|visit)?\s*(note|summary|record)\s*:?$", re.I)


@dataclass
class NoteSentence:
    idx: int
    section: str
    text: str


def split_sentences(text: str) -> list[str]:
    """Split running text into sentences (simple, but keeps '2.5 mg' and 'Dr.' intact)."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = _SENT_SPLIT_RE.split(text)
    out: list[str] = []
    for part in parts:
        if out and _ABBREV_END.search(out[-1]):
            out[-1] = out[-1] + " " + part
        else:
            out.append(part)
    return [s.strip() for s in out if s.strip()]


def split_note(note: str) -> list[NoteSentence]:
    """Split a clinical note into (section, sentence). Handles ALL-CAPS headings
    (ACI-Bench style) and 'Heading: text' lines (our five-heading scribe notes)."""
    section = ""
    out: list[NoteSentence] = []
    for raw_line in note.replace("\r", "").split("\n"):
        line = re.sub(r"\*\*|__|^#+\s*", "", raw_line).strip().lstrip("-*• ").strip()   # markdown from LLMs
        if not line or _TITLE_RE.match(line):
            continue
        m = _HEADING_RE.match(line)
        if m and len(line.split()) <= 6:
            section = m.group(1).strip().title()
            continue
        m = _INLINE_HEADING_RE.match(line)
        if m:
            section = m.group(1).strip().title()
            line = m.group(2).strip()
            if not line:
                continue
        for s in split_sentences(line):
            out.append(NoteSentence(len(out), section, s))
    return out


def summary_lines(summary: str) -> list[str]:
    """Clinician summary -> the lines the judge checks for omissions.
    - split_note, not split_sentences: summaries are often lines without full stops ("No fever / PMH: asthma");
      split_sentences joined them into one long blob (bug fixed 28 Nov, docs/DECISIONS.md D15).
    - a line needs >= 2 words OR one real word (>= 3 letters): a numbered plan "1.<tab>Change COCP to POP"
      otherwise leaves a bare "1." that was graded as a major omission (bug fixed 6 Dec, D16), while one-word
      facts such as "NKDA" or "Eczema" are kept (a first ">= 2 words" fix dropped them)."""
    return [s.text for s in split_note(summary)
            if len(s.text.split()) >= 2 or re.search(r"[A-Za-zऀ-ॿ]{3,}", s.text)]


def is_not_discussed(sentence: str) -> bool:
    return bool(re.fullmatch(r"\W*(not discussed|none discussed|n/?a|none)\W*", sentence.strip(), re.I))


# --------------------------------------------------------------------------
# Lexicon matching
# --------------------------------------------------------------------------
def phrase_regex(phrases: list[str]) -> re.Pattern:
    phrases = sorted({ph.lower() for ph in phrases if ph}, key=len, reverse=True)
    body = "|".join(re.escape(ph) for ph in phrases)
    return re.compile(rf"(?<![\w-])(?:{body})(?![\w-])", re.I)


@lru_cache(maxsize=1)
def severity_rules() -> dict:
    with open(p("configs/severity_rules.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def _category_regexes() -> dict[str, re.Pattern]:
    from medscribe.lexicons import clinical_words, disease_names, drug_names

    cats = dict(severity_rules()["categories"])
    cats["medication"] = list(cats["medication"]) + drug_names()
    cats["diagnosis"] = list(cats["diagnosis"]) + disease_names()
    cats["other_clinical"] = clinical_words()
    return {name: phrase_regex(words) for name, words in cats.items()}


CATEGORY_ORDER = ["danger_sign", "referral", "allergy", "medication", "diagnosis",
                  "symptom", "test_or_vital", "follow_up", "advice", "history"]


def categories_of(text: str) -> list[str]:
    """Which clinical content categories a sentence touches (lexicon based).
    'other_clinical' = clinical words but none of the named categories;
    'nonmedical' = nothing clinical at all."""
    regs = _category_regexes()
    found = [c for c in CATEGORY_ORDER if regs[c].search(text)]
    if found:
        return found
    return ["other_clinical"] if regs["other_clinical"].search(text) else ["nonmedical"]


def is_clinical(text: str) -> bool:
    return categories_of(text) != ["nonmedical"]


def main_category(text: str) -> str:
    return categories_of(text)[0]


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()
