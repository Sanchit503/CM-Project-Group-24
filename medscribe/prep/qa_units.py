"""Group speaker turns into question-answer units.

Why: a short answer on its own ("नहीं है" / "no") loses what it refers to,
both for the translator and for the judge. A unit is:

    one or more turns by the ASKER (doctor / health worker)
    + the following turns by anyone else, until the asker speaks again.

DISPLACE-M gives speaker segments, not roles, so guess_asker() picks the
speaker who asks most questions. Check that guess on a few recordings.
"""
from __future__ import annotations

import re
from collections import Counter

from medscribe.data.schema import QAUnit, Turn

# Hindi / Hinglish question cues (Devanagari and Latin), plus English ones.
_Q_CUES = re.compile(
    r"(\?|\bक्या\b|\bकब\b|\bकितन\w*|\bकैसे\b|\bकैसा\b|\bकहाँ\b|\bकहां\b|\bक्यों\b|\bकौन\b|"
    r"\bkya\b|\bkab\b|\bkitn\w*|\bkaise\b|\bkahan\b|\bkyun\b|\bkaun\b|"
    r"\bhow\b|\bwhat\b|\bwhen\b|\bdo you\b|\bare you\b|\bhave you\b|\bany\b)", re.I)


def guess_asker(turns: list[Turn]) -> str:
    known = {t.speaker for t in turns}
    for role in ("doctor", "asha", "health_worker", "hw"):
        if role in known:
            return role
    score = Counter()
    for t in turns:
        score[t.speaker] += len(_Q_CUES.findall(t.text or "")) + len(_Q_CUES.findall(t.text_en or ""))
    return score.most_common(1)[0][0] if score else (turns[0].speaker if turns else "")


def build_qa_units(turns: list[Turn], asker: str | None = None, max_words: int = 140,
                   prefix: str = "u") -> list[QAUnit]:
    asker = asker or guess_asker(turns)
    units: list[list[Turn]] = []
    cur: list[Turn] = []
    answered = False
    for t in turns:
        if not (t.text or "").strip():
            continue
        if t.speaker == asker:
            if cur and answered:          # asker speaks after an answer -> new unit
                units.append(cur)
                cur, answered = [], False
            cur.append(t)
        else:
            cur.append(t)
            answered = True
        if sum(len((x.text or "").split()) for x in cur) > max_words and answered:
            units.append(cur)
            cur, answered = [], False
    if cur:
        units.append(cur)
    return [QAUnit(uid=f"{prefix}{i}", turns=u) for i, u in enumerate(units)]
