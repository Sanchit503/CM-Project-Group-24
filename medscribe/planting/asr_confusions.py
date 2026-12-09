"""Mine real speech-recognition confusions.

ACI-Bench ships, for many conversations, both the raw ASR transcript and a
human-corrected transcript. Aligning them word by word gives pairs like
("lisinopril" -> "listen april") that a real speech model actually produced.
Planting these into notes gives the grader examples of how real scribes go
wrong, not only the errors we can think of.

The same function works on any (reference, hypothesis) text pairs, so once our
own speech models have run on DISPLACE-M dev audio, their confusions can be
added the same way (mine_pairs on our ASR output vs the human transcript).
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

import jiwer

from medscribe import lexicons as L
from medscribe.config import p

_FILLERS = {"um", "uh", "mm", "hmm", "mm-hmm", "uh-huh", "huh", "oh", "ah", "okay", "ok", "yeah", "so", "and",
            "the", "a", "an", "like", "you", "know", "i", "it", "is", "that", "of", "to"}
_SPK = re.compile(r"\[[a-z_ ]+\]", re.I)


def _norm(text: str) -> list[str]:
    text = _SPK.sub(" ", text.lower())
    text = re.sub(r"[^a-z0-9'/\- ]+", " ", text)
    return text.split()


def mine_pairs(pairs: list[tuple[str, str]], max_len: int = 3) -> Counter:
    """pairs: (reference_text, asr_text). Returns Counter{(ref_phrase, hyp_phrase): n}."""
    counts: Counter = Counter()
    for ref, hyp in pairs:
        r, h = _norm(ref), _norm(hyp)
        if not r or not h:
            continue
        out = jiwer.process_words(" ".join(r), " ".join(h))
        for chunk in out.alignments[0]:
            if chunk.type != "substitute":
                continue
            rw = r[chunk.ref_start_idx:chunk.ref_end_idx]
            hw = h[chunk.hyp_start_idx:chunk.hyp_end_idx]
            if not (1 <= len(rw) <= max_len and 1 <= len(hw) <= max_len):
                continue
            rs, hs = " ".join(rw), " ".join(hw)
            if rs.replace("-", "").replace("'", "") == hs.replace("-", "").replace("'", ""):
                continue
            if set(rw) <= _FILLERS or set(hw) <= _FILLERS:
                continue
            if L.NUMBER_WORDS.get(rs) == hs or L.NUMBER_WORDS.get(hs) == rs:
                continue      # "two" vs "2" is formatting, not an error
            counts[(rs, hs)] += 1
    return counts


def _is_formatting(ref: str, hyp: str) -> bool:
    """Plural / tense / spacing variants are not meaningful substitutions."""
    from rapidfuzz.fuzz import ratio

    if ref in {"all right", "alright", "all", "okay", "ok"}:
        return True
    a, b = ref.replace(" ", ""), hyp.replace(" ", "")
    if a == b or ratio(a, b) >= 90:
        return True
    stem = lambda w: re.sub(r"(ing|ed|es|s|er|ly|'s)$", "", w)  # noqa: E731
    if stem(a) == stem(b):
        return True
    for x, y in ((a, b), (b, a)):
        if x.startswith(y) and len(x) - len(y) <= 3 and x[len(y):] in {"s", "es", "ed", "d", "ing", "er", "ly", "y"}:
            return True
    return False


def build_table(counts: Counter, medical_vocab: set[str], min_count: int = 1) -> dict:
    """{ref: {"medical": bool, "hyps": {hyp: count}}}"""
    table: dict = defaultdict(lambda: {"medical": False, "hyps": {}})
    for (ref, hyp), n in counts.items():
        if n < min_count or len(ref) < 3 or _is_formatting(ref, hyp):
            continue
        med = any(w in medical_vocab and len(w) >= 4 for w in ref.split() + hyp.split()) or ref in medical_vocab
        table[ref]["medical"] = table[ref]["medical"] or med
        table[ref]["hyps"][hyp] = table[ref]["hyps"].get(hyp, 0) + n
    return dict(table)


def save_table(table: dict, name: str = "asr_confusions_aci.json"):
    out = p("data/processed/lexicons") / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def load_table(name: str | None = None) -> dict:
    """One table by name, or (default) every asr_confusions_*.json merged
    (ACI-Bench + our own models on the DISPLACE-M dev pool, if mined)."""
    d = p("data/processed/lexicons")
    files = [d / name] if name else sorted(d.glob("asr_confusions_*.json"))
    merged: dict = {}
    for f in files:
        if not f.exists():
            continue
        for ref, ent in json.loads(f.read_text(encoding="utf-8")).items():
            m = merged.setdefault(ref, {"medical": False, "hyps": {}})
            m["medical"] = m["medical"] or ent["medical"]
            for hyp, n in ent["hyps"].items():
                m["hyps"][hyp] = m["hyps"].get(hyp, 0) + n
    return merged
