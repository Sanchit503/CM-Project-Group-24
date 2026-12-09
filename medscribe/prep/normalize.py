"""Text normalisation for word error rate on Hindi / code-mixed transcripts.

Problem: one side may write an English word in Latin letters ("doctor") and
the other in Devanagari ("डॉक्टर"). Plain WER counts that as an error although
the word was heard correctly. We apply the SAME steps to both sides:

  1. Unicode NFC, Devanagari normalisation (nukta, chandrabindu/anusvara,
     danda) via indic-nlp-library
  2. lower-case, strip punctuation, Devanagari digits -> 0-9
  3. Latin-script words -> Devanagari, with a pluggable transliterator
       - "lexicon": a word map built from the data itself (pairs aligned between
         two transcripts of the same audio) + a seed map of common
         medical / everyday English words  [default, no extra install]
       - "indicxlit": AI4Bharat IndicXlit, if installed
  4. optional: Hindi number words -> digits

Report raw WER, normalised WER and CER together so the reader can see how
much the script fix changes the number.
"""
from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache

_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_PUNCT = re.compile(r"[^\w\sऀ-ॿ]|[।॥_]")  # keeps letters/digits/Devanagari, drops । ॥
_LATIN_WORD = re.compile(r"^[a-z][a-z'\-]*$")

# Seed map: English words common in Indian health conversations, as usually
# written in Devanagari. Extend with build_lexicon_from_pairs() on real data.
SEED_LATIN_TO_DEV = {
    "doctor": "डॉक्टर", "hospital": "हॉस्पिटल", "medicine": "मेडिसिन", "tablet": "टैबलेट", "tablets": "टैबलेट",
    "injection": "इंजेक्शन", "fever": "फीवर", "bp": "बीपी", "sugar": "शुगर", "test": "टेस्ट", "report": "रिपोर्ट",
    "checkup": "चेकअप", "check": "चेक", "up": "अप", "pressure": "प्रेशर", "blood": "ब्लड", "ok": "ओके",
    "okay": "ओके", "vaccine": "वैक्सीन", "tika": "टीका", "asha": "आशा", "anm": "एएनएम", "phc": "पीएचसी",
    "x-ray": "एक्सरे", "xray": "एक्सरे", "scan": "स्कैन", "ultrasound": "अल्ट्रासाउंड", "iron": "आयरन",
    "calcium": "कैल्शियम", "syrup": "सिरप", "drip": "ड्रिप", "operation": "ऑपरेशन", "delivery": "डिलीवरी",
    "normal": "नॉर्मल", "problem": "प्रॉब्लम", "pain": "पेन", "weight": "वेट", "card": "कार्ड",
    "mobile": "मोबाइल", "phone": "फोन", "number": "नंबर", "time": "टाइम", "date": "डेट", "week": "वीक",
    "month": "मंथ", "mg": "एमजी", "ml": "एमएल", "thyroid": "थायराइड", "tb": "टीबी", "hb": "एचबी",
}

HINDI_NUMBERS = {"एक": "1", "दो": "2", "तीन": "3", "चार": "4", "पांच": "5", "पाँच": "5", "छह": "6", "छः": "6",
                 "सात": "7", "आठ": "8", "नौ": "9", "दस": "10", "ग्यारह": "11", "बारह": "12", "पंद्रह": "15",
                 "बीस": "20", "तीस": "30", "चालीस": "40", "पचास": "50", "सौ": "100"}


@lru_cache(maxsize=1)
def _indic_normalizer():
    try:
        from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

        return IndicNormalizerFactory().get_normalizer("hi")
    except Exception:  # library missing -> NFC only
        return None


class Normalizer:
    def __init__(self, transliterator: str = "lexicon", lexicon: dict | None = None, numbers_to_digits: bool = True):
        self.mode = transliterator
        self.lex = dict(SEED_LATIN_TO_DEV)
        if lexicon:
            self.lex.update(lexicon)
        self.numbers = numbers_to_digits
        self._xlit = None
        if transliterator == "indicxlit":
            from ai4bharat.transliteration import XlitEngine  # optional heavy dependency

            self._xlit = XlitEngine("hi", beam_width=4, rescore=True)

    def _latin_to_dev(self, w: str) -> str:
        if self.mode == "none":          # English-only data: no script change
            return w
        if w in self.lex:
            return self.lex[w]
        if self._xlit is not None:
            return self._xlit.translit_word(w, topk=1)["hi"][0]
        return w

    def __call__(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text or "")
        norm = _indic_normalizer()
        if norm is not None:
            text = norm.normalize(text)
        text = text.translate(_DEV_DIGITS).lower()
        text = _PUNCT.sub(" ", text)
        out = []
        for w in text.split():
            if _LATIN_WORD.match(w):
                w = self._latin_to_dev(w)
            if self.numbers:
                w = HINDI_NUMBERS.get(w, w)
            out.append(w)
        return " ".join(out)


def build_lexicon_from_pairs(pairs: list[tuple[str, str]], min_count: int = 2) -> dict:
    """Learn Latin->Devanagari word pairs from aligned transcripts of the same audio
    (e.g. a speech model that writes English words in Latin vs a Devanagari reference).
    Only 1-to-1 substitutions where exactly one side is Latin are kept."""
    import jiwer
    from collections import Counter

    base = Normalizer("lexicon", numbers_to_digits=False)
    counts = Counter()
    for ref, hyp in pairs:
        r, h = base(ref).split(), base(hyp).split()
        if not r or not h:
            continue
        al = jiwer.process_words(" ".join(r), " ".join(h)).alignments[0]
        for c in al:
            if c.type == "substitute" and c.ref_end_idx - c.ref_start_idx == 1 and c.hyp_end_idx - c.hyp_start_idx == 1:
                a, b = r[c.ref_start_idx], h[c.hyp_start_idx]
                if _LATIN_WORD.match(b) and not _LATIN_WORD.match(a):
                    counts[(b, a)] += 1
                elif _LATIN_WORD.match(a) and not _LATIN_WORD.match(b):
                    counts[(a, b)] += 1
    best = {}
    for (lat, dev), n in counts.most_common():
        if n >= min_count and lat not in best:
            best[lat] = dev
    return best


def save_lexicon(lex: dict, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(lex, f, ensure_ascii=False, indent=1)
