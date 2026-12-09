"""Step 0: translate Hindi / code-mixed transcripts to English for the judge.

Two backends; the pilot (scripts/05_translation_pilot.py) decides which one
is used for the full run:

  indictrans2  ai4bharat/indictrans2-indic-en-1B (MIT, gated - accept terms on HF)
               Sentence-level model, so each turn is translated on its own AND
               each question-answer unit is translated as one joined text.
  llm          an instruction-tuned LLM told to keep line structure, speaker
               labels, negation, numbers and medicine names.

Output per recording: a JSON with, for every QA unit, the source segment ids,
the Hindi text, per-turn English and the joined-unit English. The judge uses
the joined-unit English as evidence (keeps short answers attached to their
question) and the per-turn English for yes/no handling.
"""
from __future__ import annotations

import re
import unicodedata

import torch

from medscribe.data.schema import QAUnit

LLM_TRANSLATE_PROMPT = """Translate this conversation between a health worker and a patient from Hindi (with some English words) into English.

Rules:
- Keep exactly one output line per input line, in the same order, with the same speaker label before the colon.
- Keep yes/no answers and negation exactly ("नहीं है" after a question means "No").
- Keep every number, dose, how often and for how long exactly.
- Keep medicine names (including brand names) as they are, written in English letters.
- Do not add or explain anything.

Conversation:
{text}

English:"""


_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DECIMAL = re.compile(r"\d+\.\d+")


def repair_decimals(source: str, english: str) -> str:
    """IndicTrans2 sometimes writes a decimal from the source as "2. 5" ("Letoval 2.5 mg" -> "2. 5 mg"; 2 of 3
    decimals in the 6 Dec pilot). Join "a. b" back to "a.b" only when "a.b" is a decimal in the Hindi source, so a
    real sentence break ("day 2. 5 patients ...") is left alone. Bug logged as docs/DECISIONS.md D16."""
    for num in set(_DECIMAL.findall(source.translate(_DEV_DIGITS))):
        a, b = num.split(".", 1)
        english = re.sub(rf"(?<![\d.]){re.escape(a)}\.\s+{re.escape(b)}(?![\d])", num, english)
    return english


class IndicTrans2Translator:
    def __init__(self, model: str, src_lang: str = "hin_Deva", device=None, num_beams: int = 5):
        from IndicTransToolkit.processor import IndicProcessor  # pip install IndicTransToolkit
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ip = IndicProcessor(inference=True)
        self.tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model, trust_remote_code=True,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32).to(self.device).eval()
        self.src, self.tgt, self.beams = src_lang, "eng_Latn", num_beams

    @torch.no_grad()
    def translate(self, sentences: list[str], batch_size: int = 16) -> list[str]:
        out = []
        for i in range(0, len(sentences), batch_size):
            # NFC: IndicProcessor turns precomposed nukta letters (U+0958-095F, e.g. फ़) into the literal text
            # "़", which then shows up in the English ("f093Cheel"). NFC rewrites them as letter + nukta.
            batch = [unicodedata.normalize("NFC", s) if s.strip() else "." for s in sentences[i:i + batch_size]]
            pre = self.ip.preprocess_batch(batch, src_lang=self.src, tgt_lang=self.tgt)
            enc = self.tok(pre, truncation=True, padding="longest", return_tensors="pt",
                           return_attention_mask=True).to(self.device)
            # use_cache=False: IndicTrans2's custom decoder reads past_key_values[0][0].shape, which the
            # cache object of transformers 4.5x does not provide (AttributeError). Same output, slower.
            gen = self.model.generate(**enc, use_cache=False, min_length=0, max_length=256, num_beams=self.beams,
                                      num_return_sequences=1)
            dec = self.tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            post = self.ip.postprocess_batch(dec, lang=self.tgt)
            out.extend(repair_decimals(src, en) for src, en in zip(batch, post))
        return out

    def translate_units(self, units: list[QAUnit]) -> list[dict]:
        turn_texts = [t.text for u in units for t in u.turns]
        per_turn = self.translate(turn_texts)
        joined = self.translate([" ".join(t.text for t in u.turns) for u in units])
        res, k = [], 0
        for u, j in zip(units, joined):
            lines = []
            for t in u.turns:
                lines.append({"speaker": t.speaker, "seg_id": t.seg_id, "hi": t.text, "en": per_turn[k]})
                k += 1
            res.append({"uid": u.uid, "seg_ids": u.seg_ids, "turns": lines, "unit_en": j})
        return res


class LLMTranslator:
    def __init__(self, model: str, max_new_tokens: int = 512):
        from medscribe.scribe.notewriter import NoteWriter

        self.nw = NoteWriter(model, max_new_tokens=max_new_tokens)

    @torch.no_grad()
    def _gen(self, text: str) -> str:
        tok, model = self.nw.tok, self.nw.model
        msgs = [{"role": "user", "content": LLM_TRANSLATE_PROMPT.format(text=text)}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        ids = ids.to(model.device)
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=self.nw.max_new_tokens,
                             do_sample=False, temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def translate_units(self, units: list[QAUnit]) -> list[dict]:
        res = []
        for u in units:
            src = "\n".join(f"{t.speaker}: {t.text}" for t in u.turns)
            en = self._gen(src)
            lines = [ln for ln in en.splitlines() if ln.strip()]
            turns = []
            for i, t in enumerate(u.turns):
                ln = lines[i] if i < len(lines) else ""
                ln = re.sub(rf"^\s*{re.escape(t.speaker)}\s*:\s*", "", ln)
                turns.append({"speaker": t.speaker, "seg_id": t.seg_id, "hi": t.text, "en": ln})
            res.append({"uid": u.uid, "seg_ids": u.seg_ids, "turns": turns,
                        "unit_en": " ".join(x["en"] for x in turns), "line_count_ok": len(lines) == len(u.turns)})
        return res


def build_translator(cfg: dict, backend: str | None = None, small: bool = False):
    t = cfg["translation"]
    backend = backend or t["backend"]
    if backend == "indictrans2":
        return IndicTrans2Translator(t["indictrans2_small"] if small else t["indictrans2_model"], t["src_lang"])
    if backend == "llm":
        return LLMTranslator(t["llm_model"])
    raise ValueError(backend)
