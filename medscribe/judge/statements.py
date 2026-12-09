"""Judge helper: rewrite each question-answer unit as plain statements.

This is the brief's backup for the Compare step. NLI models (the "does this
text support that sentence?" models) are trained on short, plain sentences.
A transcript unit is a question and its answer ("Any fever?" - "No."), often
about several things at once, and NLI handles it badly. Measured before this
step existed: about 6 false alarms per CORRECT note, and the judge found about
12% of the errors clinicians marked in real model notes.

An instruction-tuned LLM rewrites each unit as short statements
("The patient has no fever."). It must keep negation, numbers, durations,
medicine names and who a fact is about. The statements are EXTRA evidence:
the original units are always used too.

- Model: one that writes none of the scribes' notes (scribes use Llama 3.1 and
  Qwen2.5), so the judge shares no model with a scribe it scores.
- Reproducible: fixed prompt (PROMPT_VERSION), greedy decoding and a pinned
  model version (configs/model_revisions.yaml).
- Results are cached on disk, keyed by (model, prompt version, unit text), so
  every run after the first reads the same statements back.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch

PROMPT_VERSION = "s1"
PROMPT = """Below is one exchange from a medical consultation. Lines starting with "{asker}:" are the clinician; the other lines are the patient or someone with them.

Rewrite every fact the exchange states as short, plain English sentences, one per line.
Rules:
- One fact per sentence. Say who it is about: "The patient ...", "The patient's mother ...".
- A short answer takes its meaning from the question: "Any fever?" "No." -> "The patient has no fever."
- Keep negation, numbers, doses, how often, for how long, left or right, and medicine names exactly as said.
- Write only what is said. Do not add, guess, explain or give advice of your own.
- A clinician's advice or plan is a fact too: "The clinician advised drinking more fluids."
- Leave out greetings and small talk. If the exchange states no fact, write only: NONE

Exchange:
{text}

Facts:"""

_LINE_PREFIX = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


def parse_statements(raw: str) -> list[str]:
    out = []
    for line in raw.splitlines():
        line = _LINE_PREFIX.sub("", line).strip()
        if not line or line.upper().startswith("NONE") or len(line.split()) < 3:
            continue
        out.append(line if line.endswith((".", "?", "!")) else line + ".")
    seen, uniq = set(), []
    for s in out:
        if s.lower() not in seen:
            seen.add(s.lower())
            uniq.append(s)
    return uniq[:12]


class StatementWriter:
    def __init__(self, model: str, cache_dir: str | Path, max_new_tokens: int = 220, batch_size: int = 16,
                 device=None):
        self.model_name, self.max_new_tokens, self.batch_size = model, max_new_tokens, batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        slug = model.replace("/", "--")
        self.cache_file = Path(cache_dir) / f"{slug}_{PROMPT_VERSION}.jsonl"
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, dict] = {}
        if self.cache_file.exists():
            for line in self.cache_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.cache[r["key"]] = r
        self._tok = self._model = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._tok.padding_side = "left"
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=dtype).to(self.device).eval()

    @staticmethod
    def key(text: str, asker: str) -> str:
        return hashlib.sha1(f"{PROMPT_VERSION}\x00{asker}\x00{text}".encode("utf-8")).hexdigest()

    @torch.no_grad()
    def _generate(self, prompts: list[str]) -> list[str]:
        self._load()
        tok, model = self._tok, self._model
        texts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
                 for q in prompts]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        out = model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False, temperature=None,
                             top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in out]

    def __call__(self, unit_texts: list[str], asker: str) -> list[list[str]]:
        keys = [self.key(t, asker) for t in unit_texts]
        todo = sorted({(k, t) for k, t in zip(keys, unit_texts) if k not in self.cache}, key=lambda x: len(x[1]))
        new = []
        for i in range(0, len(todo), self.batch_size):
            chunk = todo[i:i + self.batch_size]
            raws = self._generate([PROMPT.format(asker=asker, text=t) for _, t in chunk])
            for (k, t), raw in zip(chunk, raws):
                r = {"key": k, "model": self.model_name, "prompt_version": PROMPT_VERSION, "asker": asker,
                     "unit": t, "raw": raw, "statements": parse_statements(raw)}
                self.cache[k] = r
                new.append(r)
        if new:
            with self.cache_file.open("a", encoding="utf-8", newline="\n") as f:
                for r in new:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return [self.cache[k]["statements"] for k in keys]
