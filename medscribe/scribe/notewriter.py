"""Note-writing half of each scribe: an instruction-tuned LLM, one fixed prompt,
greedy decoding (temperature 0), 4-bit weights for the 7-8B models."""
from __future__ import annotations

import torch

NOTE_INSTRUCTION = """You are a medical scribe. Below is the transcript of a conversation between a health worker and a patient. The transcript may be in Hindi, English or a mix of both.

Write a short clinical note in English with exactly these five headings:
Complaints:
History:
Medicines:
Advice:
Follow-up:

Rules:
- Use only what was said in the conversation. Do not add anything that was not said.
- Keep yes/no answers, numbers, doses, how often, and for how long exactly as said.
- If nothing was said for a heading, write "not discussed" under it.

Transcript:
{transcript}

Note:"""


class NoteWriter:
    def __init__(self, model: str, max_new_tokens: int = 700, max_input_tokens: int = 24000, device=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        kw = {}
        if "bnb-4bit" in model or "4bit" in model:
            pass                                   # weights already 4-bit (quantization config ships with repo)
        elif self.device == "cuda" and any(s in model.lower() for s in ("7b", "8b")):
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.float16)
        # fp16, not bf16: the Colab T4 has no bf16 support
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16, device_map="auto"
                                                          if self.device == "cuda" else None, **kw).eval()
        self.max_new_tokens, self.max_input_tokens = max_new_tokens, max_input_tokens
        self.name = model

    @torch.no_grad()
    def __call__(self, transcript: str) -> dict:
        msgs = [{"role": "user", "content": NOTE_INSTRUCTION.format(transcript=transcript)}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        truncated = False
        if ids.shape[1] > self.max_input_tokens:          # keep the start and the end of very long transcripts
            truncated = True
            half = self.max_input_tokens // 2
            ids = torch.cat([ids[:, :half], ids[:, -half:]], dim=1)
        ids = ids.to(self.model.device)
        out = self.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=self.max_new_tokens,
                                  do_sample=False, temperature=None, top_p=None, top_k=None,
                                  pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        note = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        return {"note": note, "input_tokens": int(ids.shape[1]), "truncated": truncated}
