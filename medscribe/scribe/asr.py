"""Speech-to-text half of each scribe.

Every model gets the same audio, cut into ~30-second pieces. Cuts are moved
back to the quietest point in the last few seconds before the 30 s mark, so
words are not split in half. The text of the pieces is joined back.

Models
  whisper         openai/whisper-large-v3            (Apache-2.0, open)
  indicconformer  ai4bharat/indic-conformer-600m-multilingual  (MIT, gated: accept on HF)
  parrotlet       ekacare/parrotlet-a-2.5-pro        (Health AI Developer Foundations terms:
                                                      read and accept them before use)
"""
from __future__ import annotations

import numpy as np
import torch

SR = 16000


def load_audio(path: str, sr: int = SR) -> np.ndarray:
    import soundfile as sf

    wav, file_sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if file_sr != sr:
        import librosa

        wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr)
    return wav.astype(np.float32)


def mix_channels(paths: list[str], sr: int = SR) -> np.ndarray:
    """Sum separate speaker channels into one (PriMock57 stores doctor / patient apart;
    DISPLACE-M is already single-channel)."""
    waves = [load_audio(p_, sr) for p_ in paths]
    n = max(len(w) for w in waves)
    mix = np.zeros(n, dtype=np.float32)
    for w in waves:
        mix[: len(w)] += w
    peak = np.abs(mix).max() or 1.0
    return (mix / peak * 0.9).astype(np.float32)


def chunk_bounds(wav: np.ndarray, sr: int = SR, chunk_s: float = 30.0, search_s: float = 4.0) -> list[tuple[int, int]]:
    """Cut points near every `chunk_s` seconds, moved to the quietest 50 ms window
    within the last `search_s` seconds before the limit."""
    n, size, search, win = len(wav), int(chunk_s * sr), int(search_s * sr), int(0.05 * sr)
    bounds, start = [], 0
    while start < n:
        end = min(start + size, n)
        if end < n:
            lo = max(start + size - search, start + 1)
            seg = wav[lo:end]
            if len(seg) > win:
                energy = np.convolve(seg ** 2, np.ones(win) / win, mode="valid")
                end = lo + int(np.argmin(energy)) + win // 2
        bounds.append((start, end))
        start = end
    return bounds


class WhisperASR:
    name = "whisper"

    def __init__(self, model: str = "openai/whisper-large-v3", language: str | None = "hi", device=None):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.proc = WhisperProcessor.from_pretrained(model)
        self.model = WhisperForConditionalGeneration.from_pretrained(model, torch_dtype=dtype).to(self.device).eval()
        self.language, self.dtype = language, dtype

    @torch.no_grad()
    def __call__(self, piece: np.ndarray) -> str:
        return self.batch([piece])[0]

    @torch.no_grad()
    def batch(self, pieces: list[np.ndarray]) -> list[str]:
        """Several <=30 s pieces in one GPU call (much faster than one at a time)."""
        feats = self.proc(pieces, sampling_rate=SR, return_tensors="pt").input_features.to(self.device, self.dtype)
        kw = {"task": "transcribe", "num_beams": 1, "do_sample": False}
        if self.language:
            kw["language"] = self.language
        ids = self.model.generate(feats, **kw)
        return [t.strip() for t in self.proc.batch_decode(ids, skip_special_tokens=True)]


class IndicConformerASR:
    """Usage follows the AI4Bharat model card: model(wav_tensor, lang, decoder).
    Needs: accept the model terms on Hugging Face, `hf auth login`, onnxruntime."""
    name = "indicconformer"

    def __init__(self, model: str = "ai4bharat/indic-conformer-600m-multilingual", language: str = "hi",
                 decoder: str = "ctc", device=None):
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(model, trust_remote_code=True)
        self.language, self.decoder = language, decoder

    @torch.no_grad()
    def __call__(self, piece: np.ndarray) -> str:
        wav = torch.from_numpy(piece).unsqueeze(0)
        out = self.model(wav, self.language, self.decoder)
        return (out[0] if isinstance(out, (list, tuple)) else str(out)).strip()


class ParrotletASR:
    """Eka Care Parrotlet-a 2.5 Pro. Its card: transformers>=4.52,<5; max 30 s per call."""
    name = "parrotlet"

    def __init__(self, model: str = "ekacare/parrotlet-a-2.5-pro", language: str | None = None, device=None):
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(model, trust_remote_code=True)
        if torch.cuda.is_available():
            self.model = self.model.to("cuda")

    @torch.no_grad()
    def __call__(self, piece: np.ndarray) -> str:
        # the card's default stops at 256 new tokens; Eka's <=30 s clips needed at most 130, but dense
        # 30 s conversation pieces could need more. Greedy decoding, so shorter outputs are unchanged.
        return str(self.model.transcribe(piece, SR, max_new_tokens=448)).strip()


ASR_CLASSES = {"whisper": WhisperASR, "indicconformer": IndicConformerASR, "parrotlet": ParrotletASR}


def build_asr(name: str, cfg: dict):
    c = dict(cfg["scribes"]["asr"][name])
    model = c.pop("model")
    return ASR_CLASSES[name](model=model, **c)


def transcribe(asr, wav: np.ndarray, chunk_s: float = 30.0, search_s: float = 4.0, batch_size: int = 8) -> dict:
    bounds = chunk_bounds(wav, SR, chunk_s, search_s)
    texts = [""] * len(bounds)
    voiced = [i for i, (a, b) in enumerate(bounds) if np.abs(wav[a:b]).max() >= 1e-4]   # skip pure silence
    if hasattr(asr, "batch"):
        for k in range(0, len(voiced), batch_size):
            idx = voiced[k:k + batch_size]
            for i, t in zip(idx, asr.batch([wav[bounds[i][0]:bounds[i][1]] for i in idx])):
                texts[i] = t
    else:
        for i in voiced:
            texts[i] = asr(wav[bounds[i][0]:bounds[i][1]])
    pieces = [{"start": a / SR, "end": b / SR, "text": t} for (a, b), t in zip(bounds, texts)]
    return {"text": " ".join(t for t in texts if t).strip(), "chunks": pieces}
