"""Evidence retrieval and the grader's input format.

Both the planting script (training data) and the real judge use these two
functions, so the grader is trained on inputs built exactly like the ones it
will see on real scribe notes.
"""
from __future__ import annotations

from functools import lru_cache

import torch

KIND_TEXT = {"stated": "NOTE SAYS", "missing": "NOTE IS MISSING"}


def format_grader_input(kind: str, claim: str, evidence: list[str], note_context: list[str] | None = None):
    """-> (text_a, text_b) for a BERT sentence-pair classifier."""
    a = f"{KIND_TEXT[kind]}: {claim}"
    b = "TRANSCRIPT: " + " || ".join(e.replace("\n", " | ") for e in evidence)
    if note_context:
        b += " NOTE: " + " | ".join(note_context)
    return a, b


@lru_cache(maxsize=2)
def _model(name: str, device: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=device)


class Retriever:
    def __init__(self, model_name: str, device: str | None = None):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _model(model_name, device)
        self._cache: dict[str, torch.Tensor] = {}

    def embed(self, texts: list[str], batch_size: int = 64) -> torch.Tensor:
        if not texts:
            return torch.empty(0, self.model.get_sentence_embedding_dimension())
        todo = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if todo:
            emb = self.model.encode(todo, batch_size=batch_size, convert_to_tensor=True,
                                    normalize_embeddings=True, show_progress_bar=False)
            for t, e in zip(todo, emb):
                self._cache[t] = e
        if len(self._cache) > 100_000:
            out = torch.stack([self._cache[t] for t in texts])
            self._cache.clear()
            return out
        return torch.stack([self._cache[t] for t in texts])

    @staticmethod
    def top_k(queries: torch.Tensor, keys: torch.Tensor, k: int) -> tuple[list[list[int]], list[list[float]]]:
        if len(keys) == 0 or len(queries) == 0:
            return [[] for _ in range(len(queries))], [[] for _ in range(len(queries))]
        sims = queries @ keys.T
        k = min(k, keys.shape[0])
        vals, idx = sims.topk(k, dim=1)
        return idx.tolist(), vals.tolist()
