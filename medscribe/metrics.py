"""Step 5 scores: word error rate, ROUGE-L, danger score."""
from __future__ import annotations

import jiwer

from medscribe.prep.normalize import Normalizer


def wer_scores(reference: str, hypothesis: str, normalizer: Normalizer | None = None) -> dict:
    """Raw WER, normalised WER (same script both sides) and CER on normalised text."""
    normalizer = normalizer or Normalizer()
    raw_r, raw_h = " ".join(reference.split()), " ".join(hypothesis.split())
    n_r, n_h = normalizer(reference), normalizer(hypothesis)
    out = {"wer_raw": jiwer.wer(raw_r, raw_h) if raw_r else None}
    if n_r:
        m = jiwer.process_words(n_r, n_h)
        out.update({"wer": m.wer, "substitutions": m.substitutions, "deletions": m.deletions,
                    "insertions": m.insertions, "ref_words": len(n_r.split()),
                    "cer": jiwer.cer(n_r, n_h)})
    return out


def rouge_l(reference: str, hypothesis: str) -> float | None:
    if not reference or not hypothesis:
        return None
    from rouge_score import rouge_scorer

    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return sc.score(reference, hypothesis)["rougeL"].fmeasure


def danger_from_counts(counts: dict, weights: dict) -> float:
    return float(sum(weights.get(k, 0) * v for k, v in counts.items()))
