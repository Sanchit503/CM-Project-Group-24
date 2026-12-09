"""Judge step 4: Grade. Runs the fine-tuned grader on every finding."""
from __future__ import annotations

import torch

from medscribe.judge.compare import Finding
from medscribe.judge.evidence import format_grader_input
from medscribe.judge.rules import rule_grade


class Grader:
    def __init__(self, model_dir: str, max_len: int = 384, device: str | None = None,
                 min_error_prob: float | None = None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.max_len = max_len
        # None = plain argmax. Else: an error only if 1 - P(none) >= min_error_prob, then the likeliest error level
        self.min_error_prob = min_error_prob

    @torch.no_grad()
    def __call__(self, findings: list[Finding], batch_size: int = 32) -> list[Finding]:
        for i in range(0, len(findings), batch_size):
            chunk = findings[i:i + batch_size]
            pairs = [format_grader_input(f.grader_kind, f.claim, f.evidence, f.note_context) for f in chunk]
            # longest_first: same as training's only_second when the claim is short, and still
            # works when the claim itself is longer than max_len (long transcript passages)
            enc = self.tok([a for a, _ in pairs], [b for _, b in pairs], truncation="longest_first",
                           max_length=self.max_len, padding=True, return_tensors="pt").to(self.device)
            pr = self.model(**enc).logits.float().softmax(-1).cpu()
            for f, row in zip(chunk, pr):
                f.label = self.labels[int(row.argmax())]
                if self.min_error_prob is not None and "none" in self.labels:
                    i_none = self.labels.index("none")
                    if 1.0 - float(row[i_none]) < self.min_error_prob:
                        f.label = "none"
                    else:
                        err = [(float(row[i]), lab) for i, lab in enumerate(self.labels) if lab != "none"]
                        f.label = max(err)[1]
                f.label_probs = [round(float(x), 4) for x in row]
        return findings


class RuleGrader:
    """Baseline: labels from the severity-rules file only."""

    labels = ["none", "minor", "major", "critical"]

    def __call__(self, findings: list[Finding], batch_size: int = 0) -> list[Finding]:
        for f in findings:
            f.label = rule_grade(f.grader_kind, f.claim)
        return findings


def danger_score(findings: list[Finding], weights: dict) -> float:
    return float(sum(weights.get(f.label, 0) for f in findings))
