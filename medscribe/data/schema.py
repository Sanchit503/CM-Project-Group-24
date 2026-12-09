"""Common shapes for conversations, whatever dataset they come from."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class Turn:
    speaker: str                 # dataset speaker label, e.g. "doctor", "patient", "spk1"
    text: str                    # text in the original script (Devanagari for DISPLACE-M)
    start: float | None = None   # seconds, if known
    end: float | None = None
    text_en: str | None = None   # English translation (Step 0), if made
    seg_id: str | None = None    # id of the source segment, kept so English links back to Hindi


@dataclass
class QAUnit:
    """A question (one or more asker turns) together with its answer turns.

    The judge and the translator work on these, so a short "no" stays attached
    to the question it answers."""
    uid: str
    turns: list[Turn]

    @property
    def seg_ids(self) -> list[str]:
        return [t.seg_id for t in self.turns if t.seg_id]

    def text(self, lang: str = "orig") -> str:
        lines = []
        for t in self.turns:
            body = t.text_en if lang == "en" else t.text
            lines.append(f"{t.speaker}: {body or ''}".strip())
        return "\n".join(lines)


@dataclass
class Encounter:
    eid: str
    dataset: str
    turns: list[Turn]
    reference_note: str | None = None      # correct note (ACI-Bench) or clinician summary (DISPLACE-M)
    reference_note_en: str | None = None
    audio_path: str | None = None
    meta: dict = field(default_factory=dict)

    def transcript(self, lang: str = "orig") -> str:
        return "\n".join(f"{t.speaker}: {(t.text_en if lang == 'en' else t.text) or ''}" for t in self.turns)

    def to_dict(self) -> dict:
        return asdict(self)
