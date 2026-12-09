"""Loaders for every dataset the project uses.

ACI-Bench   - judge training (207 English conversations with correct notes)
              + real ASR-vs-corrected transcripts, used to mine ASR confusions
MEDEC-MS    - judge training (clinical texts with one doctor-inserted error)
PriMock57   - DEVELOPMENT STAND-IN ONLY: 57 mock English GP consultations with
              audio. Used to smoke-test the audio -> note -> judge pipeline
              while DISPLACE-M access is pending. Acted, not real.
Eka ASR hi  - DEVELOPMENT ONLY: short real Hindi medical clips with reference
              text; used to develop the Hindi WER normalisation.
DISPLACE-M  - the test data. Adapter is written against the challenge
              description and must be checked once the data arrives.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from medscribe.config import p
from medscribe.data.schema import Encounter, Turn

ACI_FILES = ["train", "valid", "clinicalnlp_taskB_test1", "clinicalnlp_taskC_test2", "clef_taskC_test3"]
_TURN_RE = re.compile(r"^\[([a-z_ ]+)\]\s*(.*)$", re.I)


def parse_bracket_dialogue(dialogue: str) -> list[Turn]:
    """ACI-Bench style: '[doctor] text\\n[patient] text'."""
    turns: list[Turn] = []
    for i, line in enumerate(str(dialogue).replace("\r", "").split("\n")):
        line = line.strip()
        if not line:
            continue
        m = _TURN_RE.match(line)
        if m:
            spk = m.group(1).strip().lower()
            spk = "doctor" if spk.startswith("doctor") else ("patient" if spk.startswith("patient") else spk)
            turns.append(Turn(speaker=spk, text=m.group(2).strip(), seg_id=f"t{i}"))
        elif turns:
            turns[-1].text += " " + line
    return turns


# ---------------------------------------------------------------- ACI-Bench
def load_aci_bench(root: str | Path | None = None) -> list[Encounter]:
    root = Path(root or p("data/raw/aci-bench")) / "data" / "challenge_data"
    out, seen = [], set()
    for name in ACI_FILES:
        df = pd.read_csv(root / f"{name}.csv")
        meta = pd.read_csv(root / f"{name}_metadata.csv") if (root / f"{name}_metadata.csv").exists() else None
        meta_by_id = {r["encounter_id"]: r for _, r in meta.iterrows()} if meta is not None else {}
        for _, r in df.iterrows():
            eid = str(r["encounter_id"])
            if eid in seen:
                continue
            seen.add(eid)
            m = meta_by_id.get(eid)
            out.append(Encounter(
                eid=eid, dataset="aci-bench", turns=parse_bracket_dialogue(r["dialogue"]),
                reference_note=str(r["note"]),
                meta={"source_file": name, "subset": r.get("dataset"),
                      "cc": None if m is None else m.get("cc")}))
    return out


def load_aci_asr_pairs(root: str | Path | None = None) -> list[tuple[str, str, str]]:
    """(id, asr_dialogue, human_corrected_dialogue) for every conversation that has
    both a raw ASR transcript and a corrected / human transcript in ACI-Bench's
    src_experiment_data. These are REAL ASR errors on medical speech."""
    root = Path(root or p("data/raw/aci-bench")) / "data" / "src_experiment_data"
    pairs = []
    for split in ["train", "valid", "test1", "test2", "test3"]:
        for asr_name, ref_name in [(f"{split}_aci_asr", f"{split}_aci_asrcorr"),
                                   (f"{split}_virtscribe_asr", f"{split}_virtscribe_humantrans")]:
            fa, fr = root / f"{asr_name}.csv", root / f"{ref_name}.csv"
            if not (fa.exists() and fr.exists()):
                continue
            a, r = pd.read_csv(fa), pd.read_csv(fr)
            ref_by_id = dict(zip(r["id"], r["dialogue"]))
            for _, row in a.iterrows():
                if row["id"] in ref_by_id:
                    pairs.append((str(row["id"]), str(row["dialogue"]), str(ref_by_id[row["id"]])))
    return pairs


# ---------------------------------------------------------------- MEDEC
def load_medec(split: str, root: str | Path | None = None) -> pd.DataFrame:
    root = Path(root or p("data/raw/medec/MEDEC-MS"))
    fname = {"train": "MEDEC-Full-TrainingSet-with-ErrorType.csv",
             "dev": "MEDEC-MS-ValidationSet-with-GroundTruth-and-ErrorType.csv",
             "test": "MEDEC-MS-TestSet-with-GroundTruth-and-ErrorType.csv"}[split]
    df = pd.read_csv(root / fname)
    df = df[df["Text ID"].notna() & df["Error Flag"].notna()].copy()
    df["Error Flag"] = df["Error Flag"].astype(float).astype(int)
    return df.reset_index(drop=True)


def medec_sentences(sentences_field: str) -> dict[int, str]:
    """MEDEC 'Sentences' column -> {sentence_id: text}."""
    out = {}
    for line in str(sentences_field).replace("\r", "").split("\n"):
        m = re.match(r"^\s*(\d+)\s+(.*)$", line)
        if m:
            out[int(m.group(1))] = m.group(2).strip()
    return out


# ---------------------------------------------------------------- PriMock57
def _read_textgrid(path: Path) -> list[tuple[float, float, str]]:
    txt = path.read_text(encoding="utf-8", errors="replace")
    ivs = re.findall(r"xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = \"(.*?)\"\s*\n", txt, re.S)
    return [(float(a), float(b), t.strip()) for a, b, t in ivs if t.strip()]


def _clean_primock(t: str) -> str:
    t = re.sub(r"<[^>]+>", " ", t)       # <UNIN/>, <INAUDIBLE/> tags
    t = re.sub(r"\[[^\]]*\]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def load_primock57(ids: list[str] | None = None, root: str | Path | None = None) -> list[Encounter]:
    root = Path(root or p("data/raw/primock57"))
    notes = sorted((root / "notes").glob("day*_consultation*.json"))
    out = []
    for nf in notes:
        cid = nf.stem
        if ids and cid not in ids:
            continue
        note = json.loads(nf.read_text(encoding="utf-8"))
        turns = []
        for spk in ["doctor", "patient"]:
            tg = root / "transcripts" / f"{cid}_{spk}.TextGrid"
            if tg.exists():
                for a, b, t in _read_textgrid(tg):
                    t = _clean_primock(t)
                    if t:
                        turns.append(Turn(speaker=spk, text=t, start=a, end=b))
        turns.sort(key=lambda t: t.start)
        for i, t in enumerate(turns):
            t.seg_id = f"s{i}"
        audio = {s: root / "audio" / f"{cid}_{s}.wav" for s in ["doctor", "patient"]}
        out.append(Encounter(eid=cid, dataset="primock57", turns=turns,
                             reference_note=note.get("note", ""),
                             audio_path=str(audio["doctor"]) if audio["doctor"].exists() else None,
                             meta={"audio_channels": {k: str(v) for k, v in audio.items() if v.exists()},
                                   "presenting_complaint": note.get("presenting_complaint")}))
    return out


# ---------------------------------------------------------------- DISPLACE-M
def load_displace_m(root: str | Path | None = None) -> list[Encounter]:
    """DISPLACE-M adapter. NOT TESTED: the data is not available yet.

    Written against the public challenge description: single-channel 16 kHz
    WAV per recording, speaker-segment annotation (likely RTTM for speaker
    turns), Devanagari transcripts, and clinician summaries for a subset.
    The exact file layout must be checked when the data arrives; edit
    _find_files() and _read_transcript() below to match it.
    """
    root = Path(root or p("data/raw/displace-m"))
    if not root.exists():
        raise FileNotFoundError(
            f"{root} not found. DISPLACE-M is restricted: request access from the organisers "
            "(see docs/DISPLACE_ACCESS_REQUEST.md) and unpack it there.")
    out = []
    for wav in sorted(root.rglob("*.wav")):
        rid = wav.stem
        turns = _read_displace_transcript(root, rid)
        summary = _read_displace_summary(root, rid)
        out.append(Encounter(eid=rid, dataset="displace-m", turns=turns, reference_note=summary,
                             audio_path=str(wav), meta={}))
    return out


def split_displace(encs: list[Encounter]) -> tuple[list[Encounter], list[Encounter]]:
    """(test, dev_pool). Test = recordings WITH a clinician summary (the brief's ~15 h working set).
    Dev pool = recordings without one. Use the dev pool, never the test set, to learn the WER
    word map (prep/normalize.build_lexicon_from_pairs) and to mine our own speech models'
    confusions (planting/asr_confusions.mine_pairs) - otherwise the test set leaks into the method."""
    test = [e for e in encs if (e.reference_note or "").strip()]
    dev = [e for e in encs if not (e.reference_note or "").strip()]
    return test, dev


def _read_displace_transcript(root: Path, rid: str) -> list[Turn]:
    # Placeholder logic: look for a same-named transcript with "start end speaker text"
    # lines or JSON. Adjust once the real format is known.
    for ext in (".json", ".txt", ".tsv"):
        cand = list(root.rglob(rid + ext))
        if cand:
            f = cand[0]
            if ext == ".json":
                rows = json.loads(f.read_text(encoding="utf-8"))
                return [Turn(speaker=str(r.get("speaker")), text=r.get("text", ""), start=r.get("start"),
                             end=r.get("end"), seg_id=str(r.get("id", i))) for i, r in enumerate(rows)]
            turns = []
            for i, line in enumerate(f.read_text(encoding="utf-8").splitlines()):
                parts = line.split("\t") if "\t" in line else line.split(maxsplit=3)
                if len(parts) >= 4:
                    s, e, spk, txt = parts[:4]
                    turns.append(Turn(speaker=spk, text=txt, start=float(s), end=float(e), seg_id=f"s{i}"))
            return turns
    return []


def _read_displace_summary(root: Path, rid: str) -> str | None:
    for f in root.rglob(f"{rid}*summary*"):
        return f.read_text(encoding="utf-8")
    return None
