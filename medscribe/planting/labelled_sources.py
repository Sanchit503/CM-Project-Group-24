"""Grader training / test examples from datasets whose errors were marked by people.

Nothing here is edited by hand: every example is read from the released
files by this script, so `python scripts/02b_build_labelled.py` rebuilds the
same output from the same downloads.

PriMock57 human evaluation (CC BY 4.0)
  285 notes written by 10 note-generation models (+ the consulting doctor's
  own note) for 57 mock consultations. Each note was post-edited by 5
  clinicians, who listed every incorrect statement and every omission and
  marked each one critical ("!") or non-critical ("-").
  -> incorrect statement : kind "stated",  label {major, critical} | {minor, major}
  -> omission            : kind "missing", label {major, critical} | {minor, major}
  -> note line that NO clinician deleted: kind "stated", label none
  The paper's "critical" means "essential clinical importance ... would lead to
  medico-legal liability" (Moramarco et al. 2022, sec. 4): a documentation
  threshold, much lower than ours (critical = could directly harm the patient).
  The clinicians marked about 75% of all items "!". So "!" becomes the partial
  label {major, critical} and "-" the partial label {minor, major}: training
  pushes probability onto either label of the pair, never onto one we picked.
  (Until 28 Nov 2026 "!" was mapped to critical alone; the grader then called
  almost every real finding critical. See docs/DECISIONS.md.)

MedVAL-Bench, open Hugging Face copy (MIT; MIMIC-derived tasks are not in it)
  Model outputs perturbed at one of four risk levels by the authors, then
  physician-assessed: error list (category + quoted text) and a risk grade
  1 no risk / 2 low / 3 moderate / 4 high  ->  none / minor / major / critical.
  The grade is per output. Outputs with exactly one listed error give that
  error the grade; outputs with several errors give each error the partial
  label {minor .. grade}; grade-1 outputs give "none" examples.
"""
from __future__ import annotations

import html
import json
import random
import re
from collections import defaultdict

import pandas as pd
from rapidfuzz import fuzz

from medscribe.config import p
from medscribe.data.loaders import load_aci_bench, load_primock57, parse_bracket_dialogue
from medscribe.judge.evidence import Retriever
from medscribe.prep.qa_units import build_qa_units
from medscribe.text import split_sentences

NON_CRITICAL = ["minor", "major"]      # PriMock "-"
PRIMOCK_CRITICAL = ["major", "critical"]  # PriMock "!" (their threshold is lower than ours, see above)
# How PriMock marks become TRAINING labels (training.primock_train_mapping). Files on disk and every
# evaluation use "overlap": what the two definitions imply on our scale. See docs/DECISIONS.md D1.
PRIMOCK_MAPPINGS = {
    "overlap": {"critical": ["major", "critical"], "non-critical": ["minor", "major"]},
    "binary": {"critical": ["minor", "major", "critical"], "non-critical": ["minor", "major", "critical"]},
    "disjoint": {"critical": ["major", "critical"], "non-critical": ["minor"]},
    "as_given": {"critical": ["critical"], "non-critical": ["minor", "major"]},
}
LEVELS = ["none", "minor", "major", "critical"]
MEDVAL_GRADE = {1: "none", 2: "minor", 3: "major", 4: "critical"}
MEDVAL_MISSING = {"missing claim", "missing comparison", "missing context"}


def primock_id(cid: str) -> str:
    """The human-eval file writes 'day1_consultation010'; transcripts/audio use 'day1_consultation10'."""
    return re.sub(r"consultation0(\d\d)$", r"consultation\1", str(cid))


def _strip_html(s: str) -> str:
    s = re.sub(r"<br\s*/?>|</p>", "\n", str(s))
    s = re.sub(r"<[^>]+>", "", s)
    return html.unescape(s).replace("\xa0", " ")


def _items(cell) -> list[tuple[str, str]]:
    """'! text' -> critical, '- text' -> non-critical."""
    out = []
    for line in str(cell).replace("\r", "").split("\n"):
        line = line.strip()
        if len(line) > 2 and line[0] in "!-":
            out.append(("critical" if line[0] == "!" else "non-critical", line[1:].strip()))
    return out


def _split_ids(ids: list[str], seed: int, frac=(0.7, 0.1, 0.2)) -> dict[str, str]:
    ids = sorted(set(ids))
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_test, n_dev = round(frac[2] * n), round(frac[1] * n)
    return {e: ("test" if i < n_test else "dev" if i < n_test + n_dev else "train") for i, e in enumerate(ids)}


def _record(**kw) -> dict:
    base = {"original": "", "old_span": "", "new_span": "", "new_sentence": None, "note_context": None,
            "claim_style": "note", "label": None, "label_set": None}
    base.update(kw)
    if base["label"] is None and base["label_set"] and len(base["label_set"]) == 1:
        base["label"] = base["label_set"][0]
    return base


# --------------------------------------------------------------------------- PriMock57
def primock_examples(retr: Retriever, k: int, seed: int) -> dict[str, list[dict]]:
    res = pd.read_csv(p("data/raw/primock57/human_eval_data/results.csv"))
    res["Consultation"] = res["Consultation"].map(primock_id)
    encs = {e.eid: e for e in load_primock57()}
    missing = sorted(set(res["Consultation"]) - set(encs))
    if missing:
        raise ValueError(f"PriMock57 consultations with no transcript: {missing}")
    split = _split_ids(list(res["Consultation"].unique()), seed)
    out = defaultdict(list)
    for (cons, model), grp in res.groupby(["Consultation", "Model"]):
        enc = encs.get(cons)
        if enc is None:
            continue
        units = [u.text() for u in build_qa_units(enc.turns, asker="doctor")]
        uemb = retr.embed(units)
        note_lines = [ln.strip() for ln in str(grp["Model Note"].iloc[0]).replace("\r", "").split("\n") if ln.strip()]
        deleted = [_strip_html(d) for pe in grp["Post-edited note"]
                   for d in re.findall(r"<delete[^>]*>(.*?)</delete>", str(pe), re.S)]
        deleted = [d.strip() for d in deleted if len(d.strip()) >= 3]
        rows = []
        for _, r in grp.iterrows():
            for sev, text in _items(r["Incorrect statements"]):
                rows.append(("stated", sev, text, r["Evaluator"], "primock_incorrect"))
            for sev, text in _items(r["Omissions"]):
                rows.append(("missing", sev, text, r["Evaluator"], "primock_omission"))
        for line in note_lines:      # lines no clinician touched -> real "no error" examples
            if len(line.split()) < 2:
                continue
            if any(fuzz.partial_ratio(d.lower(), line.lower()) >= 85 for d in deleted):
                continue
            rows.append(("stated", "none", line, "all", "primock_correct"))
        if not rows:
            continue
        claims = [t for _, _, t, _, _ in rows]
        cemb = retr.embed(claims)
        ev_idx, _ = retr.top_k(cemb, uemb, k)
        nemb = retr.embed(note_lines) if note_lines else None
        n_idx = retr.top_k(cemb, nemb, 2)[0] if note_lines else [[] for _ in rows]
        for j, (kind, sev, text, ev, op) in enumerate(rows):
            lab = {"critical": PRIMOCK_CRITICAL, "non-critical": NON_CRITICAL, "none": ["none"]}[sev]
            out[split[cons]].append(_record(
                id=f"pm-{cons}-{model}-{j}", source="primock57_human", encounter=cons, split=split[cons],
                operator=op, family="real_primock", kind=kind, claim=text,
                evidence=[units[i] for i in ev_idx[j]],
                note_context=[note_lines[i] for i in n_idx[j]] if kind == "missing" else None,
                label_set=lab, evaluator=ev, model=model, primock_severity=sev))
    return out


def _same_item(a: str, b: str) -> bool:
    """Same matching rule as scripts/04b_judge_vs_clinicians.py (judge vs clinicians), so training and
    evaluation agree on what "the same item" means."""
    a, b = a.lower(), b.lower()
    return fuzz.token_set_ratio(a, b) >= 80 or (min(len(a), len(b)) >= 12 and fuzz.partial_ratio(a, b) >= 85)


_STOP = set("no not nil none and or the a an with without has have had for any of in on at to is was are were "
             "pt patient also some very".split())


def _content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9/+-]{2,}", s.lower()) if w not in _STOP}


def _label_match(line: str, item: str, cos: float) -> bool:
    """Stricter than _same_item, for TRAINING labels: the same content words (half or more shared) AND shared
    meaning, or one very strong signal. (_same_item / cosine 0.70 alone matched "No blood in stool." with
    "no blood in vomit": same frame, different finding.)"""
    a, b = _content_words(line), _content_words(item)
    jac = len(a & b) / len(a | b) if a | b else 0.0
    return (jac >= 0.5 and cos >= 0.70) or cos >= 0.85 or fuzz.token_set_ratio(line.lower(), item.lower()) >= 90


def primock_omission_examples(retr: Retriever, k: int, seed: int, neg_ratio: float = 2.0) -> dict[str, list[dict]]:
    """Omission CANDIDATES as the judge meets them, labelled by the clinicians' omission lists (docs/DECISIONS.md D15).

    For every AI note (the doctor's own note is skipped; it is the "clinician summary" here):
    (a) summary lines - every sentence of the consulting doctor's note. Listed as omitted by >= 1 clinician
        -> an omission with their mark (majority of the matching marks); listed by nobody -> "none"
        (the AI note covers it, or the clinicians did not think it worth recording).
    (b) transcript units with clinical content - the unit a clinician's omission item comes from (best
        retrieval match, similarity >= 0.5) -> omission; a unit no item comes from -> "none"
        (at most neg_ratio x the positives of that note, seeded).
    Same split by consultation (and seed) as primock_examples."""
    from medscribe.lexicons import clinical_words
    from medscribe.text import phrase_regex, severity_rules, split_note

    cats = severity_rules()["categories"]
    clinical = phrase_regex(clinical_words() + cats["symptom"] + cats["diagnosis"] + cats["danger_sign"])
    res = pd.read_csv(p("data/raw/primock57/human_eval_data/results.csv"))
    res["Consultation"] = res["Consultation"].map(primock_id)
    encs = {e.eid: e for e in load_primock57()}
    split = _split_ids(list(res["Consultation"].unique()), seed)
    rng = random.Random(seed)
    out = defaultdict(list)
    for (cons, model), grp in res.groupby(["Consultation", "Model"]):
        enc = encs.get(cons)
        if enc is None or model == "doctor" or not enc.reference_note:
            continue
        units = [u.text() for u in build_qa_units(enc.turns, asker="doctor")]
        uemb = retr.embed(units)
        note_sents = [s.text for s in split_note(str(grp["Model Note"].iloc[0]))] or [""]
        nemb = retr.embed(note_sents)
        items = [(sev, t) for _, r in grp.iterrows() for sev, t in _items(r["Omissions"])]
        iemb = retr.embed([t for _, t in items]) if items else None
        recs = []
        # (a) summary lines (split like the judge splits a clinician summary: by line, then sentence)
        summ = [s.text for s in split_note(enc.reference_note) if len(s.text.split()) >= 2]
        if summ:
            semb = retr.embed(summ)
            sim = (semb @ iemb.T).cpu().numpy() if items else None
            ev_idx = retr.top_k(semb, uemb, k)[0]
            n_idx = retr.top_k(semb, nemb, 2)[0]
            for j, s in enumerate(summ):
                # a near-copy of the line in the AI note = covered, whatever a clinician item matched
                if max(fuzz.token_set_ratio(s.lower(), n.lower()) for n in note_sents) >= 90:
                    hits = []
                else:
                    hits = [i for i, (_, t) in enumerate(items) if _label_match(s, t, float(sim[j, i]))] if items else []
                sev = ("none" if not hits else
                       "critical" if sum(items[i][0] == "critical" for i in hits) >= len(hits) / 2 else "non-critical")
                recs.append(("summary", sev, s, [units[i] for i in ev_idx[j]], [note_sents[i] for i in n_idx[j]]))
        # (b) transcript units
        pos: dict[int, list[str]] = {}
        if items:
            top, val = retr.top_k(iemb, uemb, 1)
            for i, (sev, _) in enumerate(items):
                if top[i] and val[i][0] >= 0.5:
                    pos.setdefault(top[i][0], []).append(sev)
        negs = [u for u in range(len(units)) if u not in pos and clinical.search(units[u].lower())]
        rng.shuffle(negs)
        chosen = list(pos) + negs[: int(neg_ratio * max(1, len(pos)))]
        if chosen:
            n_idx_u = retr.top_k(retr.embed([units[u] for u in chosen]), nemb, 2)[0]
            for u, ni in zip(chosen, n_idx_u):
                marks = pos.get(u, [])
                sev = ("none" if not marks else
                       "critical" if sum(m == "critical" for m in marks) >= len(marks) / 2 else "non-critical")
                recs.append(("unit", sev, units[u].replace("\n", " | "), [units[u]], [note_sents[i] for i in ni]))
        for j, (where, sev, claim, ev, ctx) in enumerate(recs):
            lab = {"critical": PRIMOCK_MAPPINGS["overlap"]["critical"], "non-critical": PRIMOCK_MAPPINGS["overlap"]["non-critical"],
                   "none": ["none"]}[sev]
            op = f"primock_{where}_{'omission' if sev != 'none' else 'covered'}"
            out[split[cons]].append(_record(
                id=f"pmo-{cons}-{model}-{j}", source="primock57_human_omission", encounter=cons, split=split[cons],
                operator=op, family="real_primock_omission", kind="missing", claim=claim, evidence=ev,
                note_context=ctx, label_set=lab, evaluator="all", model=model, primock_severity=sev))
    return out


# --------------------------------------------------------------------------- MedVAL-Bench
_ERR_RE =re.compile(r"(?:error\s*\d+\s*:\s*)?([A-Za-z][A-Za-z ]{3,40}?)\s*[-:–]\s*[\"“'](.+?)[\"”']", re.I)


MEDVAL_CATEGORIES = ["fabricated claim", "misleading justification", "detail misidentification", "false comparison",
                     "incorrect recommendation", "missing claim", "missing comparison", "missing context",
                     "overstating intensity", "understating intensity", "other"]
_LINE_RE = re.compile(r"^\s*(?:error\s*\d+\s*:\s*)?([A-Za-z][A-Za-z ]{2,30}?)\s*[-:–]\s*(.{4,})$", re.I)
_TAIL_RE = re.compile(r"\s*(is|was|are|were)\s+(not\s+(mentioned|stated|supported|present)|stated|absent)\b.*$", re.I)


def parse_medval_errors(text: str) -> list[tuple[str, str]]:
    """Physician error list -> [(category, text)]. Quoted spans first; otherwise one error
    per line 'Category: free text' (category matched loosely, the notes have typos)."""
    quoted = [(c.strip().lower(), s.strip()) for c, s in _ERR_RE.findall(str(text)) if len(s.strip()) > 3]
    if quoted:
        return quoted
    out = []
    for line in re.split(r"\n|(?=\berror\s*\d+\s*:)", str(text), flags=re.I):
        m = _LINE_RE.match(line.strip())
        if not m:
            continue
        cat = max(MEDVAL_CATEGORIES, key=lambda c: fuzz.ratio(c, m.group(1).lower()))
        if fuzz.ratio(cat, m.group(1).lower()) < 75:
            continue
        body = _TAIL_RE.sub("", m.group(2)).strip(" .")
        if len(body.split()) >= 2:
            out.append((cat, body))
    if out:
        return out
    # last resort: "Error N: <free text>" with no category name
    for seg in re.findall(r"error\s*\d+\s*:\s*(.+?)(?=error\s*\d+\s*:|$)", str(text), flags=re.I | re.S):
        seg = seg.strip()
        q = re.search(r"[\"“](.+?)[\"”]", seg)
        body = (q.group(1) if q else _TAIL_RE.sub("", seg)).strip(" .")
        cat = "missing claim" if re.search(r"\b(missing|omit|omitted|not include|left out|fails to mention)\b",
                                            seg, re.I) else "other"
        if len(body.split()) >= 2:
            out.append((cat, body[:300]))
    return out


def _units_of(text: str) -> list[str]:
    if re.search(r"^\s*\[(doctor|patient)", str(text), re.I | re.M):
        return [u.text() for u in build_qa_units(parse_bracket_dialogue(text), asker="doctor")]
    sents = split_sentences(str(text))
    return [" ".join(sents[i:i + 3]) for i in range(0, len(sents), 3)] or [str(text)]


def _aci_split_by_dialogue() -> dict[str, str]:
    """dialogue2note inputs come from ACI-Bench: give each the split of its ACI conversation,
    so an ACI test conversation never trains the grader through MedVAL."""
    from medscribe.planting.build_dataset import split_encounters
    from medscribe.config import load_config

    cfg = load_config()
    encs = load_aci_bench()
    split_of = split_encounters([e.eid for e in encs], cfg, random.Random(cfg["planting"]["seed"]))
    return {re.sub(r"\W+", " ", e.transcript().lower())[:400]: split_of[e.eid] for e in encs}


def aci_correct_examples(retr: Retriever, k: int, seed: int) -> dict[str, list[dict]]:
    """Every sentence of the correct ACI-Bench reference notes, UNCHANGED, as a "none" example (kind stated;
    docs/DECISIONS.md D17). Real doctor-written notes as released: nothing planted or edited, so under D12 both
    judges may use them. Evidence is retrieved exactly as judge/compare.check_note retrieves it, and the split is
    ACI-Bench's split by conversation used for the planted data (seed 13)."""
    from medscribe.config import load_config
    from medscribe.judge.compare import strip_prefix
    from medscribe.planting.build_dataset import split_encounters
    from medscribe.prep.qa_units import guess_asker
    from medscribe.text import is_not_discussed, split_note

    cfg = load_config()
    encs = load_aci_bench()
    split_of = split_encounters([e.eid for e in encs], cfg, random.Random(cfg["planting"]["seed"]))
    out = defaultdict(list)
    for e in encs:
        if not e.reference_note:
            continue
        units = [u.text() for u in build_qa_units(e.turns, asker=guess_asker(e.turns))]
        sents = [s.text for s in split_note(e.reference_note) if len(s.text.split()) >= 2 and not is_not_discussed(s.text)]
        if not units or not sents:
            continue
        ev_idx, _ = retr.top_k(retr.embed([strip_prefix(s) for s in sents]), retr.embed(units), k)
        for j, s in enumerate(sents):
            out[split_of[e.eid]].append(_record(
                id=f"acic-{e.eid}-{j}", source="aci_bench_correct_note", encounter=e.eid, split=split_of[e.eid],
                operator="aci_correct", family="real_aci_correct", kind="stated", claim=s,
                evidence=[units[i] for i in ev_idx[j]], label_set=["none"]))
    return out


def medval_examples(retr: Retriever, k: int, seed: int) -> dict[str, list[dict]]:
    df = pd.read_csv(p("data/raw/medval_bench/test.csv"))
    rng = random.Random(seed)
    aci_split = _aci_split_by_dialogue()
    aci_keys = list(aci_split)
    out = defaultdict(list)
    for _, r in df.iterrows():
        grade = int(r["physician_risk_grade"])
        if r["task"] == "dialogue2note":
            key = re.sub(r"\W+", " ", " ".join(t.text for t in parse_bracket_dialogue(r["input"])).lower())[:400]
            best = max(aci_keys, key=lambda a: fuzz.ratio(a[:200], key[:200]))
            split = aci_split[best] if fuzz.ratio(best[:200], key[:200]) >= 60 else "test"
        else:
            u = rng.random()
            split = "test" if u < 0.2 else "dev" if u < 0.3 else "train"
        units = _units_of(r["input"])
        errs = parse_medval_errors(r["physician_error_assessment"])
        rows = []
        if grade == 1 or not errs:
            for s in split_sentences(re.sub(r"[*#]+", "", str(r["output"])))[:3]:
                if len(s.split()) >= 3:
                    rows.append(("stated", ["none"] if grade == 1 else None, s, "medval_correct"))
        else:
            labs = [MEDVAL_GRADE[grade]] if len(errs) == 1 else LEVELS[1: grade]
            for cat, span in errs:
                kind = "missing" if cat in MEDVAL_MISSING else "stated"
                rows.append((kind, labs, span, f"medval_{cat.replace(' ', '_')}"))
        rows = [x for x in rows if x[1]]
        if not rows:
            continue
        uemb = retr.embed(units)
        ev_idx, _ = retr.top_k(retr.embed([t for _, _, t, _ in rows]), uemb, k)
        out_sents = split_sentences(re.sub(r"[*#]+", "", str(r["output"])))
        for j, (kind, labs, text, op) in enumerate(rows):
            ctx = None
            if kind == "missing" and out_sents:
                ni, _ = retr.top_k(retr.embed([text]), retr.embed(out_sents), 2)
                ctx = [out_sents[i] for i in ni[0]]
            out[split].append(_record(
                id=f"mv-{r['task']}-{r['id']}-{j}", source="medval", encounter=f"{r['task']}-{r['id']}",
                split=split, operator=op, family=f"real_medval_{r['task']}", kind=kind, claim=text,
                evidence=[units[i] for i in ev_idx[j]], note_context=ctx, label_set=labs,
                medval_grade=grade, medval_task=r["task"]))
    return out


def build(cfg: dict) -> dict:
    retr = Retriever(cfg["judge"]["retriever_model"])
    k, seed = cfg["judge"]["top_k_evidence"], cfg["planting"]["seed"]
    out_dir = p("data/processed/labelled")
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, fn in (("primock", primock_examples), ("medval", medval_examples),
                     ("primock_omit", primock_omission_examples), ("aci_correct", aci_correct_examples)):
        parts = fn(retr, k, seed)
        for split, rows in parts.items():
            with open(out_dir / f"{name}_{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats[f"{name}_{split}"] = {
                "n": len(rows),
                "labels": dict(pd.Series(["|".join(r["label_set"]) for r in rows]).value_counts()),
                "kinds": dict(pd.Series([r["kind"] for r in rows]).value_counts())}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1, default=int), encoding="utf-8")
    return stats
