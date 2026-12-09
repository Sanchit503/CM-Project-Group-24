"""Build the grader's training data by planting known errors into correct notes.

For each ACI-Bench conversation we take its correct note, change one sentence
(or delete one, or insert one from another conversation), and record the
label. Evidence for each example is retrieved from the conversation's
question-answer units with the same retriever the judge uses.

MEDEC-MS adds doctor-made errors: each error text gives one "critical"
example (the wrong sentence) and one "none" example (the corrected sentence),
both judged against the rest of the same text.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict

from tqdm import tqdm

from medscribe import lexicons as L
from medscribe.config import load_config, p
from medscribe.data.loaders import load_aci_bench, load_medec, medec_sentences
from medscribe.judge.evidence import Retriever
from medscribe.planting import operators as O
from medscribe.planting.asr_confusions import load_table
from medscribe.prep.qa_units import build_qa_units
from medscribe.text import categories_of, phrase_regex, severity_rules, split_note

INSERT_OPS = {
    "insert_medication": {"medication"},
    "insert_diagnosis": {"diagnosis"},
    "insert_finding": {"symptom", "test_or_vital", "danger_sign"},
    "insert_advice": {"advice", "follow_up", "referral"},
}
_KEY_TERMS = None
# v1 of the training data used 2; v2 uses 5 (the v1 grader got only 53% of unchanged sentences right)
UNCHANGED_PER_NOTE = 5


def _key_terms_regex():
    global _KEY_TERMS
    if _KEY_TERMS is None:
        _KEY_TERMS = phrase_regex(L.drug_names() + L.DIAGNOSES + L.SYMPTOMS + L.BODY_SITES)
    return _KEY_TERMS


def split_encounters(ids: list[str], cfg: dict, rng: random.Random) -> dict[str, str]:
    ids = sorted(ids)
    rng.shuffle(ids)
    n = len(ids)
    n_test = round(cfg["planting"]["split"]["test"] * n)
    n_dev = round(cfg["planting"]["split"]["dev"] * n)
    out = {}
    for i, eid in enumerate(ids):
        out[eid] = "test" if i < n_test else ("dev" if i < n_test + n_dev else "train")
    return out


def omit_list_item(sentence: str, rng: random.Random):
    m = re.search(r"((?:[^,;:.]{1,40}, ){1,8}[^,;:.]{1,40}?,? (?:and|or) [^,;:.]{1,40}?)(?=[.;]|$)", sentence)
    if not m:
        return None
    items = re.split(r",\s*(?:and |or )?|\s+(?:and|or)\s+", m.group(1))
    items = [x for x in items if x.strip()]
    if len(items) < 3:
        return None
    i = rng.randrange(1, len(items))
    removed = items[i]
    keep = items[:i] + items[i + 1:]
    rebuilt = ", ".join(keep[:-1]) + " and " + keep[-1] if len(keep) > 1 else keep[0]
    new = sentence[:m.start()] + rebuilt + sentence[m.end():]
    return new, removed.strip(), ""


_NAME_RE = re.compile(r"\b(Mr|Mrs|Ms|Miss|Dr)\.?\s+[A-Z]|\b[A-Z][a-z]+ [A-Z][a-z]+ is an? \b|\b[A-Z][a-z]+ is an? \d")
_HEADER_PREFIX = re.compile(r"^[A-Z][A-Za-z /]{2,40}:\s*")


def _pools(encs, split_of):
    """Sentences from other notes, by main content, for insertion. Kept per split (no leakage).
    Sentences naming the patient are skipped (a different name would make the insertion trivial)."""
    pools = defaultdict(lambda: defaultdict(list))
    for e in encs:
        for s in split_note(e.reference_note):
            text = _HEADER_PREFIX.sub("", s.text)
            if len(text.split()) < 4 or len(text.split()) > 30 or _NAME_RE.search(text):
                continue
            cats = categories_of(text)
            main = cats[0]
            for op, want in INSERT_OPS.items():
                if main in want and _key_terms_regex().search(text):
                    pools[split_of[e.eid]][op].append((e.eid, text))
            if cats == ["nonmedical"] and not re.search(r"\d", text):
                pools[split_of[e.eid]]["insert_nonmedical"].append((e.eid, text))
    return pools


def _plant_candidates(enc, sents, ctx, rng, pools, split, dialogue_low):
    cands = defaultdict(list)       # op -> list[Plant]
    for s in sents:
        for op, (family, fn) in O.SENTENCE_OPS.items():
            try:
                res = fn(s.text, ctx, rng)
            except Exception:
                res = None
            if not res:
                continue
            new, old_span, new_span = res
            if op != "unchanged" and new.strip() == s.text.strip():
                continue
            if family == "none":
                kind = O.MISSING if rng.random() < 0.3 else O.STATED
            else:
                kind = O.MISSING if op in O.MISSING_KIND_OPS else O.STATED
            claim = s.text if kind == O.MISSING else new
            cands[op].append(O.Plant(op, family, kind, claim, s.text, new, old_span, new_span))
        if len(s.text.split()) >= 4:
            cands["omit_sentence"].append(O.Plant("omit_sentence", "omission", O.MISSING, s.text, s.text, None,
                                                  s.text, ""))
        r = omit_list_item(s.text, rng)
        if r:
            cands["omit_list_item"].append(O.Plant("omit_list_item", "omission", O.MISSING, s.text, s.text, r[0],
                                                   r[1], ""))
    # insertions: sentences from other notes whose key terms never occur in this conversation
    for op in list(INSERT_OPS) + ["insert_nonmedical"]:
        pool = [t for eid, t in pools[split][op] if eid != enc.eid]
        if op == "insert_nonmedical":
            pool = pool + L.NONMEDICAL_FILLERS
        rng.shuffle(pool)
        for t in pool[:30]:
            terms = {m.group(0).lower() for m in _key_terms_regex().finditer(t)}
            if op != "insert_nonmedical" and (not terms or any(term in dialogue_low for term in terms)):
                continue
            cands[op].append(O.Plant(op, "insertion", O.STATED, t, "", t, "", t))
            if len(cands[op]) >= 3:
                break
    return cands


def _label(pl: O.Plant) -> str:
    rules = severity_rules()
    if pl.operator.startswith("insert_"):
        label = rules["operator_severity"][pl.operator]
        cats = set(categories_of(pl.claim))
        if label != "critical" and cats & set(rules["escalate_to_critical_if_mentions"]):
            label = "critical"
        return label
    return O.label_for(pl.operator, pl.original, pl.old_span, pl.new_span, pl.claim)


def _choose(cands: dict, k: int, rng: random.Random) -> list[O.Plant]:
    """Round-robin over operators so no single operator dominates a conversation.
    'omit_sentence' and 'unchanged' are very common, so they are capped."""
    caps = {"omit_sentence": 3, "unchanged": UNCHANGED_PER_NOTE}
    drug_re = phrase_regex(L.drug_names())
    for op in cands:
        rng.shuffle(cands[op])
        if op == "unchanged":       # correct sentences that mention a drug first: "drug name" alone is not an error
            cands[op].sort(key=lambda pl: not bool(drug_re.search(pl.original)))
        cands[op] = cands[op][:caps.get(op, 99)]
    order = list(cands)
    rng.shuffle(order)
    chosen, used_sent = [], Counter()
    while len(chosen) < k and any(cands[o] for o in order):
        for op in order:
            if cands[op] and len(chosen) < k:
                pl = cands[op].pop()
                if used_sent[pl.original] >= 2 and pl.original:
                    continue
                used_sent[pl.original] += 1
                chosen.append(pl)
    return chosen


def build(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    rng = random.Random(cfg["planting"]["seed"])
    encs = load_aci_bench()
    split_of = split_encounters([e.eid for e in encs], cfg, rng)
    ctx = {"asr_confusions": load_table() if cfg["planting"]["use_asr_confusions"] else {}}
    pools = _pools(encs, split_of)
    retr = Retriever(cfg["judge"]["retriever_model"])
    k_ev = cfg["judge"]["top_k_evidence"]
    per_enc = cfg["planting"]["max_per_encounter"]
    target = cfg["planting"]["target_examples"]
    per_enc = min(per_enc, max(5, round(target / len(encs))))

    out = defaultdict(list)
    for enc in tqdm(encs, desc="planting"):
        split = split_of[enc.eid]
        units = build_qa_units(enc.turns, asker="doctor")
        unit_texts = [u.text() for u in units]
        sents = [s for s in split_note(enc.reference_note) if len(s.text.split()) >= 3]
        dialogue_low = enc.transcript().lower()
        cands = _plant_candidates(enc, sents, ctx, rng, pools, split, dialogue_low)
        chosen = _choose(cands, per_enc, rng)
        if not chosen:
            continue
        unit_emb = retr.embed(unit_texts)
        # transcript-style claims for some omissions: the QA unit the sentence came from
        claims = [pl.claim for pl in chosen]
        claim_emb = retr.embed(claims)
        ev_idx, ev_sim = retr.top_k(claim_emb, unit_emb, k_ev)
        all_note = [s.text for s in sents]
        for j, pl in enumerate(chosen):
            note_ctx = None
            if pl.kind == O.MISSING:
                if pl.operator == "omit_sentence" and rng.random() < 0.3 and ev_sim[j] and ev_sim[j][0] > 0.55:
                    pl.extra["claim_style"] = "transcript"
                    pl.claim = unit_texts[ev_idx[j][0]].replace("\n", " | ")
                # what the (changed) note says nearby
                note_now = [t for t in all_note if t != pl.original]
                if pl.new_sentence and pl.new_sentence != pl.original:
                    note_now.append(pl.new_sentence)
                elif pl.family == "none":
                    note_now.append(pl.new_sentence or pl.original)
                if note_now:
                    nemb = retr.embed(note_now)
                    ni, _ = retr.top_k(retr.embed([pl.claim]), nemb, 2)
                    note_ctx = [note_now[i] for i in ni[0]]
            label = _label(pl)
            if label == "none" and not cfg["planting"]["include_none_class"]:
                continue
            out[split].append({
                "id": f"{enc.eid}-{j}", "source": "aci-bench", "encounter": enc.eid, "split": split,
                "operator": pl.operator, "family": pl.family, "kind": pl.kind, "claim": pl.claim,
                "original": pl.original, "old_span": pl.old_span, "new_span": pl.new_span,
                "new_sentence": pl.new_sentence,
                "evidence": [unit_texts[i] for i in ev_idx[j]], "note_context": note_ctx, "label": label,
                "claim_style": pl.extra.get("claim_style", "note"),
            })

    # ---------------- MEDEC
    if cfg["training"]["medec_in_training"]:
        for split in ["train", "dev", "test"]:
            df = load_medec(split)
            for _, r in df[df["Error Flag"] == 1].iterrows():
                sents = medec_sentences(r["Sentences"])
                try:
                    sid = int(float(r["Error Sentence ID"]))
                except (TypeError, ValueError):
                    continue
                context = " ".join(t for i, t in sorted(sents.items()) if i != sid)
                base = {"source": "medec", "encounter": r["Text ID"], "split": split, "family": "medec",
                        "kind": "stated", "evidence": [context], "note_context": None, "original": "",
                        "old_span": "", "new_span": "", "claim_style": "note"}
                out[f"medec_{split}"].append({**base, "id": f"{r['Text ID']}-err", "operator": "medec_error",
                                              "claim": str(r["Error Sentence"]), "label": "critical",
                                              "medec_type": r["Error Type"]})
                if cfg["training"]["medec_correct_as_none"] and isinstance(r["Corrected Sentence"], str):
                    out[f"medec_{split}"].append({**base, "id": f"{r['Text ID']}-cor", "operator": "medec_corrected",
                                                  "claim": r["Corrected Sentence"], "label": "none",
                                                  "medec_type": r["Error Type"]})

    out_dir = p("data/processed/planted")
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, rows in out.items():
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[name] = {"n": len(rows), "labels": dict(Counter(r["label"] for r in rows)),
                       "families": dict(Counter(r["family"] for r in rows))}
    stats["operators_train"] = dict(Counter(r["operator"] for r in out["train"]).most_common())
    stats["split_encounters"] = dict(Counter(split_of.values()))
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return stats
