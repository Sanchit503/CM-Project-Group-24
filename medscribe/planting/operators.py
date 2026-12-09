"""Error-planting operators.

Each operator takes one correct note sentence and, if it applies, returns a
changed version with a known label. They are grouped into FAMILIES so the
grader can be tested on families it never saw in training (leave-one-family-
out, see train/evaluate.py). That test is how we measure the "too narrow"
risk instead of guessing.

families
  polarity     yes/no flips, normal/abnormal flips, start/stop reversals
  numeric      dose, unit, frequency, route, duration, vitals, age, left/right
  entity       drug swaps (random, sound-alike, real ASR confusions), diagnosis,
               symptom and body-site swaps
  attribution  who it is about: relative <-> patient, advised <-> already taking
  temporal     past <-> current, suspected <-> confirmed
  insertion    invented medicine / diagnosis / finding / advice / chit-chat
  omission     whole sentence or one list item left out
  wording      vaguer wording, dropped non-medical detail      (minor)
  none         meaning-preserving rewrites and unchanged text  (no error)
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

import jellyfish

from medscribe import lexicons as L
from medscribe.text import categories_of, phrase_regex, severity_rules

STATED, MISSING = "stated", "missing"   # what the Compare step would see


@dataclass
class Plant:
    operator: str
    family: str
    kind: str              # stated: the note says `claim`;  missing: the note leaves out `claim`
    claim: str             # text shown to the grader
    original: str          # the correct sentence
    new_sentence: str | None   # sentence as it now appears in the note (None if deleted)
    old_span: str = ""
    new_span: str = ""
    label: str = ""
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
_CLINICAL = None
_DIAG = None


def _clinical_regex() -> re.Pattern:
    global _CLINICAL
    if _CLINICAL is None:
        cats = severity_rules()["categories"]
        words = (L.clinical_words() + cats["danger_sign"] + cats["symptom"] + cats["diagnosis"]
                 + cats["test_or_vital"] + cats["allergy"] + ["problems", "issues", "loss", "changes", "concerns"])
        _CLINICAL = phrase_regex(words)
    return _CLINICAL


def _diagnosis_regex() -> re.Pattern:
    global _DIAG
    if _DIAG is None:
        _DIAG = phrase_regex(L.disease_names() + severity_rules()["categories"]["diagnosis"]
                             + ["fracture", "sprain", "infection", "tear", "strain", "cancer", "tumor", "disease"])
    return _DIAG


def clinical_after(text: str, pos: int, window_words: int = 7) -> bool:
    """Is there a clinical word within the next few words after `pos`?"""
    tail = " ".join(text[pos:].split()[:window_words + 1])
    return bool(_clinical_regex().search(tail))


def _matches(pattern: str, text: str) -> list[re.Match]:
    return list(re.finditer(pattern, text, flags=re.I))


def _replace(text: str, m: re.Match, new: str) -> str:
    return text[:m.start()] + new + text[m.end():]


def _keep_case(old: str, new: str) -> str:
    if old[:1].isupper() and new:
        return new[0].upper() + new[1:]
    return new


def _rule_subst(sent: str, rules: list[tuple[str, str]], rng: random.Random, need_clinical=True, after_re=None):
    cands = []
    for pat, rep in rules:
        for m in _matches(pat, sent):
            if need_clinical and not clinical_after(sent, m.start()):
                continue
            if after_re is not None and not after_re.search(" ".join(sent[m.end():].split()[:4])):
                continue
            cands.append((m, rep))
    if not cands:
        return None
    m, rep = rng.choice(cands)
    if "PRON_SUBJ" in rep:
        rep = rep.replace("PRON_SUBJ", L.PRON_SUBJ.get(m.group(1).lower(), "the patient"))
        new_span = _keep_case(m.group(0), rep)
    else:
        new_span = _keep_case(m.group(0), m.expand(rep) if "\\" in rep else rep)
    new = re.sub(r"\s{2,}", " ", _replace(sent, m, new_span)).strip()
    return (new, m.group(0), new_span) if new != sent else None


def _lex_subst(sent: str, words: list[str], pick_other, rng: random.Random):
    reg = phrase_regex(words)
    ms = list(reg.finditer(sent))
    if not ms:
        return None
    m = rng.choice(ms)
    old = m.group(0)
    new_word = pick_other(old.lower())
    if not new_word or new_word.lower() == old.lower():
        return None
    new_word = _keep_case(old, new_word)
    return _replace(sent, m, new_word), old, new_word


# ---------------------------------------------------------------------------
# polarity
# ---------------------------------------------------------------------------
def negation_flip(s, ctx, rng):
    return _rule_subst(s, L.NEGATION_FLIPS, rng)


def result_flip(s, ctx, rng):
    return _rule_subst(s, L.RESULT_FLIPS, rng, need_clinical=False) if re.search(
        r"\b(exam|test|result|x-?ray|scan|lab|level|ultrasound|mri|ct|ekg|ecg|blood|urine|pressure|sugar|a1c|"
        r"lungs?|heart|abdomen|reflex|sensation|strength|range of motion|vision|hemoglobin)\b", s, re.I) else None


def action_reversal(s, ctx, rng):
    return _rule_subst(s, L.ACTION_FLIPS, rng, need_clinical=False) if re.search(
        phrase_regex(L.drug_names() + ["medication", "medicine", "dose", "tablet", "therapy", "treatment"]),
        s) else None


# ---------------------------------------------------------------------------
# numeric
# ---------------------------------------------------------------------------
_DOSE_RE = r"(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|units|milligrams|micrograms|iu)\b"


def _confuse_number(num: str, rng: random.Random) -> str:
    if num in L.NUMBER_CONFUSIONS and rng.random() < 0.6:
        return L.NUMBER_CONFUSIONS[num]
    x = float(num)
    choice = rng.choice([10, 0.1, 2, 0.5])
    y = x * choice
    if y <= 0:
        y = x + 1
    return str(int(y)) if float(y).is_integer() else f"{y:g}"


def dose_change(s, ctx, rng):
    ms = _matches(_DOSE_RE, s)
    if not ms:
        return None
    m = rng.choice(ms)
    new_num = _confuse_number(m.group(1), rng)
    new_span = f"{new_num} {m.group(2)}" if " " in m.group(0) else f"{new_num}{m.group(2)}"
    return _replace(s, m, new_span), m.group(0), new_span


def unit_swap(s, ctx, rng):
    ms = _matches(_DOSE_RE, s)
    if not ms:
        return None
    m = rng.choice(ms)
    unit = m.group(2).lower()
    new_unit = rng.choice(L.UNIT_SWAPS.get(unit, ["mg"]))
    if new_unit == unit:
        return None
    new_span = m.group(0)[: m.start(2) - m.start()] + new_unit
    return _replace(s, m, new_span), m.group(0), new_span


def frequency_change(s, ctx, rng):
    return _lex_subst(s, list(L.FREQ_SWAPS), lambda w: rng.choice(L.FREQ_SWAPS.get(w, [None])), rng)


def route_swap(s, ctx, rng):
    return _lex_subst(s, list(L.ROUTES), lambda w: rng.choice(L.ROUTES.get(w, [None])), rng)


_NUMWORD = "|".join(L.NUMBER_WORDS)
_DUR_RE = rf"\b(\d+|{_NUMWORD}|a|an|a couple of|a few)\s+(minute|hour|day|week|month|year)(s?)\b"


def duration_change(s, ctx, rng):
    ms = [m for m in _matches(_DUR_RE, s) if not re.search(r"year[- ]old", s[m.start():m.end() + 5], re.I)]
    if not ms:
        return None
    m = rng.choice(ms)
    unit = m.group(2).lower()
    if rng.random() < 0.6:
        others = [u for u in L.TIME_UNITS if u != unit and abs(L.TIME_UNITS.index(u) - L.TIME_UNITS.index(unit)) == 1]
        new_unit = rng.choice(others)
        plural = m.group(3) or ("s" if m.group(1).lower() not in ("a", "an", "one") else "")
        new_span = f"{m.group(1)} {new_unit}{plural}"
    else:
        num = L.NUMBER_WORDS.get(m.group(1).lower(), m.group(1))
        if not num.isdigit():
            return None
        new_num = _confuse_number(num, rng)
        new_span = f"{new_num} {unit}{'s' if new_num != '1' else ''}"
    return _replace(s, m, new_span), m.group(0), new_span


_VITAL_RES = [
    r"(?:blood pressure|bp)\D{0,20}(\d{2,3})\s*/\s*(\d{2,3})",
    r"(?:heart rate|pulse|hr)\D{0,15}(\d{2,3})",
    r"(?:temperature|temp)\D{0,15}(\d{2,3}(?:\.\d)?)",
    r"(?:oxygen saturation|o2 sat\w*|saturation|spo2)\D{0,15}(\d{2,3})",
    r"(?:a1c|hemoglobin a1c|hba1c)\D{0,15}(\d{1,2}(?:\.\d)?)",
    r"(?:glucose|blood sugar|sugar)\D{0,15}(\d{2,3})",
    r"(?:hemoglobin|haemoglobin|hb)\D{0,10}(\d{1,2}(?:\.\d)?)",
    r"(?:respiratory rate|weight|bmi|cholesterol|ldl|creatinine|potassium|sodium)\D{0,15}(\d{1,3}(?:\.\d+)?)",
]


def vital_change(s, ctx, rng):
    for pat in rng.sample(_VITAL_RES, len(_VITAL_RES)):
        ms = _matches(pat, s)
        if ms:
            m = rng.choice(ms)
            g = rng.randrange(1, (m.lastindex or 1) + 1)
            val = float(m.group(g))
            factor = rng.choice([0.7, 0.75, 1.3, 1.4])
            new_val = val * factor
            new = f"{new_val:.1f}" if "." in m.group(g) else str(int(round(new_val)))
            if new == m.group(g):
                return None
            span = m.group(0)
            rel_s, rel_e = m.start(g) - m.start(), m.end(g) - m.start()
            new_span = span[:rel_s] + new + span[rel_e:]
            return _replace(s, m, new_span), span, new_span
    return None


def age_or_gestation_change(s, ctx, rng):
    for pat in [r"\b(\d{1,3})[- ]year[- ]old\b", r"\b(\d{1,2})\s+weeks?\s+(?:pregnant|gestation|of pregnancy)\b",
                r"\bage(?:d)?\s+(\d{1,3})\b"]:
        ms = _matches(pat, s)
        if ms:
            m = rng.choice(ms)
            num = m.group(1)
            new_num = num[::-1] if len(num) == 2 and num[0] != num[1] and rng.random() < 0.5 else str(
                max(1, int(num) + rng.choice([-15, -10, 10, 15])))
            span = m.group(0)
            new_span = span.replace(num, new_num, 1)
            return _replace(s, m, new_span), span, new_span
    return None


def laterality_swap(s, ctx, rng):
    pairs = {a: b for a, b in L.LATERALITY} | {b: a for a, b in L.LATERALITY}
    if not re.search(phrase_regex(L.BODY_SITES + ["side", "extremity", "lung", "kidney", "breast"]), s):
        return None
    return _lex_subst(s, list(pairs), lambda w: pairs.get(w), rng)


# ---------------------------------------------------------------------------
# entity substitution
# ---------------------------------------------------------------------------
def _other_class_drug(d: str, rng: random.Random) -> str | None:
    cls = L.drug_class(d)
    pool = [x for c, ds in L.DRUG_CLASSES.items() if c != cls for x in ds]
    return rng.choice(pool)


def soundalike(d: str, rng: random.Random, pool: list[str] | None = None) -> str | None:
    """A drug that sounds / looks like `d`: known confusion pairs first, then the
    closest names by spelling + sound (Jaro-Winkler + metaphone)."""
    d = d.lower()
    pairs = [b for a, b in L.SOUNDALIKE_PAIRS if a == d] + [a for a, b in L.SOUNDALIKE_PAIRS if b == d]
    if pairs:
        return rng.choice(pairs)
    pool = pool or L.drug_names()
    scored = []
    mp = jellyfish.metaphone(d)
    for x in pool:
        if x == d or " " in x or abs(len(x) - len(d)) > 3 or x[0] != d[0]:
            continue
        sim = jellyfish.jaro_winkler_similarity(d, x)
        if jellyfish.metaphone(x)[:3] == mp[:3]:
            sim += 0.05
        scored.append((sim, x))
    scored.sort(reverse=True)
    best = [x for sim, x in scored[:3] if sim >= 0.80]
    return rng.choice(best) if best else None


def drug_swap_random(s, ctx, rng):
    return _lex_subst(s, L.drug_names(), lambda w: _other_class_drug(w, rng), rng)


def drug_swap_soundalike(s, ctx, rng):
    return _lex_subst(s, L.drug_names(), lambda w: soundalike(w, rng), rng)


def diagnosis_swap(s, ctx, rng):
    return _lex_subst(s, L.DIAGNOSES, lambda w: rng.choice([x for x in L.DIAGNOSES if x != w]), rng)


def symptom_swap(s, ctx, rng):
    return _lex_subst(s, L.SYMPTOMS, lambda w: rng.choice([x for x in L.SYMPTOMS if x != w]), rng)


def body_site_swap(s, ctx, rng):
    return _lex_subst(s, L.BODY_SITES, lambda w: rng.choice([x for x in L.BODY_SITES if x != w]), rng)


def _asr_confusion(s, ctx, rng, medical: bool):
    table = ctx.get("asr_confusions") or {}
    cands = []
    for ref, entries in table.items():
        if bool(entries["medical"]) != medical:
            continue
        for m in re.finditer(rf"(?<![\w-]){re.escape(ref)}(?![\w-])", s, re.I):
            cands.append((m, entries))
    if not cands:
        return None
    m, entries = rng.choice(cands)
    hyps, weights = zip(*entries["hyps"].items())
    hyp = rng.choices(hyps, weights=weights)[0]
    hyp = _keep_case(m.group(0), hyp)
    return _replace(s, m, hyp), m.group(0), hyp


def asr_word_confusion(s, ctx, rng):
    return _asr_confusion(s, ctx, rng, medical=False)


def asr_medical_confusion(s, ctx, rng):
    return _asr_confusion(s, ctx, rng, medical=True)


# ---------------------------------------------------------------------------
# attribution
# ---------------------------------------------------------------------------
_REL = "|".join(sorted(L.RELATIVES, key=len, reverse=True))


def family_to_patient(s, ctx, rng):
    if re.search(r"\b(no|denies|negative)\b[^.]{0,25}\bfamily history\b|\bfamily history\b[^.]{0,15}\b(negative|unremarkable|none|noncontributory)\b", s, re.I):
        return None    # "no family history of X" -> "no history of X" is not a harmful change
    rules = [
        (rf"\b(?:her|his|their|the patient's|patient's)\s+(?:{_REL})\s+(has|had|have|was diagnosed with|is diagnosed with|suffers from|passed away from|died of)\b",
         "the patient \\1"),
        (r"\bfamily history (?:is significant |remarkable )?(?:for|of)\b", "history of"),
        (r"\bfamily history positive for\b", "patient has"),
        (rf"\b(?:{_REL})\s+(?:with|who has|who had)\b", "patient with"),
    ]
    out = _rule_subst(s, rules, rng, need_clinical=False)
    if out and re.search(rf"\b(in|of) (?:her|his|their|the patient's) (?:{_REL})\b", out[0], re.I):
        return None    # "history of melanoma in her mother" still says who - not an attribution error
    if out:
        new, old, new_span = out
        new_span = re.sub(r"\bpassed away from|died of\b", "has", new_span)
        new = new.replace(out[2], new_span) if new_span != out[2] else new
        return new, old, new_span
    return None


def patient_to_family(s, ctx, rng):
    rel = rng.choice(["mother", "father", "sister", "brother"])
    rules = []
    for subj, poss in (("the patient", "the patient's"), ("(?<!the )patient", "the patient's"), ("she", "her"),
                       ("he", "his")):
        rules.append((rf"\b{subj}\s+(has|had|was diagnosed with|is diagnosed with)\b", f"{poss} {rel} \\1"))
    return _rule_subst(s, rules, rng, after_re=_diagnosis_regex())


def plan_to_current(s, ctx, rng):
    return _rule_subst(s, L.PLAN_TO_CURRENT, rng, need_clinical=False)


def current_to_plan(s, ctx, rng):
    return _rule_subst(s, L.CURRENT_TO_PLAN, rng)


# ---------------------------------------------------------------------------
# temporal / certainty
# ---------------------------------------------------------------------------
def past_to_current(s, ctx, rng):
    return _rule_subst(s, L.PAST_TO_CURRENT, rng)


def certainty_up(s, ctx, rng):
    return _rule_subst(s, L.CERTAINTY_UP, rng, need_clinical=False, after_re=_diagnosis_regex())


def certainty_down(s, ctx, rng):
    return _rule_subst(s, L.CERTAINTY_DOWN, rng, need_clinical=False, after_re=_diagnosis_regex())


# ---------------------------------------------------------------------------
# wording (minor) and no-error rewrites (none)
# ---------------------------------------------------------------------------
def make_vague(s, ctx, rng):
    return _rule_subst(s, L.VAGUE, rng, need_clinical=False)


def drop_nonmedical_detail(s, ctx, rng):
    pats = [r",\s*who (?:works|lives|is (?:a|an)|enjoys|recently)[^,.;]*(?=[,.;])",
            r"\s+(?:who|and) (?:works|lives) (?:as|at|in|with)[^,.;]*",
            r",\s*(?:a|an) (?:\w+ ){0,2}(?:teacher|farmer|accountant|engineer|student|driver|nurse|retiree)\b"]
    for pat in pats:
        ms = _matches(pat, s)
        if ms:
            m = rng.choice(ms)
            if _clinical_regex().search(m.group(0)):
                continue
            return re.sub(r"\s{2,}", " ", _replace(s, m, "")).strip(), m.group(0), ""
    return None


def paraphrase(s, ctx, rng):
    return _lex_subst(s, list(L.SYNONYMS), lambda w: L.SYNONYMS.get(w), rng)


def abbreviation(s, ctx, rng):
    keys = list(L.ABBREVIATIONS)
    reg = re.compile(r"(?<![\w-])(" + "|".join(re.escape(k) for k in sorted(keys, key=len, reverse=True)) + r")(?![\w-])")
    ms = list(reg.finditer(s))
    if not ms:
        return None
    m = rng.choice(ms)
    return _replace(s, m, L.ABBREVIATIONS[m.group(0)]), m.group(0), L.ABBREVIATIONS[m.group(0)]


def number_format(s, ctx, rng):
    inv = {v: k for k, v in L.NUMBER_WORDS.items()}
    ms = [m for m in re.finditer(r"\b(\d{1,3})\b", s) if m.group(1) in inv] + list(
        re.finditer(rf"\b({_NUMWORD})\b", s, re.I))
    if not ms:
        return None
    m = rng.choice(ms)
    w = m.group(1)
    new = inv.get(w) or L.NUMBER_WORDS.get(w.lower())
    return (_replace(s, m, new), w, new) if new else None


def negation_paraphrase(s, ctx, rng):
    return _rule_subst(s, L.NEGATION_PARAPHRASES, rng)


def unchanged(s, ctx, rng):
    return s, "", ""


# ---------------------------------------------------------------------------
# registry: operator -> (family, kind, function)
# Insertion and omission act on the whole note, so build_dataset handles them.
# ---------------------------------------------------------------------------
SENTENCE_OPS = {
    "negation_flip": ("polarity", negation_flip),
    "result_flip": ("polarity", result_flip),
    "action_reversal": ("polarity", action_reversal),
    "dose_change": ("numeric", dose_change),
    "unit_swap": ("numeric", unit_swap),
    "frequency_change": ("numeric", frequency_change),
    "route_swap": ("numeric", route_swap),
    "duration_change": ("numeric", duration_change),
    "vital_change": ("numeric", vital_change),
    "age_or_gestation_change": ("numeric", age_or_gestation_change),
    "laterality_swap": ("numeric", laterality_swap),
    "drug_swap_random": ("entity", drug_swap_random),
    "drug_swap_soundalike": ("entity", drug_swap_soundalike),
    "diagnosis_swap": ("entity", diagnosis_swap),
    "symptom_swap": ("entity", symptom_swap),
    "body_site_swap": ("entity", body_site_swap),
    "asr_word_confusion": ("entity", asr_word_confusion),
    "asr_medical_confusion": ("entity", asr_medical_confusion),
    "family_to_patient": ("attribution", family_to_patient),
    "patient_to_family": ("attribution", patient_to_family),
    "plan_to_current": ("attribution", plan_to_current),
    "current_to_plan": ("attribution", current_to_plan),
    "past_to_current": ("temporal", past_to_current),
    "certainty_up": ("temporal", certainty_up),
    "certainty_down": ("temporal", certainty_down),
    "make_vague": ("wording", make_vague),
    "drop_nonmedical_detail": ("wording", drop_nonmedical_detail),
    "paraphrase": ("none", paraphrase),
    "abbreviation": ("none", abbreviation),
    "number_format": ("none", number_format),
    "negation_paraphrase": ("none", negation_paraphrase),
    "unchanged": ("none", unchanged),
}
NOTE_OPS = {
    "insert_medication": "insertion", "insert_diagnosis": "insertion", "insert_finding": "insertion",
    "insert_advice": "insertion", "insert_nonmedical": "insertion",
    "omit_sentence": "omission", "omit_list_item": "omission",
}
FAMILIES = sorted({f for f, _ in SENTENCE_OPS.values()} | set(NOTE_OPS.values()))
# Ops whose change leaves the note *missing* something rather than *stating* something wrong.
MISSING_KIND_OPS = {"drop_nonmedical_detail", "omit_sentence", "omit_list_item"}


# ---------------------------------------------------------------------------
# labelling
# ---------------------------------------------------------------------------
def label_for(op: str, original: str, old_span: str, new_span: str, claim: str) -> str:
    rules = severity_rules()
    base = rules["operator_severity"][op]
    if base == "none":
        return "none"
    if base == "by_content":
        span_text = old_span or original
        cats = categories_of(span_text)
        if op == "omit_sentence":
            cats = categories_of(original)
        for cat, sev in rules["content_severity_for_omission"].items():
            if cat in cats:
                return sev
        return "minor"
    escalate = set(rules["escalate_to_critical_if_mentions"])
    span_text = f"{old_span} {new_span}".strip()
    span_cats = set(categories_of(span_text)) if span_text else set()
    if base == "by_span":
        if re.fullmatch(r"(left|right|upper|lower|bilateral)( \w+)?", old_span.lower()) or \
                re.fullmatch(r"(left|right|upper|lower)( \w+)?", new_span.lower()):
            return rules["span_severity"]["laterality"]
        for cat, sev in rules["span_severity"].items():
            if cat in span_cats:
                return sev
        return "minor"
    label = base
    if label != "critical" and span_cats & escalate:
        label = "critical"
    if op == "vital_change" and re.search(r"pregnan|gestation|antenatal|\bweeks\b", original, re.I):
        label = "critical"
    nonmed = rules["downgrade_to_minor_if_only"]
    if op not in ("asr_word_confusion", "make_vague", "drop_nonmedical_detail") and \
            categories_of(original) == [nonmed] and categories_of(claim) == [nonmed]:
        label = "minor"
    return label
