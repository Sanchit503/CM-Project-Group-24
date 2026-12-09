"""Judge step 3: Compare.

Direction 1 - is what the note says true?
  For each note sentence: retrieve the top-k transcript QA units, run NLI
  (premise = unit, hypothesis = note sentence).
    entailed      -> supported
    contradicted  -> wrong ("contradicted")
    neither       -> invented ("unsupported")
  Then fact checks that NLI models are known to be weak at: a medicine in the
  note that never appears in the transcript, a dose number that differs, a
  symptom whose present/absent flag differs, a relative's condition given to
  the patient. A fact check can only make a verdict stricter.

Direction 2 - did the note leave something out?
  Each clinician-summary sentence, and each salient transcript fact (medicine,
  symptom, disease, danger sign), is checked against the note. Not covered ->
  "missing".

Every finding is then sent to the grader (grade.py) for a severity label.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import torch
from rapidfuzz import fuzz

from medscribe.judge.evidence import Retriever
from medscribe.lexicons import drug_aliases
from medscribe.judge.extract import Fact
from medscribe.text import is_not_discussed, severity_rules, phrase_regex

NUM_RE = re.compile(r"\d+(?:\.\d+)?")
# "Musculoskeletal: denies muscle pain" -> "denies muscle pain" (headings confuse NLI)
_PREFIX_RE = re.compile(r"^\s*[A-Za-z][A-Za-z /&\-]{2,40}:\s+(?=\S)")
_SENT_RE = re.compile(r"(?<=[.?!])\s+|\n")
# sentences where matching facts is NOT enough to call them supported
_NO_RESCUE_RE = re.compile(
    r"\b(start|started|stop|stopped|continue|continued|discontinue|increase|decrease|will|plan|planned|"
    r"advised|recommend|recommended|prescribe|prescribed|refer|referred|order|ordered|schedule|currently|"
    r"history|had|previously|past|ago|left|right|upper|lower|bilateral|mother|father|sister|brother|son|"
    r"daughter|wife|husband|family|possible|possibly|likely|suspect|suspected|rule out|consistent with)\b", re.I)
_NUM_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
              "eight": "8", "nine": "9", "ten": "10", "twelve": "12", "fifteen": "15", "twenty": "20",
              "thirty": "30", "a couple of": "2", "once": "1", "twice": "2"}


def strip_prefix(s: str) -> str:
    out = _PREFIX_RE.sub("", s, count=1)
    return out if len(out.split()) >= 2 else s


def _numbers(text: str) -> set[str]:
    low = text.lower()
    for w, d in _NUM_WORDS.items():
        low = re.sub(rf"\b{w}\b", d, low)
    return set(NUM_RE.findall(low))


@dataclass
class Finding:
    kind: str                     # contradicted | unsupported | missing
    claim: str
    evidence: list[str]
    note_context: list[str] | None = None
    reason: str = "nli"
    source: str = "note"          # note | summary | transcript
    nli: dict = field(default_factory=dict)
    note_sentence_idx: int | None = None
    label: str | None = None      # filled by the grader
    label_probs: list[float] | None = None

    @property
    def grader_kind(self) -> str:
        return "missing" if self.kind == "missing" else "stated"

    def to_dict(self):
        d = asdict(self)
        d["grader_kind"] = self.grader_kind
        return d


class NLI:
    def __init__(self, model_name: str, device: str | None = None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        lab = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.i_ent, self.i_con, self.i_neu = lab["entailment"], lab["contradiction"], lab["neutral"]
        self._cache: dict = {}       # (premise, hypothesis) -> scores; the same pairs recur a lot

    @torch.no_grad()
    def __call__(self, premises: list[str], hypotheses: list[str], batch_size: int = 32) -> list[dict]:
        keys = list(zip(premises, hypotheses))
        todo = sorted({k for k in keys if k not in self._cache}, key=lambda k: len(k[0]) + len(k[1]))
        for i in range(0, len(todo), batch_size):     # sorted by length -> less padding
            chunk = todo[i:i + batch_size]
            enc = self.tok([a for a, _ in chunk], [b for _, b in chunk], truncation="only_first",
                           max_length=512, padding=True, return_tensors="pt").to(self.device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                pr = self.model(**enc).logits.float().softmax(-1).cpu()
            for k, row in zip(chunk, pr):
                self._cache[k] = {"entail": float(row[self.i_ent]), "contra": float(row[self.i_con]),
                                  "neutral": float(row[self.i_neu])}
        if len(self._cache) > 200_000:
            self._cache.clear()
        return [dict(self._cache[k]) for k in keys]


def _mentions(term: str, text: str, threshold: int = 85) -> bool:
    term = term.lower().strip()
    if not term:
        return False
    text = text.lower()
    if re.search(rf"(?<![a-z]){re.escape(term)}(?![a-z])", text):
        return True
    words = text.split()
    n = max(1, len(term.split()))
    return any(fuzz.ratio(term, " ".join(words[i:i + n])) >= threshold for i in range(len(words)))


class Comparer:
    def __init__(self, cfg: dict):
        j = cfg["judge"]
        self.retr = Retriever(j["retriever_model"])
        self.nli = NLI(j["nli_model"])
        self.k = j["top_k_evidence"]
        self.t_ent, self.t_con = j["nli_entail_threshold"], j["nli_contra_threshold"]
        self.use_transcript_omissions = j["omission_from_transcript"]
        self.fact_rescue = j.get("fact_rescue", True)
        self.max_premises = j.get("max_premises", 14)
        self.danger_re = phrase_regex(severity_rules()["categories"]["danger_sign"])
        # a transcript term counts as a salient omission only if it is a known clinical term
        # (drops NER noise such as "hurts", "bothers", "stiff")
        from medscribe.lexicons import clinical_words

        cats = severity_rules()["categories"]
        self.clinical_re = phrase_regex(clinical_words() + cats["symptom"] + cats["diagnosis"] + cats["danger_sign"])
        # optional: QA units rewritten as plain statements (judge/statements.py); off unless configured
        st = j.get("statements") or {}
        on = bool(st.get("enabled"))
        self.st_support = on and st.get("for_support", True)
        self.st_contra = on and st.get("for_contradiction", False)
        self.st_contra_t = st.get("contra_threshold", 0.8)
        self.st_omit = on and st.get("for_omissions", True)
        self.st_max_omit = st.get("max_omissions_per_unit", 2)
        self.st_max_prem = st.get("max_premises", 10)
        self.st_replace_splits = on and st.get("replace_splits", False)
        self.skip_questions = j.get("skip_question_premises", False)
        # detection mode (D14): send every note sentence to the grader, not only those NLI / fact checks flag
        self.grade_all = bool(j.get("grade_all_sentences", False))
        self.grade_all_skip = j.get("grade_all_skip_entailed")
        # omission modes (D15): grade every summary sentence / every clinical transcript unit
        self.omit_grade_all_summary = bool(j.get("omission_grade_all_summary", False))
        self.omit_unit_mode = j.get("omission_unit_mode", "terms")       # terms | graded

    def _premises(self, ev: list[int], units: list[str], with_statements: bool = False) -> list[str]:
        """Evidence variants for one note sentence: each retrieved unit, each sentence inside
        it (NLI models trained on single sentences get confused by busy multi-topic units),
        the top unit with its neighbours (facts split across units), and all top-k joined."""
        prem = []
        if self.st_replace_splits and with_statements:
            # statements take over from the noisy variants; keep the roles the contradiction rule needs
            prem = [units[ev[0]], " ".join(units[u] for u in ev)]
            return list(dict.fromkeys(prem))
        for u in ev:
            prem.append(units[u])
        i = ev[0]
        prem.append(" ".join(units[max(0, i - 1): i + 2]))
        prem.append(" ".join(units[u] for u in ev))
        for u in ev:
            for line in units[u].split("\n"):
                body = line.split(":", 1)[-1]
                for s in _SENT_RE.split(body):
                    s = s.strip()
                    if self.skip_questions and s.endswith("?"):
                        continue        # a question states no fact ("Any fever?" is not evidence of fever)
                    if len(s.split()) >= 4:
                        prem.append(s)
        seen, out = set(), []
        for x in prem:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out[: self.max_premises]

    def _rescue(self, sentence: str, facts: list[Fact], ev_facts: list[Fact], ev_text: str) -> bool:
        """All clinical facts of the sentence found in the evidence with the same present/absent
        and family flags, and every number in the sentence also in the evidence. Not used for
        sentences about medicines, plans, actions, time, side or relatives (facts alone cannot
        check those)."""
        if not self.fact_rescue or _NO_RESCUE_RE.search(sentence):
            return False
        core = [f for f in facts if f.etype in ("Sign_symptom", "Disease_disorder", "Diagnostic_procedure")]
        if not core or any(f.etype == "Medication" for f in facts):
            return False
        for f in core:
            if not any(fuzz.ratio(f.key(), g.key()) >= 85 and g.negated == f.negated and g.family == f.family
                       for g in ev_facts):
                return False
        return _numbers(sentence) <= _numbers(ev_text)

    # ---------------------------------------------------------- direction 1
    def _statement_premises(self, hyps_clean: list[str], ev_idx: list[list[int]],
                            unit_statements: list[list[str]]) -> list[list[str]]:
        """Per note sentence: the statements of its retrieved units, then the statements most
        similar to it anywhere in the transcript."""
        out = [[] for _ in hyps_clean]
        flat = [s for sts in unit_statements for s in sts]
        if not flat:
            return out
        g_idx, _ = self.retr.top_k(self.retr.embed(hyps_clean), self.retr.embed(flat), min(4, len(flat)))
        for j in range(len(hyps_clean)):
            cand = [s for u in ev_idx[j] for s in unit_statements[u]] + [flat[i] for i in g_idx[j]]
            out[j] = list(dict.fromkeys(cand))[: self.st_max_prem]
        return out

    def check_note(self, note_sents: list[str], units: list[str], note_facts: list[list[Fact]],
                   unit_facts: list[list[Fact]], transcript_en: str,
                   unit_statements: list[list[str]] | None = None) -> list[Finding]:
        idx_keep = [i for i, s in enumerate(note_sents) if not is_not_discussed(s) and len(s.split()) >= 2]
        if not idx_keep or not units:
            return []
        sents = [note_sents[i] for i in idx_keep]
        hyps_clean = [strip_prefix(s) for s in sents]
        ev_idx, _ = self.retr.top_k(self.retr.embed(hyps_clean), self.retr.embed(units), self.k)
        use_st = unit_statements is not None and (self.st_support or self.st_contra)
        st_prem = self._statement_premises(hyps_clean, ev_idx, unit_statements) if use_st else None
        premises, hyps, owner, role = [], [], [], []
        for j, h in enumerate(hyps_clean):
            prem = self._premises(ev_idx[j], units, with_statements=use_st)
            for k, e in enumerate(prem):
                premises.append(e)
                hyps.append(h)
                owner.append(j)
                # role: 0 = top unit, 2 = all top-k joined (both needed to call a contradiction)
                role.append(0 if k == 0 else (2 if e == " ".join(units[u] for u in ev_idx[j]) else 1))
            for e in (st_prem[j] if st_prem else []):
                premises.append(e)
                hyps.append(h)
                owner.append(j)
                role.append(3)              # 3 = a rewritten statement
        scores = self.nli(premises, hyps)
        best = [{"entail": 0.0, "contra_top": 0.0, "contra_joined": 0.0, "entail_stmt": 0.0, "contra_stmt": 0.0}
                for _ in sents]
        for o, r, sc in zip(owner, role, scores):
            if r == 3:
                best[o]["entail_stmt"] = max(best[o]["entail_stmt"], sc["entail"])
                best[o]["contra_stmt"] = max(best[o]["contra_stmt"], sc["contra"])
                if self.st_support:
                    best[o]["entail"] = max(best[o]["entail"], sc["entail"])
                continue
            best[o]["entail"] = max(best[o]["entail"], sc["entail"])
            if r == 0:
                best[o]["contra_top"] = sc["contra"]
            if r == 2 or (r == 0 and len(ev_idx[o]) == 1):
                best[o]["contra_joined"] = sc["contra"]
        findings = []
        for j, s in enumerate(sents):
            i_note = idx_keep[j]
            ev_units = [units[u] for u in ev_idx[j]]
            win = ev_idx[j] + [u for u in (ev_idx[j][0] - 1, ev_idx[j][0] + 1) if 0 <= u < len(units)]
            ev_facts = [f for u in win for f in unit_facts[u]]
            b = best[j]
            b["contra"] = min(b["contra_top"], b["contra_joined"])
            if b["entail"] >= self.t_ent:
                verdict, reason = "supported", "nli"
            elif self._rescue(hyps_clean[j], note_facts[i_note], ev_facts, " ".join(units[u] for u in win)):
                verdict, reason = "supported", "fact:all_facts_match"
            elif b["contra"] >= self.t_con:
                verdict, reason = "contradicted", "nli"
            elif self.st_contra and b["contra_stmt"] >= self.st_contra_t:
                verdict, reason = "contradicted", "nli:statement"
            else:
                verdict, reason = "unsupported", "nli"
            fv, fr = self._fact_check(note_facts[i_note], [unit_facts[u] for u in ev_idx[j]], ev_units,
                                      transcript_en)
            if fv and (verdict == "supported" or (verdict == "unsupported" and fv == "contradicted")):
                verdict, reason = fv, fr
            send = verdict != "supported"
            if not send and self.grade_all and (self.grade_all_skip is None or b["entail"] < self.grade_all_skip):
                send, reason = True, f"grade_all:{reason}"     # NLI said supported; the grader decides
            if send:
                findings.append(Finding(kind=verdict, claim=s, evidence=ev_units, reason=reason, source="note",
                                        nli=b, note_sentence_idx=i_note))
        return findings

    @staticmethod
    def _fact_check(facts: list[Fact], ev_facts: list[list[Fact]], ev_units: list[str], transcript: str):
        ev_text = " ".join(ev_units).lower()
        ev_flat = [f for fs in ev_facts for f in fs]
        for f in facts:
            if f.etype == "Medication":
                if not any(_mentions(a, transcript) for a in drug_aliases(f.term)):
                    return "unsupported", "fact:medicine_not_in_transcript"
                nums = NUM_RE.findall(f.value)
                if nums and _mentions(f.term, ev_text):
                    ev_nums = set(NUM_RE.findall(ev_text))
                    if ev_nums and not set(nums) & ev_nums:
                        return "contradicted", "fact:dose_or_number_differs"
            if f.etype in ("Sign_symptom", "Disease_disorder"):
                same = [g for g in ev_flat if fuzz.ratio(f.key(), g.key()) >= 85]
                if same:
                    if all(g.negated != f.negated for g in same):
                        return "contradicted", "fact:present_absent_differs"
                    if not f.family and all(g.family for g in same):
                        return "contradicted", "fact:relative_condition_given_to_patient"
        return None, None

    # ---------------------------------------------------------- direction 2
    def _statement_omissions(self, note_sents: list[str], note_emb, units: list[str], unit_facts: list[list[Fact]],
                             unit_statements: list[list[str]], note_text: str, earlier: list[Finding]) -> list[Finding]:
        """Transcript statements with clinical content that no note sentence supports -> "missing".
        At most `max_omissions_per_unit` per unit; a statement that repeats an earlier omission
        finding (from the clinician summary) is not counted again."""
        cands = []
        for u, sts in enumerate(unit_statements):
            meds = [f.term for f in unit_facts[u] if f.etype == "Medication"]
            for s in sts:
                low = s.lower()
                if self.clinical_re.search(low) or self.danger_re.search(s) or any(_mentions(m, s) for m in meds):
                    cands.append((u, s, [m for m in meds if _mentions(m, s)]))
        if not cands:
            return []
        q = self.retr.embed([s for _, s, _ in cands])
        n_idx, _ = self.retr.top_k(q, note_emb, min(3, len(note_sents)))
        P, H, O = [], [], []
        for j, (_, s, _) in enumerate(cands):
            near = [strip_prefix(note_sents[i]) for i in n_idx[j]]
            for prem in [" ".join(near)] + near:
                P.append(prem)
                H.append(s)
                O.append(j)
        ent = [0.0] * len(cands)
        for o, sc in zip(O, self.nli(P, H)):
            ent[o] = max(ent[o], sc["entail"])
        prev = [f.claim for f in earlier if f.kind == "missing"]
        prev_emb = self.retr.embed(prev) if prev else None
        out, per_unit = [], {}
        for j, (u, s, meds) in enumerate(cands):
            if ent[j] >= self.t_ent:
                continue
            if meds and all(any(_mentions(a, note_text) for a in drug_aliases(m)) for m in meds):
                continue      # the medicine is in the note; whether it is right is direction 1's job
            if per_unit.get(u, 0) >= self.st_max_omit:
                continue
            if prev_emb is not None and float((self.retr.embed([s]) @ prev_emb.T).max()) >= 0.80:
                continue
            per_unit[u] = per_unit.get(u, 0) + 1
            out.append(Finding(kind="missing", claim=s, evidence=[units[u]],
                               note_context=[note_sents[i] for i in n_idx[j][:2]], reason="statement",
                               source="transcript", nli={"entail": ent[j]}))
        return out

    def check_omissions(self, note_sents: list[str], summary_sents: list[str], units: list[str],
                        unit_facts: list[list[Fact]], note_text: str,
                        unit_statements: list[list[str]] | None = None) -> list[Finding]:
        findings: list[Finding] = []
        note_sents = [s for s in note_sents if not is_not_discussed(s)] or [""]
        note_emb = self.retr.embed(note_sents)
        unit_emb = self.retr.embed(units) if units else None
        # (a) clinician summary sentences
        if summary_sents:
            clean = [strip_prefix(s) for s in summary_sents]
            q = self.retr.embed(clean)
            n_idx, _ = self.retr.top_k(q, note_emb, 3)
            prem = [" ".join(strip_prefix(note_sents[i]) for i in n_idx[j]) for j in range(len(summary_sents))]
            sc = self.nli(prem, clean)
            ev_idx = self.retr.top_k(q, unit_emb, self.k)[0] if unit_emb is not None else [[] for _ in summary_sents]
            for j, s in enumerate(summary_sents):
                entailed = sc[j]["entail"] >= self.t_ent
                if entailed and not self.omit_grade_all_summary:
                    continue
                if entailed and len(s.split()) < 2:
                    continue
                findings.append(Finding(kind="missing", claim=s, evidence=[units[u] for u in ev_idx[j]],
                                        note_context=[note_sents[i] for i in n_idx[j][:2]],
                                        reason="grade_all_summary" if entailed else "nli",
                                        source="summary", nli=sc[j]))
        # (b) salient transcript facts not mentioned anywhere in the note
        if self.use_transcript_omissions and units and self.st_omit and unit_statements is not None:
            findings += self._statement_omissions(note_sents, note_emb, units, unit_facts, unit_statements,
                                                  note_text, findings)
        elif self.use_transcript_omissions and units and self.omit_unit_mode == "graded":
            # D15: every unit with clinical content goes to the grader, which learned (from PriMock57 clinicians'
            # omission lists) which passages an AI note should not have left out
            cand = [u for u in range(len(units)) if self.clinical_re.search(units[u].lower())]
            if cand:
                ni_all, _ = self.retr.top_k(self.retr.embed([units[u] for u in cand]), note_emb, 2)
                for u, ni in zip(cand, ni_all):
                    findings.append(Finding(kind="missing", claim=units[u].replace("\n", " | "), evidence=[units[u]],
                                            note_context=[note_sents[i] for i in ni], reason="grade_all_unit",
                                            source="transcript"))
        elif self.use_transcript_omissions and units:
            covered = " ".join(f.claim for f in findings).lower()
            seen = set()
            for u, facts in enumerate(unit_facts):
                for f in facts:
                    danger = bool(self.danger_re.search(f.term))
                    salient = danger or (f.etype in ("Medication", "Disease_disorder", "Sign_symptom")
                                         and (f.etype != "Sign_symptom" or not f.negated)
                                         and bool(self.clinical_re.fullmatch(f.term.lower().strip())))
                    if not salient or f.family or f.key() in seen or len(f.key()) < 3:
                        continue
                    seen.add(f.key())
                    names = drug_aliases(f.term) if f.etype == "Medication" else [f.term]
                    if any(_mentions(n, note_text) or _mentions(n, covered) for n in names):
                        continue
                    ni, _ = self.retr.top_k(self.retr.embed([units[u]]), note_emb, 2)
                    findings.append(Finding(kind="missing", claim=units[u].replace("\n", " | "),
                                            evidence=[units[u]], note_context=[note_sents[i] for i in ni[0]],
                                            reason=f"fact:{f.etype}:{f.term}", source="transcript"))
                    break        # one finding per transcript unit: the same passage is never counted twice
        return findings
