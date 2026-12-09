# Design notes: what was built, and where it differs from the brief

Status date: 27 November 2026. Plain language on purpose. "Brief" means the
team's context brief. Anything marked **CHANGE** differs from the brief and
needs the team's OK (each one is easy to undo; the switch is named).

---

## 1. What runs where

| Part | Where it runs | Why |
|---|---|---|
| Error planting, grader training, judge (NER, NLI, retrieval, grader) | Laptop (RTX 4050, 6 GB) | Small BERT-size models |
| Whisper large-v3 | Laptop or 16 GB GPU | 3 GB in fp16 |
| Llama 3.1 8B / Qwen2.5 7B note-writers (4-bit) | 16 GB GPU (Colab T4 / university) | 5.5 GB weights + memory for 20k-token Hindi transcripts does not fit in 6 GB |
| IndicConformer, IndicTrans2-1B | 16 GB GPU | gated; also more memory |
| Laptop smoke tests | Laptop | Qwen2.5-1.5B stands in for the note-writer, only to check the code path |

The 16 GB run is scripted in `notebooks/run_on_colab_or_server.ipynb`.

## 2. Data

- **DISPLACE-M is not here.** Access has not been requested. A draft request
  is in `docs/DISPLACE_ACCESS_REQUEST.md`. The loader
  (`medscribe/data/loaders.py: load_displace_m`) is written from the public
  description and must be adjusted once the real file layout is seen.
- **Development stand-ins (not test data):**
  - PriMock57 (CC BY 4.0): 57 *mock* English GP consultations with audio and
    doctor notes. Used only to check that audio -> note -> judge -> scores
    runs end to end. Acted conversations, so nothing measured on it says
    anything about real Indian conversations.
  - Eka Care medical ASR evaluation set, Hindi part (MIT, 320 real clips):
    for the translation pilot and for building the Hindi WER normaliser
    before DISPLACE-M arrives.
- **Judge training:** ACI-Bench (CC BY 4.0, 207 conversations, confirmed) and
  MEDEC-MS (licence now checked: **CC BY 4.0**; 2,189 train / 574 validation /
  597 test, matching the brief).
- **New use of ACI-Bench:** it also ships raw speech-recognition transcripts
  next to human-corrected ones for 105 conversations. We align them to get
  *real* speech-recognition mistakes (section 4).

### Test set vs dev pool inside DISPLACE-M (no test data is lost)
Two parts of the method learn from data: the WER word map (Latin <-> Devanagari)
and the mining of our own speech models' confusions. Learning them on the
test recordings would leak the test set into the method. Only ~15 of the ~55
hours have clinician summaries, so: **test set = recordings with a summary**
(the brief's working set, unchanged); **dev pool = the rest**, used only for
that learning (`loaders.split_displace`, `scripts/09_mine_own_asr_confusions.py`).
`scripts/08_score_and_test.py` scores only the test set.

## 3. Pipeline as built

| Step | Code | Notes |
|---|---|---|
| 0 Translation | `prep/translate.py`, `scripts/05_translate.py` | Two backends (IndicTrans2, instruction LLM). Pilot sheet, full run, spot-check sheet (20 excerpts x 20 turns). |
| QA units | `prep/qa_units.py` | Asker turns + following answer turns, until the asker speaks again. DISPLACE-M has speakers, not roles, so the asker is guessed (speaker asking most questions). **Check this guess on a few recordings.** |
| 1 Scribes | `scribe/asr.py`, `scribe/notewriter.py`, `scripts/06_run_scribes.py` | 30 s chunks, cut at the quietest point in the last 4 s. Fixed five-heading prompt, greedy decoding. |
| 2 Extract | `judge/extract.py` | NER + medspaCy ConText. Extra rule for yes/no answers in QA units. |
| 3 Compare | `judge/compare.py` | NLI both ways + fact checks (below). |
| 4 Grade | `judge/grade.py` | Fine-tuned BiomedBERT. Rule-only baseline for comparison. |
| 5 Scores | `metrics.py` | Raw WER, script-normalised WER, CER, ROUGE-L, danger score. |
| 6 Hypotheses | `analysis/hypotheses.py`, `scripts/08_score_and_test.py` | H1, H2 (+ bootstrap CIs, robustness weights), H3 (agreement, kappa, weighted kappa). |

### Things I added to the Compare step (no change to the brief's idea)
- NLI models are weak at numbers and names. So beside NLI, fact checks can
  turn a "supported" verdict into an error: a medicine in the note that never
  appears in the transcript; a dose number that differs; a symptom whose
  present / absent flag differs; a relative's condition given to the patient.
- Omissions are checked against the clinician summary (main source) **and**
  against salient transcript facts (medicines, diseases, present symptoms,
  danger signs), each counted once. Switch: `judge.omission_from_transcript`.
- Each note sentence is checked against several evidence variants: each
  retrieved unit, each sentence inside those units, the top unit with its
  neighbours, and all top-k joined. Reason (measured on correct ACI-Bench
  notes): the NLI model was trained on single clean sentences and said
  "contradiction 1.00" for "Left knee exam is normal" against a unit that
  also mentions the *right* knee's swelling.
- Headings are stripped before NLI ("Musculoskeletal: denies muscle pain"
  scored contradiction 0.90; without the heading and with context, entailment 0.73).
- A "contradicted" verdict needs both the top unit and the joined units to
  contradict; otherwise the sentence is "unsupported" (it still goes to the grader).
- Fact rescue: if every clinical fact in a note sentence is found in the
  evidence with the same present/absent and relative flags and the same
  numbers, it counts as supported. Never used for sentences about medicines,
  plans, actions, time, left/right or relatives, because facts alone cannot
  check those. Switch: `judge.fact_rescue`.
- Brand and generic drug names count as the same medicine (Dolo = paracetamol,
  Electral = ORS, ...): `lexicons.BRAND_GENERIC`.
- Transcript omissions: one finding per transcript unit at most, and only for
  known clinical terms (a first version counted "hurts", "bothers", "stiff"
  from one passage as three major omissions = 9 points).

## 4a. Where the grader's training errors come from (current design)

Rule followed: no example is written or edited by hand (by a person or by
the AI). Every example is produced by a script from released files, so
re-running the script on the same downloads gives the same data. Checked:
the human-labelled set was rebuilt on the GPU server and is field-for-field
identical to the laptop build (only line endings differed; writers now force
`\n`).

| Source | Errors made by | Severity labelled by | Script | In training? |
|---|---|---|---|---|
| PriMock57 human evaluation | 10 real note-generation models (+ doctors' own notes) | 5 clinicians: critical / non-critical, for incorrect statements and omissions | `planting/labelled_sources.py` | yes (train consultations only) |
| MedVAL-Bench (open copy) | LLM perturbation at 4 risk levels (authors' protocol) | physicians: error category + risk grade 1-4 | same | yes |
| MEDEC-MS | doctors inserted one error per text | type only; brief labels all critical | `planting/build_dataset.py` | yes |
| Scripted planting in ACI-Bench notes | our 38 operators (code, seeded) | rules file `configs/severity_rules.yaml` | `planting/build_dataset.py` | yes, and compared without it |

Label mapping, done by rule in code, never per example:
- PriMock: the paper's "critical" = "would lead to medico-legal liability",
  a lower bar than ours. So for **evaluation** `!` = {major, critical} and
  `-` = {minor, major}: what both definitions imply (partial labels; the
  grader may put its probability on either label of the pair). The
  **training** reading is chosen on dev data by a rule fixed in advance,
  because {major, critical} / {minor, major} alone lets the grader answer
  "major" for everything (docs/DECISIONS.md D1, D1b). Note lines that no
  clinician deleted -> none.
- MedVAL risk 1/2/3/4 -> none/minor/major/critical. The grade is per output:
  an output with one listed error gives that error the grade; with several,
  each error gets {minor .. grade}.
- PriMock's "critical" is the clinicians' own threshold and is broader than
  ours (78% of incorrect statements and 77% of omissions are marked
  critical). Until 28 Nov their `!` was used as our critical; the grader
  then called 82-92% of real findings critical.

Splits: PriMock57 by consultation (70/10/20, seeded); MedVAL dialogue items
inherit the split of the ACI-Bench conversation they come from, so no ACI
test conversation leaks into training through MedVAL.

Comparison runs (all on the same test sets): all sources; planted + MEDEC
only (the brief's original design); human-labelled only; no MEDEC.

## 4. The grader: the "too narrow" problem and what was done

The brief's worry: eight hand-made change types (flip yes/no, change a dose,
...) teach the grader only those patterns. Real scribes fail in other ways,
for example a drug name misheard as another drug.

What was done, in order of importance:

1. **Many more error types, grouped in families.** 38 planting operators in
   9 families (list in `planting/operators.py`):
   polarity, numbers (dose, unit, frequency, route, duration, vitals, age,
   left/right), entity swaps, **attribution** (relative <-> patient,
   "advised to start" <-> "already taking"), **time and certainty** ("had" ->
   "has", "possible TB" -> "TB"), insertions, omissions, vaguer wording, and
   meaning-preserving rewrites.
2. **Real speech-recognition mistakes, not only invented ones.** ACI-Bench
   raw ASR vs corrected transcripts gave 413 confusion phrases (57 medical),
   e.g. "cisplatin" -> "cisplestan", "reflex" -> "reflux", "right" -> "left".
   They are planted into notes as-is. The same code mines confusions from our
   own speech models once they have run on DISPLACE-M dev audio with human
   transcripts (`planting/asr_confusions.py: mine_pairs`). This is the best
   way to cover "misheard drug" errors in Hindi speech.
3. **Sound-alike drug swaps.** A list of known confusable pairs plus
   automatic neighbours by spelling and sound (Jaro-Winkler + metaphone),
   including Indian brand names (Dolo, Crocin, Pan-D, IFA, ORS, ...).
4. **Labels come from a rules file the severity-rules role owns**
   (`configs/severity_rules.yaml`), with escalation: anything that touches a
   danger sign, referral or allergy becomes critical; a change in a sentence
   with no clinical content becomes minor. The danger-sign list there is a
   **draft** and must be checked against the ASHA module before real training.
5. **We measure narrowness instead of guessing.** Leave-one-family-out: train
   without a whole family (say, attribution), test on it. If the grader still
   grades unseen families well, it learned severity, not the surface of our
   change script. Results: `outputs/grader/summary.md`.
6. **MEDEC used both ways.** Each MEDEC error text gives the wrong sentence
   (critical) and the doctor's corrected sentence (no error), judged against
   the same case text. The grader must use medical meaning, not style, to
   tell them apart. MEDEC test is kept apart as an out-of-distribution test
   (errors made by doctors, not by our script).
7. **Training inputs are built like real inputs.** Evidence comes from the
   same retriever over the same kind of QA units the judge uses, and some
   omission examples use transcript-style text, as the real judge produces.

What is still not covered (say so in the report):
- Errors that need medical knowledge outside the transcript (MEDEC covers
  some).
- Translation-caused errors: the planted data is English. Fix once
  DISPLACE-M dev arrives: plant errors into clinician summaries of a few
  recordings set aside from the test set (never used to rank scribes).
- The planted language is US clinic English (ACI-Bench). ASHA conversations
  are about pregnancy, newborns, TB, immunisation. Indian drug names were
  added to the lexicons, but the sentences themselves are still US-clinic.

### CHANGE 1: a fourth grader class, "none" (0 points)
The Compare step will raise false alarms (a paraphrase that NLI calls
"neutral", a translation wobble). With only critical / major / minor, every
false alarm adds at least 1 point. The grader now also learns "no real
error" from meaning-preserving rewrites ("denies fever" -> "no fever
reported", "BID" -> "twice a day") and unchanged sentences. Score weight 0.
Switch back: `planting.include_none_class: false` in `configs/default.yaml`,
then rebuild and retrain.

### Grader v1 -> v2 (why the training data changed once)
v1 (first build) used 2 unchanged sentences per note as "none" examples. On
the held-back test the v1 grader got only 53% of unchanged sentences right
(it called 8 of 45 critical), while drug errors were 100% right, which hints
at the shortcut "drug name in the sentence -> critical". And on correct
notes, the Compare step sends many correct sentences to the grader, so the
grader's "none" decision is what keeps false alarms out of the danger score.
v2 uses 5 unchanged sentences per note, sentences that mention a drug first.
Both versions are kept (`models/grader_v1`, `data/processed/planted_v1`) and
compared on the **same** v1 test set (`outputs/logs/v2_compare_on_v1_test.log`).

### CHANGE 2: 70/10/20 split instead of 80/20
The 20% test portion is as in the brief (split by conversation). From the
80% training portion, 10% of conversations are kept as a development set to
choose the best epoch, so the test set is never used for any choice.

### CHANGE 3: MEDEC corrected sentences as "none" examples
Brief: all MEDEC inserted errors labelled critical. Kept. Added: the
corrected sentence as a "none" example. Switch: `training.medec_correct_as_none`.

## 5. Word error rate and script

`prep/normalize.py` applies the same steps to both sides: Unicode and
Devanagari normalisation, punctuation, Devanagari digits, Latin-script words
-> Devanagari (seed word map + a map learned from aligned transcripts), Hindi
number words -> digits. Three numbers are reported per note: raw WER,
normalised WER, CER. Learn the word map on a dev portion, not on the test
recordings.

## 6. Scribes

A-D as in the brief. Notes on free models:
- **Eka Care Parrotlet-a 2.5 Pro** (`ekacare/parrotlet-a-2.5-pro`) is an
  open-weight medical speech model for Indian English and Hindi (Whisper
  encoder + MedGemma decoder). It is not the full Eka scribe, but it is
  Eka's speech model, so it can be "scribe E" = Parrotlet + Qwen. Its
  licence is Google's Health AI Developer Foundations terms. Someone in the
  team must read and accept those terms; not downloaded yet. It needs
  `transformers<5`, about 10 GB of GPU memory, and at most 30 s per call (our
  chunking already does this). Its model card reports benchmark numbers;
  those are Eka's claims, not checked by us.
- Whisper large-v3-turbo (MIT) is a faster alternative if time is short.
- Qwen3-8B (Apache-2.0) exists as a newer note-writer option.

## 7. Environment

`transformers` is pinned below 5 because IndicConformer, IndicTrans2 and
Parrotlet ship custom code written for the 4.x line. sentence-transformers
5.x and datasets 4.x follow from that pin.
