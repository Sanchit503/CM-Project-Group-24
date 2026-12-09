# Decisions log

The team asked the implementer (Claude) on 28 Nov 2026 to take the decisions
it had left open, and to write down each one with its reason. This file is
that record. Each entry says what was decided, why, what it changes, and how
to undo it.

- **Decided** = in effect now.
- **Pending** = the rule is fixed now, but the answer waits for a result named
  in the entry. Rules are written *before* the result is seen, so nobody picks
  the option that happens to look best.

Things only people can do (DISPLACE-M request, severity-rules check, Hindi
checker, medical reviewer) are not decisions. They stay in `docs/TEAM_TODO.md`
and `docs/ACCESS_NEEDED.md`.

---

## The rule about training errors (restated, because it matters most)

No training or test example is typed or edited by hand, by a person or by the
AI. Every example comes from a script:

- **Human-labelled errors**: PriMock57 (5 GPs marked errors in real model
  notes), MedVAL-Bench (physicians graded the risk of each error), MEDEC
  (doctors inserted one error per text). The script only reads the released
  files and turns the people's marks into labels with fixed rules (D1 below).
- **Scripted planting**: a program with 38 fixed change rules and a fixed
  random seed (13). Running it again gives the same file.

Checked on 27 Nov: the server rebuilt the human-labelled set and it was
identical, field for field, to the laptop build.

---

## D1. PriMock57 "critical" is read as "major or critical" — Decided (changed today)

**What.** PriMock57 clinicians marked each error `!` (critical) or `-`
(non-critical). Until today `!` became our *critical* (10 points). Now `!`
becomes the partial label {major, critical}, and `-` stays {minor, major}.
"Partial label" means the grader is trained to put its probability on either
of the two; we never pick one ourselves.

**Why.**
- The paper defines critical as an error of "essential clinical importance",
  one that "would lead to medico-legal liability" (Moramarco et al., ACL 2022,
  section 4). That is a standard for a complete medical record.
- Our *critical* is narrower: an error that could directly harm the patient
  (wrong medicine or dose, missed danger sign, allergy, referral), per
  `configs/severity_rules.yaml`.
- The clinicians marked 78% of incorrect statements (3,746 of 4,810) and 77%
  of omissions (6,612 of 8,559) as critical. These include items such as
  "no fever" and "normal food colour".
- The effect when `!` meant critical (grader v2): in the PriMock57 dress
  rehearsal the grader called **92%** of its findings critical for scribe A
  and **82%** for scribe B. The rule-only baseline called 32%. A danger score
  built on that mostly counts "something was found", not how dangerous it is.

**What it changes.** PriMock now teaches the grader "is this a real error?"
and "is it at least major?". The step from major to critical is learned from
sources that use our own scale: rules-labelled planted errors, MedVAL physician
risk grades, MEDEC.

**How.** One rule in code (`PRIMOCK_CRITICAL` in
`medscribe/planting/labelled_sources.py`), never per example.

**Undo.** Set `PRIMOCK_CRITICAL = ["critical"]`, then run
`scripts/02b_build_labelled.py` and `scripts/03_train_grader.py`.
Grader v2 is kept in `models/grader_v2`, its results in `outputs/grader/main_v2`,
`outputs/grader/summary_v2.md` and `outputs/judge/primock57_grader_v2`.

**What happened next (same day).** Grader v3, trained with this reading,
stopped over-calling critical (0.5% of real PriMock test errors graded
critical, against 92% / 82% before). But it fell into the opposite trap: it
graded almost every real PriMock error **major** (71% of all items, 0%
minor). "Major" is the one label allowed under both `!` {major, critical} and
`-` {minor, major}, so always answering "major" is never wrong in training.
This is a known shortcut in partial-label training. A danger score built on
it is again just a count (errors × 3). Job D was stopped at that point, to
avoid spending GPU time on checks of a grader about to be replaced.

## D1b. Which PriMock reading the grader trains on — Pending (job F), rule fixed before the results

The **evaluation** always uses the reading above ("overlap"), because it is
what the two definitions imply. Only the **training** labels change.
`training.primock_train_mapping` sets them:

| Reading | `!` trains as | `-` trains as |
|---|---|---|
| as_given (grader v2) | critical | minor or major |
| overlap (grader v3) | major or critical | minor or major |
| binary | any error level | any error level (PriMock then only teaches "error or not") |
| disjoint | major or critical | minor |

**Rule (written before job F's results).** Use only the development sets
(PriMock dev, MedVAL dev, planted dev, MEDEC dev).
1. A reading is out if its grader gives one severity to more than 85% of
   the real errors in PriMock dev. A grader that always says the same thing
   gives no severity information.
2. Among the rest, the highest mean accuracy over the four dev sets wins.
3. If every reading is out, keep "overlap" and report the problem.

Note for honesty: the "major" pile-up was first seen in grader v3's
**test-set** prediction shares. The replacement is chosen on dev data only,
and test results are reported once, after the choice.

**Result (job F, 28 Nov; applied by `scripts/dev_apply_rules.py mapping`,
output in `outputs/decisions/D1b_primock_mapping.json`): "disjoint".**

| Reading | Mean dev accuracy (4 sets) | Largest share of one severity, PriMock dev real errors | Out? |
|---|---|---|---|
| as_given | 0.732 | 0.785 (critical) | no |
| overlap | 0.769 | 0.871 (major) | **yes** (> 0.85) |
| binary | 0.648 | 0.745 (minor) | no |
| **disjoint** | **0.741** | 0.447 (major) | no: **winner** |

With "disjoint", PriMock dev real errors get none 12.5%, minor 10.8%,
major 44.7%, critical 32.0%. On average the grader puts the clinicians' `!`
items 0.16 severity levels above their `-` items. That gap is small, but it
is in the right direction. The binary reading shows no gap at all.
Set in `configs/default.yaml` (`training.primock_train_mapping: disjoint`).
It is close: "as_given" is only 0.009 behind, but it calls 79% of real
errors critical.

---

## D2. Scribe E = Parrotlet-a 2.5 Pro + Qwen2.5 7B — Decided: yes, for research scoring only

**What it is.** Eka Care's speech-to-text model for Indian medical speech. Its
card says it joins a Whisper large-v3 encoder to a MedGemma 4B decoder, and
covers Indian English, Hindi, Marathi, Kannada and Telugu, including
code-mixed speech. Up to 30 s of 16 kHz audio per call (our pieces are 30 s).

**Why yes.**
- It is the only open speech model built for Indian medical conversations.
  With it, the study can ask whether a medical, India-trained speech model
  leads to fewer dangerous note errors than Whisper (A, B) and IndicConformer
  (C, D).
- Not gated, no sign-up. It fits on one H100 (about 17 GB in float32).
- Its loading code (`modelling_speech-llm.py`) was read before running. It only
  loads its own downloaded files.

**The licence (Health AI Developer Foundations terms), and what it means for us.**
- It is accepted by using the model (terms, section 4.6). There is no button
  to click.
- "Clinical use" is defined as use in the diagnosis or treatment of patients,
  including in a research study. We do not do that. We score notes made from
  recordings, and no note reaches a patient or anyone treating one.
- The Prohibited Use Policy forbids automated decisions in healthcare and
  misleading claims of medical ability. So every report must say the scribe
  outputs are research outputs, not medical advice.
- We do not share the model weights or a changed copy. If we ever do, we must
  pass on the terms, add their "Notice" file and mark changed files.
- The outputs (transcripts, notes) are ours, and we are responsible for them.

**Caution for the write-up.**
- The benchmark numbers on the model card are Eka's own, not checked by
  anyone else.
- Our Hindi development clips also come from Eka Care, so Parrotlet's score on
  them may look better than it would elsewhere. DISPLACE-M is the fair test.

**Undo.** Remove `E` from `scribes.systems` in `configs/default.yaml`.

**Status: switched on** (`scribes.systems.E: [parrotlet, qwen]`). The speech
check (job E, 28 Nov) ran cleanly on all 320 Eka Hindi clips.

Normalised word error rate (WER) on the same 320 clips. These are
development numbers, not project results, and lower is better:

| Speech model | All clips | Conversation clips | Narration clips | Character error rate |
|---|---|---|---|---|
| Whisper large-v3 (scribes A, B) | 0.466 | 0.583 | 0.390 | 0.271 |
| IndicConformer, RNNT (scribes C, D) | 0.275 | 0.321 | 0.246 | 0.166 |
| Parrotlet-a 2.5 Pro (scribe E) | 0.235 | 0.199 | 0.259 | 0.179 |

Remember the caution above: the clips come from Eka Care, which also made
Parrotlet.

---

## D3. Llama 3.1 8B: keep the ungated 4-bit copy; no access request to Meta — Decided

**What.** Scribes A and C use `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`.
These are Meta's weights, compressed to 4 bits by Unsloth.

**Why.**
- It works now and needs nobody's approval.
- The Qwen note-writer is also a 4-bit copy, so both note-writers are treated
  the same.
- The licence is the same either way. An access request on Meta's page would
  only record that someone agreed. Using the model already binds us to the
  licence.

**What the Llama 3.1 Community License asks of us** (read from Meta's licence
text on 28 Nov 2026):
- If we share the model, or a product or service that contains it, we must
  include a copy of the licence and show "Built with Llama" somewhere visible
  (for example the report or the project page).
- If a model we train with Llama outputs is shared, its name must start with
  "Llama". (We do not do this. The grader is BiomedBERT and is trained on
  human-labelled data, not on Llama outputs.)
- Meta's Acceptable Use Policy applies.

**Say in the report.** Scribes A-D use 4-bit compressed note-writers. Their
quality may differ slightly from the full-size models.

---

## D4. Eka Care note-generation dataset: not used — Decided

- Its conversations are simulated. The brief does not allow simulated
  conversations as test data.
- It is not needed for training either, because the grader learns from
  English human-labelled errors.
- Using it would also need someone to accept terms on their Hugging Face
  account.
- Revisit only if the note-writer prompts need Hindi practice examples.

---

## D5. Downloaded models stay on the GPU server — Decided

- About 38 GB in `~/medscribe/.hf_cache`, plus about 0.4 GB per saved grader.
  The disk has about 7 TB free.
- Stored files do not hold the GPU. The GPU is held only while a `gpurun`
  job runs.
- Without them, every run would start by downloading them again.
- At the end of the project, delete them with `rm -rf ~/medscribe/.hf_cache`
  after copying the results back.

---

## D6. Exact model versions are recorded — Decided

- `configs/model_revisions.yaml` lists the commit hash of every model and
  dataset in use. A commit hash is the exact version of the files on Hugging
  Face.
- `python scripts/dev_check_model_revisions.py` checks the cache against that
  list. If a model is updated on Hugging Face, we notice; results do not
  change silently.

---

## D7. IndicConformer decoder for scribes C and D — Pending (job E)

IndicConformer can turn its output into text in two ways: "CTC" (fast,
letter by letter) and "RNNT" (slower, takes earlier words into account).

**Rule, fixed now.** Use whichever has the lower normalised word error rate
on the same 320 Eka Hindi clips used for Whisper. These clips are
development material, never test data.

**Result (job E, 28 Nov): RNNT.** Normalised WER 0.275 (RNNT) against 0.279
(CTC). On conversation clips: 0.321 against 0.331. The gap is small; RNNT
wins by the rule. Set in `configs/default.yaml`
(`scribes.asr.indicconformer.decoder: rnnt`).

---

## D8. Translator for step 0 — Pending (job E, then the Hindi checker)

- **Rule.** The brief's pass bar: no reversed negation, no changed number, no
  changed medicine name. The Hindi-speaking checker decides this on
  `outputs/translation/pilot_sheet.csv`.
- The new scripted checks (digits kept, English-letter words kept, a negation
  word present) only flag rows for the checker to look at first. They are not
  the decision.
- Until the checker decides, IndicTrans2 stays the default, as in the config.

**Pilot run (job E3, 28 Nov): 100 Eka Hindi units, IndicTrans2 1B vs the LLM (Qwen2.5 7B).**
Files: `outputs/translation/pilot_sheet.csv` and `pilot_auto_checks.json`.

| Scripted check | IndicTrans2 | LLM |
|---|---|---|
| Every digit kept (61 units have digits) | 96.7% | 98.4% |
| A negation word present when the Hindi has one (21 units) | 90.5% | 95.2% |
| Codes leaking into the English (all 100) | 0% | 0% |

The "English-letter words kept" check is not useful here. Only 8 units have
any, and the "losses" were code-mixed English phrases put into other words.

Problems found and fixed on the way:
- IndicTrans2's pre-processing turned ready-made dotted Hindi letters
  (such as फ़) into the literal text "़". 11 of 100 outputs showed it,
  for example "f093Cheel" for "feel". Fixed by Unicode NFC normalisation
  before translating (`prep/translate.py`). The first run is kept as
  `pilot_sheet_run1_before_nfc_fix.csv`.
- IndicTrans2's own code fails with the text-generation cache of
  transformers 4.5x. It now runs with `use_cache=False`, which gives the
  same output, just slower.

**Medicine names.** In 55 of 100 units the two translators' English names
different medicines, per the judge's medical name-finder. Many of these are
just two spellings of an Indian brand name (ketoconazol / ketoconazole,
loparate / loparet). Some are real changes:
- The Hindi names रेबैमिपाइड (rebamipide). IndicTrans2 kept it; **the LLM
  wrote "rabeprazole", a different drug.**
- The LLM wrote "wildaglipitin" for vildagliptin.
- In one unit the LLM names chloramphenicol, where IndicTrans2 has metrozil
  and ofloxacin.

By the brief's pass bar (no changed medicine name), the LLM translator
fails, if the Hindi checker confirms the rebamipide unit. The checker should
start with the rows where `auto_translators_disagree_on_medicine` is True.
**Decision stays pending** until the checker has read the sheet. IndicTrans2
remains the default.

---

## D9. Brief changes "CHANGE 1-3" (docs/DESIGN.md) — Decided: all approved

- **CHANGE 1, a fourth grader class "none" (0 points): yes.** Without it,
  every false alarm costs at least 1 point. Today the judge raises about 6
  false alarms per correct note, so the danger score would mostly measure
  noise.
- **CHANGE 2, 70/10/20 split instead of 80/20: yes.** The 10% development
  part is used to choose the training epoch, so the 20% test part is never
  used for any choice.
- **CHANGE 3, MEDEC corrected sentences as "none" examples: yes.** They are
  "no error" sentences written by doctors. The MEDEC errors stay critical, as
  in the brief.

---

## D10. Which sources the main grader trains on — Pending (job D)

The sources are scripted planting, MEDEC, PriMock57 and MedVAL. Job D trains
five versions of the grader: all four sources, and four versions that each
leave something out.

**Rule, fixed before any ablation with the final PriMock reading was run.**
(First written with test sets in step 1; changed the same day to dev sets,
because a choice made on test sets makes the test result optimistic.)
1. Score each version on the three **real-error dev** sets: PriMock57 dev,
   MedVAL dev and MEDEC dev. Use the mean accuracy, with each set counting
   equally. The planted set is not used here: a grader trained on planted
   errors wins it automatically. Test sets are reported once, after the
   choice.
2. The highest mean wins.
3. If two versions are within 0.01 of each other, take the one with fewer
   sources, because it is simpler.
4. Safety guard: a version is out if it calls MEDEC dev critical errors
   minor or "none" more than 0.10 more often than the all-sources version.

If the version without scripted planting wins, planting is dropped from the
main grader. All training would then rest on errors that people made or
marked.

---

## D11. Rewrite question-answer units as plain statements before NLI — Pending (job G), rule fixed before the results

**Why it is being tried.** It is the brief's backup for the Compare step.
- On correct notes the judge raises about 6 false alarms per note, and 196 of
  267 come from checking note sentences against the conversation.
- On real model notes it finds about 12% of what clinicians marked.
- A quick check showed one cause. The evidence variants include the
  clinician's *question* on its own. The NLI model then reads "Any fever?" as
  support for "Patient reports fever" (probability 1.0). Long joined passages
  get the same spurious support.

**What was built** (`medscribe/judge/statements.py`, all switches in
`configs/default.yaml` under `judge.statements`, off by default):
- An LLM rewrites each unit as short statements ("The patient has no fever.").
- The statements are used as extra evidence that a note sentence is true.
  Optionally they can also show that a sentence is wrong.
- They also drive the transcript omission check: a clinical statement that no
  note sentence supports becomes "missing", at most 2 per unit.
- A separate switch drops question sentences from the evidence.

**Model: Microsoft Phi-4 (14B, MIT licence, ungated).** The scribes' notes are
written by Llama 3.1 and Qwen2.5. A judge built on the same model as a scribe
could favour that scribe's wording, so the judge uses a model that writes no
notes. Greedy decoding, a fixed prompt and a pinned version keep the output
the same between runs. Statements are cached in `data/processed/statements/`.

**Variants (job G):**
- V0: today's judge.
- V1: question sentences dropped from the evidence.
- V2: V1 + statements.
- V3: statements replace the sentence-split and window evidence.
- V4: V3 + statements may also mark a sentence wrong.

**Rule (written before job G's results).** Use dev data only: PriMock57 dev
consultations and ACI-Bench dev conversations with planted errors. Both
measures below are counted before grading, so the grader choice (D1b) does
not affect them.
1. Main measure: F1 against the clinicians on PriMock dev. F1 balances
   recall (finding what they marked) and precision (not flagging what they
   did not).
2. Guards on planted dev: a variant is out if it lowers planted-error
   detection by more than 0.02, or raises findings per correct note by more
   than 10%, compared with V0.
3. The variant with the highest main measure wins. It must beat V0 by at
   least 0.02, or V0 stays and statements stay off.

**Round 1 result (job G, 28 Nov; `outputs/decisions/D11_judge_variant_round1.json`):
V0 stays.**

| Variant | F1 vs clinicians, PriMock dev | Recall | Precision | Planted errors found | Findings per correct note | Passes guards |
|---|---|---|---|---|---|---|
| V0 today's judge | 0.169 | 0.113 | 0.337 | 0.444 | 8.5 | yes |
| V1 no questions | 0.169 | 0.113 | 0.337 | 0.444 | 8.5 | yes (no change) |
| V2 V1 + statements | 0.203 | 0.173 | 0.247 | 0.402 | 10.7 | no |
| V3 statements replace splits | 0.205 | 0.175 | 0.248 | 0.444 | 12.0 | no |
| V4 V3 + may mark wrong | 0.205 | 0.175 | 0.248 | 0.444 | 12.0 | no (same as V3) |

What the numbers say:
- **The statements help on the note-sentence side.** On correct notes,
  findings from note sentences fell from 146 to 86 (V2) or 112 (V3).
- **The statement-based omission check is noisy.** Transcript findings rose
  from 32 to 139. On PriMock, findings per note went from 8.5 to 21.7, while
  recall on omissions doubled (0.095 to 0.18).
- V4 equals V3 because "wrong" vs "not supported" only changes a finding's
  type, not whether it is raised.

**Round 2 (job G2), chosen after seeing round 1, still dev data only.**
- V5: V3 with the old term-based omission check.
- V6: V3 with at most one statement omission per unit.

Same measures and guards. Output: `outputs/decisions/D11_judge_variant_round2.json`.
Job H runs the test checks with the round-1 choice (V0). If a round-2 variant
wins, its test checks run as a separate job and are reported next to V0's.
Being a second round on the same dev data, it is slightly more likely to look
good by chance, so it needs a clear win (the same +0.02 bar).

**Round 2 result (job G2): V0 stays. Statements are off in the final judge.**

| Variant | F1 | Recall | Precision | Planted found | Findings per correct note | Passes guards |
|---|---|---|---|---|---|---|
| V5 statements, old omission check | 0.163 | 0.108 | 0.337 | 0.444 | 6.9 | yes, but F1 not above V0 |
| V6 at most 1 statement omission per unit | 0.191 | 0.154 | 0.250 | 0.444 | 10.5 | no |

Worth knowing for later:
- V5 cuts findings on correct notes by 19% (8.5 to 6.9) and still finds the
  same planted errors. It does not find more of what the clinicians marked,
  so the rule does not adopt it.
- If the team cares more about false alarms than about matching the
  clinicians' lists, V5 is the variant to look at. That would be a new
  decision for the team, not this rule's.
- Statements also cost GPU time: about 30 minutes for the first pass over
  the dev transcripts.

## D10 result (job H, 28 Nov; `outputs/decisions/D10_grader_sources.json`): all sources

Every version that leaves something out fails the safety guard. Each calls
far more MEDEC critical errors minor or "none" than the all-sources grader
does (11%):

| Version | Mean accuracy, PriMock / MedVAL / MEDEC dev | MEDEC dev critical called minor/none | Result |
|---|---|---|---|
| **all sources** | 0.735 | 0.11 | **kept** |
| human-marked only (MEDEC + PriMock + MedVAL) | 0.761 | 0.98 | out (guard) |
| no MEDEC | 0.709 | 0.64 | out |
| planted + MEDEC | 0.506 | 0.57 | out |
| PriMock + MedVAL only | 0.672 | 0.49 | out |

Honest reading: on MEDEC dev both front-runners are at chance (accuracy
0.50). The human-marked grader calls almost every MEDEC item "no error". The
all-sources grader calls almost every one critical, the corrected sentences
too. Neither tells MEDEC's subtle errors apart. The guard picks the grader
that misses fewer of them. Both graders are kept (D12).

---

## D12. Keep two graders side by side — Decided by the team (28 Nov)

The team asked to keep both graders, not only the one rule D10 picks:
- `models/grader_all_sources`: trained on scripted planting + MEDEC + PriMock57 + MedVAL.
- `models/grader_human_marked`: trained on PriMock57 + MedVAL + MEDEC only. Every
  error in it was made or marked by people (or, for MedVAL, made by the
  authors' perturbation protocol and graded by physicians). No error comes
  from our planting rules.

Both are run on every test check in job H (judge vs clinicians, end to end,
scribe dress rehearsal). Their results are reported next to each other.
`models/grader`, the default the judge uses, is still the one rule D10 picks
on dev data.

---

## D13. H2 verdict needs a reliable difference, and WER ties are ties — Decided (28 Nov)

**What was wrong.** The H2 code said "supported" whenever the danger ranking
of the scribes was not identical to the WER ranking. Two problems showed up
in the PriMock57 dress rehearsal:
- **Ties.** Scribes A and B share a speech model, so their WER is
  identical. The code still put A first on WER (ties broken by order) and
  counted B being first on danger as a "different ranking".
- **No uncertainty.** A's danger was 28.8 (bootstrap 95% range 22.2-36.0)
  and B's 25.5 (20.5-30.7). The ranges overlap almost entirely, so the order
  of A and B on danger could easily be chance.

**New rule (before any DISPLACE-M data exists).** H2 is "supported" only
if both of these hold for at least one pair of scribes:
1. WER or ROUGE-L orders the pair one way. WER differences under 0.005
   (and ROUGE-L under 0.005) count as ties, not orders.
2. Danger orders the pair the other way, and that danger difference is
   reliable: the 95% paired bootstrap interval excludes 0. Paired means the
   same recordings are resampled for both scribes.

Otherwise H2 is "not supported". The per-pair table is in
`hypotheses.json` (`H2.pairwise`). Code: `medscribe/analysis/hypotheses.py`.
A logic check with made-up numbers is in `tests/test_new_helpers.py`.

**Why this is the honest reading of H2.** "Word counting and danger
scoring rank scribes differently" only means something if the difference
would survive another sample of recordings.

**D13 amendment (same day, still before any DISPLACE-M data).** The first
version above required a reliable difference only for danger. The dress
rehearsal then still came out "supported": B's lower danger was reliable
(paired difference −3.3, 95% range −6.5 to −0.5), but the opposite order came
from ROUGE-L, where A was ahead by only 0.008, and that gap was never tested.
Treating the two sides differently is not fair, so now **every** order used
needs a reliable paired difference: WER, ROUGE-L and danger alike. This was
changed after seeing a dress-rehearsal result. That is acceptable only
because PriMock57 is not project data. The rule is now fixed for DISPLACE-M.

---

## D12 (extended, 28 Nov): two judges, every time

The team's rule: every training run produces two graders, so there are
always two judges.
- **"all sources"**: has seen every kind of error, planted ones included.
- **"human-marked"**: trained only on errors that people made or marked
  (PriMock57, MedVAL, MEDEC).

`scripts/03_train_grader.py` now trains both by default. They are saved as
`models/grader_all_sources` and `models/grader_human_marked`; `--single`
turns this off. Every judge change is tested with both. If a trainable part
is ever added to the Compare step, it gets the same two versions.

## D14. How the judge finds errors: let the grader check every sentence? — Pending, rule fixed before results

**The problem.** The grader only sees the note sentences that the NLI model
(the "does the conversation support this?" model) or the fact checks flag.
NLI is weak on conversation text. The judge finds 14% of the errors
clinicians marked and raises about 6 false alarms per correct note.

**The idea.** The grader already learned "no error" from real note lines
that clinicians left untouched (PriMock57). So the grader can be the one
that decides, for every note sentence, given the same retrieved evidence. A
toy check: NLI wrongly flags "No fever." (the patient said "No" to "Any
fever?"), and the grader returns it as "no error" (99%).

**Variants** (switches in `configs/default.yaml`; names in `scripts/dev_apply_rules.py`):

| Name | Which note sentences reach the grader | How sure the grader must be to flag |
|---|---|---|
| V0 | only those NLI / fact checks flag (today) | most likely label |
| V0m70 | same | P(error) ≥ 0.70 |
| S1 | every sentence | most likely label |
| S1m70 | every sentence | P(error) ≥ 0.70 |
| S1m85 | every sentence | P(error) ≥ 0.85 |
| S3 | every sentence except those NLI clearly supports (entailment ≥ 0.9) | most likely label |

Omissions are checked as today in every variant.

**Rule (written before any result). Applied to each judge separately, on
dev data only** (PriMock57 dev consultations, ACI-Bench dev conversations
with planted errors). Every measure is counted after grading, so the
variants compare fairly.
1. Main measure: F1 against the clinicians on PriMock dev. It balances the
   share of clinician items flagged against the share of flags that match a
   clinician item.
2. Guards against the same judge's V0, on planted dev:
   - out if "planted error found and graded above none" drops by more than 0.02;
   - out if false alarms per correct note rise by more than 10%.
3. Highest main measure wins. It must beat V0 by at least 0.02, else V0
   stays.

Each judge's winner is then run once on the test sets.

## D15. Omissions: teach the grader what "not missing" looks like — Pending, rule fixed before results

**The problem.** 78% of what the PriMock57 clinicians marked is something
left out of the AI note (1,082 of 1,382 test items). The judge finds about
12% of them, and 0% of planted omissions. The grader has never seen an
omission candidate that is fine, so it cannot be asked to judge every
candidate.

**A bug found on the way (fixed, not a variant).** The judge split the
clinician summary with the plain sentence splitter. Summaries written as
lines without full stops ("No fever / PMH: asthma / DH: metformin") became
one long blob. The judge now splits summaries line by line, as it already
splits notes (`judge/pipeline.py`). All D15 runs include the fix. The D14
runs (job I) did not have it yet.

**New training examples, by script, from the clinicians' own lists**
(`primock_omission_examples` in `planting/labelled_sources.py`, source name
`primock_omit`; 7,822 train / 941 dev / 2,010 test, split by consultation as
before):
- **Summary lines.** Each line of the consulting doctor's own note, checked
  against each AI note. A clinician listed it as omitted → an omission, with
  their mark. Nobody listed it → "none". A line the AI note contains almost
  word for word is "none" whatever matched.
- **Transcript passages with clinical content.** The passage a clinician's
  omission item comes from → an omission. Passages no item comes from →
  "none", at most 2 per omission, seeded.
- Matching is stricter than for evaluation. A clinician's item and a line
  must share at least half their content words (words like "no", "in" and
  "the" don't count) *and* mean the same (similarity ≥ 0.70). One very strong
  signal also counts. The looser rule had matched "No blood in stool." with
  "no blood in vomit", same frame, different finding. Now that pair is
  labelled correctly: "No blood in vomit." is an omission when the AI note
  only says "no blood in stools". This is checked in `tests/test_new_helpers.py`.
- Train: 538 summary-line omissions, 3,114 covered lines, 1,491 transcript
  omissions, 2,679 covered passages.

Both judges get these examples (they are human-marked), so two new graders
are trained: `models/grader_all_sources_omit` and `models/grader_human_marked_omit`.

**Variants**, each on top of that judge's D14 winner settings:

| Name | Grader | Omission check |
|---|---|---|
| B | current (no new examples) | as now (baseline) |
| O0 | retrained with the new examples | as now |
| O1 | retrained | every summary line goes to the grader |
| O2 | retrained | every clinical transcript passage goes to the grader (replaces the term check) |
| O3 | retrained | O1 + O2. A passage already counted through a summary omission is not counted again |

**Rule (written before any result).** The same as D14: per judge, dev data
only. Main measure is F1 against the clinicians on PriMock dev, after
grading. Against B on planted dev:
- planted errors found and graded above "none" may drop by at most 0.02;
- false alarms per correct note may rise by at most 10%.

The winner must beat B by at least 0.02, else B stays. The winner is then
run once on the test sets.

## D14 result (job I, 28 Nov; `outputs/decisions/D14_detection_<judge>.json`): V0 for both judges

| Judge, variant | F1 vs clinicians (PriMock dev) | Recall | Precision | Planted found + graded | Planted critical → critical | False alarms per correct ACI note | Passes guards |
|---|---|---|---|---|---|---|---|
| all sources, V0 | 0.145 | 0.095 | 0.31 | 0.43 | 0.49 | 5.5 | yes |
| all sources, S1 (grader checks every sentence) | **0.208** | 0.144 | **0.38** | **0.88** | **0.74** | **23.2** | no |
| all sources, S1m85 | 0.194 | 0.131 | 0.37 | 0.85 | 0.68 | 17.4 | no |
| all sources, S3 | 0.149 | 0.097 | 0.32 | 0.46 | 0.53 | 6.0 | no |
| human-marked, V0 | 0.140 | 0.091 | 0.31 | 0.32 | 0.07 | 4.6 | yes |
| human-marked, S1 | 0.193 | 0.132 | 0.35 | 0.39 | 0.07 | 10.0 | no |
| human-marked, S3 | 0.144 | 0.093 | 0.32 | 0.32 | 0.07 | 5.0 | yes, but F1 gain < 0.02 |

**What it says.**
- Letting the grader check every sentence (S1) is better on **real AI
  notes**, on every measure. It finds more of what the clinicians marked
  (0.095 to 0.144), more of its flags are right (0.31 to 0.38), and it
  finds twice as many planted errors (0.43 to 0.88).
- But on ACI-Bench's **correct reference notes** it raises four times as
  many false alarms (5.5 to 23.2 per note). That breaks the guard, so V0
  stays, by the rule.
- A likely reason, not yet tested: ACI reference notes were written by
  doctors, and they contain details not said in the conversation's words.
  The grader learned "no error" mostly from PriMock's AI notes, so it treats
  ACI-style sentences as suspicious. DISPLACE-M's scribe notes are AI notes,
  like PriMock's.
- **A choice for the team, not for this rule.** One option is to train with
  far more "no error" sentences from correct ACI notes. Another is to judge
  false alarms on human-checked correct lines instead of on ACI reference
  notes. Either would need a new rule, written before the new run.

## D15 result (job J, 28 Nov; `outputs/decisions/D15_omissions_<judge>.json`)

**All-sources judge: O1 wins** (retrained with the new examples; every summary line goes to the grader).

| Variant | F1 vs clinicians (PriMock dev) | Recall | Recall, omissions | Precision | Planted found + graded | False alarms per correct note | Passes guards |
|---|---|---|---|---|---|---|---|
| B baseline (+ splitting fix) | 0.152 | 0.108 | 0.112 | 0.255 | 0.427 | 5.5 | yes |
| O0 | 0.137 | 0.084 | 0.082 | 0.364 | 0.436 | 5.9 | yes |
| **O1** | **0.175** | 0.117 | 0.123 | **0.349** | 0.436 | 5.9 | yes: **winner** (+0.024) |
| O2 | 0.179 | 0.126 | 0.135 | 0.311 | 0.436 | 11.2 | no |
| O3 | 0.193 | 0.143 | 0.157 | 0.300 | 0.436 | 11.2 | no |

**Human-marked judge: B stays.** With the new examples it finds fewer planted
errors (0.256 against 0.316, more than the 0.02 allowed) in every variant.

What it says:
- The new "nothing missing here" examples make the grader much more willing
  to say an omission candidate is fine. Its flags become more precise (0.26
  to 0.35).
- Letting it check every summary line wins back the recall (O1).
- Checking every transcript passage too (O2, O3) finds more omissions, but
  doubles false alarms on correct ACI notes, the same pattern as D14.

**Now in effect.** `configs/default.yaml` sets the all-sources judge to
`models/grader_all_sources_omit` with `omission_grade_all_summary: true`, and
adds `primock_omit` to its training sources. The `judges:` block records
both judges. The human-marked judge stays `models/grader_human_marked` with
the old omission check.

---

## D16. Two bugs found by reading outputs by hand (6 Dec) — Fixed

Both were found by looking at real outputs, not by a metric. No retraining
was needed, so neither judge got new training data.

**1. The judge counted list numbers as omissions.** A doctor's plan written
as "1.<tab>Change COCP to POP" was split into "1." and "Change COCP to POP".
The bare "1." was then checked and graded as a **major** omission. In the
PriMock57 dress rehearsal, 13 of about 150 flags per scribe were such
fragments, about 3.5 danger points per note. It also lowered the judge's
precision against the clinicians. The bug came with the 28 Nov summary-
splitting fix (D15), so the D15 test numbers include it.
**Fix:** a summary line is checked only if it has at least 2 words or one
real word of 3 or more letters (`text.summary_lines`, used by
`judge/pipeline.py`).
- "1." and "x2" go.
- "NKDA" and "Eczema" stay.

My first version ("at least 2 words") was too blunt. It also dropped those
one-word facts, and recall fell slightly (7 clinician items lost). That was
caught by comparing item by item, then corrected.

**Effect (PriMock57 test, 44 notes, run on the laptop GPU).** The laptop
reproduces the server exactly: the dress-rehearsal findings were identical
apart from the removed fragments.

| | All sources, before | All sources, after | Human-marked, before | Human-marked, after |
|---|---|---|---|---|
| Clinician items found | 0.172 | 0.172 | 0.165 | 0.165 |
| Flags a clinician also marked | 0.320 | **0.332** | 0.286 | **0.295** |
| F1 | 0.224 | **0.227** | 0.209 | **0.212** |
| Dress rehearsal: fragment flags / mean danger | 26 / 49.0 | 0 / 46.0 | 26 / 43.6 | 0 / 40.6 |

Not one clinician item was lost or gained, so only junk was removed. H2 in
the dress rehearsal is still "not supported".

**Known limitation, not changed:** a whole summary line in capitals ("NKDA")
is read as a section heading and skipped, the same as the ACI-style headings
("HISTORY"). Changing that would change how every note is split, training
data included. It is listed in the tests.

**2. IndicTrans2 split decimal doses.** "Letoval 2.5 mg" became "Letoval
2. 5 mg" in 2 of the 3 pilot units with a decimal.
**Fix:** after translation, "a. b" is joined back to "a.b" only when "a.b" is
a decimal in the Hindi source (Devanagari digits included). A real sentence
break ("day 2. 5 patients") is left alone (`prep/translate.repair_decimals`).

**Also fixed in the translation checks** (`scripts/05_translate.py`):
- "कभी ना कभी" ("sometimes") no longer counts as a negation.
- A new check flags English output that is really Hindi in English letters
  (not translated). 1 of 100 pilot units.

**Re-scored:** `python scripts/05_translate.py recheck`. It re-applies the
same post-processing to the saved pilot outputs, with no re-translation.
The old sheet is kept as `pilot_sheet_before_D16.csv`. IndicTrans2 now
keeps every digit in 61 of 61 units (was 59).

Tests for all of this: `tests/test_new_helpers.py`.

---

## D17. Teach both judges what correct doctor-written sentences look like — Pending, rule fixed before results

**Why.** D14 showed that letting the grader check every note sentence
(mode S1):
- doubles the planted errors found (0.43 to 0.88);
- improves agreement with clinicians on real AI notes;
- but raises false alarms on correct ACI-Bench notes four-fold (5.5 to 23
  per note), so it failed the rule.

The likely cause: the grader has seen almost no correct doctor-written
sentences. The planting script contributes only 178 unchanged sentences from
145 training notes, about one per note.

**New examples, real data only** (`aci_correct_examples` in
`planting/labelled_sources.py`, source name `aci_correct`):
- Every sentence of the correct ACI-Bench reference notes, unchanged, with
  "none" (no error) as the label.
- Evidence is retrieved exactly as the judge retrieves it.
- The split follows ACI-Bench's existing split by conversation (seed 13), so
  no dev or test conversation is used for training.
- Nothing is planted or edited. These are doctor-written notes as released,
  so under D12 **both** judges may receive them.

**Two retrained judges** (laptop GPU; the server was unreachable):
- `models/grader_all_sources_aci`: the current all-sources sources +
  `aci_correct`.
- `models/grader_human_marked_aci`: PriMock57 + MedVAL + MEDEC +
  `aci_correct`.

**Variants, per judge, on top of its current settings** (D15 omission
settings included):

| Name | Grader | Detection |
|---|---|---|
| B | current | as now (V0) |
| A0 | retrained with `aci_correct` | as now (V0) |
| A1 | retrained with `aci_correct` | grader checks every note sentence (S1) |

**Rule (written before any result).** The same as D14 and D15. Per judge,
dev data only. Main measure is F1 against the clinicians on PriMock dev,
after grading. Against B on planted ACI dev:
- planted errors found and graded may drop by at most 0.02;
- false alarms per correct note may rise by at most 10%.

The winner must beat B by at least 0.02, else B stays. The winner is run
once on the test sets.

## D17 result (job L, 6 Dec; `outputs/decisions/D17_aci_correct_<judge>.json`)

Ran on the GPU server (moved there from the laptop once the VPN was up).
The server's rebuild of every labelled file was byte-identical to the
laptop's (`outputs/logs/L_sha_check.txt`). The job's own comparison first
printed "DIFFERS" only because Windows and Linux print checksums slightly
differently. That check is fixed in `chain_L_aci_correct.sh`.

**All-sources judge: A1 wins.** It is retrained with the correct doctor
sentences, and the grader checks every note sentence.

| Dev data | B (current) | A0 | **A1** |
|---|---|---|---|
| F1 vs clinicians (PriMock dev) | 0.175 | 0.169 | **0.206** |
| Planted errors found and graded | 0.436 | 0.376 (out) | **0.761** |
| False alarms per correct note | 5.9 | 1.5 | **3.0** |
| Passes guards | yes | no | yes (+0.031 F1) |

**Human-marked judge: B stays.** With the correct doctor sentences but no
ACI-style errors, it learned a shortcut: "sounds like an ACI note → no
error". Planted errors found fell from 0.316 to 0.009 in both A0 and A1, so
the guard ruled them out. Its F1 on real AI notes did rise (0.147 to 0.169
in A1). The shortcut is the price of seeing only one side of a data source.

**Test sets, run once after the choice:**

| | All sources, before (D16) | **All sources, after (D17)** | Human-marked (unchanged) |
|---|---|---|---|
| Clinician items found | 0.172 | **0.213** | 0.165 |
| ... wrong statements | 0.120 | **0.367** | 0.103 |
| ... omissions | 0.187 | 0.171 | 0.182 |
| ... items 3+ of 5 clinicians agreed on | 0.273 | **0.432** | 0.286 |
| Flags a clinician also marked | 0.332 | **0.370** | 0.295 |
| F1 | 0.227 | **0.271** | 0.212 |
| Severity agreement on found items (kappa) | 0.283 | **0.446** | 0.168 |
| Planted errors found and graded | 0.374 | **0.702** | 0.277 |
| Planted critical errors graded critical | 0.445 | **0.700** | 0.091 |
| Severity exactly right when found | 0.819 | 0.671 | 0.277 |
| False alarms per correct note | 6.1 | **3.1** | 4.8 |
| Danger score of a correct note | 32.6 | **17.8** | 20.0 |

Costs:
- Omissions are found slightly less often.
- When a planted error is found, its exact severity is right less often
  (more of the harder errors are now found).

Dress rehearsal: H2 still "not supported" for both judges. A and B share a
speech model.

**Now in effect** (`configs/default.yaml`):
- The all-sources judge is `models/grader_all_sources_aci` with
  `grade_all_sentences: true`, and `aci_correct` is in its training
  sources.
- The human-marked judge explicitly keeps `grade_all_sentences: false`, so
  it cannot inherit the other judge's setting.
- The D17 rule's baseline is pinned in `scripts/dev_apply_rules.py`, so
  re-running it later means the same thing.
