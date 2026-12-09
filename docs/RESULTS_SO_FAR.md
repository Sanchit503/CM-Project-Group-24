# Results so far (updated 6 December 2026)

**Read this first.** None of these numbers are project results. DISPLACE-M
has not been requested yet, so H1, H2 and H3 are **not tested**. Everything
below checks that the tools work, on English stand-in data (ACI-Bench,
PriMock57, MEDEC, MedVAL) and on Eka Care's Hindi clips. Every number was
produced by the code in this folder, mostly on the GPU server. The file that
holds each number is named. Every choice was made on **development** data by
a rule written down first (`docs/DECISIONS.md`). Test sets were run once,
after the choices.

What changed since 27 Nov, in one paragraph: PriMock57's clinician marks had
been read the wrong way. Their "critical" is a lower bar than ours. Fixing
that changed the grader's behaviour more than anything else (D1, D1b). The
other changes:
- Two graders are kept side by side, at the team's request (D12).
- The brief's backup for the Compare step (rewriting conversation as plain
  statements) was built and tested on dev data. It did not pass the rule, so
  it is off (D11).
- The H2 test now needs differences that hold up statistically (D13).
- All three Hindi speech models ran.
- The translation pilot ran and found two real problems.

---

## 1. How the training errors are made (no hand editing)

| Source | Errors made by | Severity marked by | Examples (train) |
|---|---|---|---|
| PriMock57 human evaluation | 10 note-writing AI models | 5 GPs: `!` critical / `-` non-critical | 11,824 |
| MedVAL-Bench (open copy) | the authors' perturbation protocol | physicians: risk grade 1-4 | 720 |
| MEDEC-MS | doctors inserted one error per text | the brief: all critical | 2,438 |
| Planted in ACI-Bench notes | our program: 38 change rules, seed 13 | rules file `configs/severity_rules.yaml` | 4,205 |

Every example comes out of a script (`scripts/02_build_planted.py`,
`scripts/02b_build_labelled.py`). The server rebuilt the human-labelled set
and it was identical, field for field, to the laptop build.

How PriMock's marks become labels (D1, D1b): their "critical" means "would
lead to medico-legal liability", and 77-78% of their items carry it. For
training, `!` = major or critical and `-` = minor. Rule D1b chose this
reading on dev data from four candidates.

---

## 2. The severity grader (BiomedBERT, fine-tuned)

File: `outputs/grader/summary.md`, per-run `outputs/grader/<run>/metrics.json`.

**Final grader = all four sources** (`models/grader` = `models/grader_all_sources`).
Rule D10 chose it on dev data. Each leave-one-out version failed its safety
guard.

Each test set below was never used for any choice. The columns are
accuracy, critical recall (share of truly critical errors graded critical),
share of real errors graded "no error", and share graded critical.

| Test set | n | All sources | Human-marked only |
|---|---|---|---|
| ACI-Bench planted (our errors) | 1,189 | 0.78 / 0.80 / 0.08 / 0.39 | 0.26 / 0.13 / 0.48 / 0.11 |
| MEDEC-MS (doctors' errors + corrections) | 622 | 0.53 / 0.87 / 0.13 / 0.87 | 0.50 / 0.02 / 0.98 / 0.02 |
| PriMock57 (clinician-marked, real AI notes) | 3,138 | 0.81 / - / 0.14 / 0.14 | 0.84 / - / 0.13 / 0.06 |
| MedVAL (physician-graded) | 223 | 0.82 / 0.00 / 0.11 / 0.06 | 0.80 / 0.14 / 0.11 / 0.01 |

On PriMock, accuracy uses what the clinicians' marks imply on our scale:
`!` = major or critical, `-` = minor or major. "-" = no exact-critical items.
MedVAL's test set has only 7 single-error critical items, so its critical
recall is very uncertain.

**What this says, in plain words**
- On real errors in real AI notes (PriMock), both graders mostly agree with
  what the clinicians' marks allow (0.81 / 0.84).
- **MEDEC is not learned.** Both graders are at chance. The all-sources
  grader calls almost every MEDEC sentence critical, the corrected ones too.
  The human-marked one calls almost all "no error". MEDEC's errors need
  medical reasoning that a BERT-size classifier does not pick up.
- **Without the planted errors the grader loses severity.** The
  human-marked grader grades 94% of the judge's flags "major" (section 3).

**Is the grader "too narrow"? (leave-one-family-out)** Train without one
whole family of planted errors, then test on that family. Two training
rounds per run, so this is a strict test.

| Family left out | n | Accuracy when never seen | Main grader, same items |
|---|---|---|---|
| polarity (yes/no flipped) | 101 | 0.15 | 0.70 |
| numeric (dose, number) | 202 | 0.32 | 0.85 |
| entity (drug, symptom swapped) | 241 | 0.51 | 0.81 |
| attribution (whose problem) | 22 | 0.18 | 0.91 |
| temporal (past / now / plan) | 26 | 0.15 | 0.39 |
| insertion (invented fact) | 266 | 0.71 | 0.87 |
| omission (left out) | 85 | 0.09 | 0.53 |

Plain reading: **the brief's worry is confirmed.** A family the grader never
saw is graded badly, except invented facts and swapped names. Real scribes
will make kinds of errors nobody planted, so the medical reviewer check (H3)
is essential, not optional.

**History, so the numbers can be traced:**
- v1 (27 Nov): planted + MEDEC.
- v2: PriMock's `!` read as critical. It called 82-92% of real findings
  critical.
- v3: `!` read as major or critical. It called 87% of real PriMock errors
  "major". Both are kept in `models/` on the server, with their results in
  `outputs/grader/main_v2`, `main_v3_overlap` and `summary_v2.md`.

---

## 3. Judge vs clinicians on real AI notes (PriMock57 test)

44 notes by 10 AI models for the 11 test consultations, with 1,382 distinct
items marked by 5 GPs. The judge runs in full: Extract, Compare, Grade.
Files: `outputs/judge_eval/judge_vs_clinicians_final*.json`.

| Measure | All sources | Human-marked only | Rule-only grader | Two clinicians compared |
|---|---|---|---|---|
| Share of clinician items the judge flags | 0.12 | 0.12 | 0.14 | 0.32 |
| Same, counting findings before grading | 0.14 | 0.14 | 0.14 | - |
| Share of judge flags a clinician also marked | 0.29 | 0.29 | 0.30 | - |
| Judge flags per note (clinicians: 31 items) | 8.7 | 8.7 | 10.8 | - |
| Flags: minor / major / critical | 16 / 73 / 11% | 1 / 94 / 5% | 34 / 38 / 29% | - |
| Severity agreement on found items, kappa | **0.26** | −0.01 | 0.02 | 0.23 |

Kappa: 0 = chance, 1 = perfect. For the judge it compares its "major or
worse" with the clinicians' `!`; between clinicians it compares `!` with `!`.

**Plain reading**
- **Finding errors is the weak step, not grading them.** Compare finds 14%
  of what clinicians marked. Two clinicians agree on only 32% of each
  other's items, so the ceiling is low, but 14% is still well below it.
- **On the errors it finds, the final grader agrees with the clinicians
  about severity about as well as they agree with each other** (0.26 vs
  0.23). The human-marked grader and the rule-only grader do not (kappa
  about 0).

---

## 4. Judge on planted errors (ACI-Bench test, 41 notes, 238 planted errors)

File: `outputs/judge_eval/end_to_end_final*.json`. One error at a time is put
into a correct note; the correct note on its own shows the false alarms.

| Measure | All sources | Human-marked | v2 grader (27 Nov) |
|---|---|---|---|
| Planted errors found | 39.5% | 39.5% | 39.5% |
| Severity right, when found | 84% | 28% | 87% |
| Critical errors found and graded critical | 44% | 9% | 46% |
| False alarms per CORRECT note | 6.5 | 4.8 | 6.5 |
| ... of which graded critical (all 41 notes) | 78 | 34 | 107 |
| Danger score of a correct note | 28 | 20 | 35 |

Found well: invented medicine, drug swaps, invented diagnosis. Found badly:
whole sentence left out (0%), time / certainty changes (0%), frequency.
Finding errors does not depend on the grader, so the first row is the same
for all three.

---

## 4b. Improving the judge, evening of 28 Nov (D12, D14, D15)

The team asked for two judges at all times. Each is trained or tuned in two
versions: one on all error types, one only on errors people marked. Three
changes were tried, each chosen on dev data by a rule written first:

- **D14: let the grader check every note sentence** instead of only those
  the NLI model flags. Not adopted.
  - It is better on real AI notes: F1 0.145 to 0.208, and its flags are
    right more often.
  - It finds twice as many planted errors (0.43 to 0.88).
  - But it raises four times as many false alarms on ACI-Bench's correct
    reference notes (5.5 to 23 per note), which breaks the guard. A choice
    for the team, explained in D14.
- **Bug fixed: clinician summaries were split wrongly.** Summaries written
  as lines without full stops became one long "sentence", so the omission
  check compared whole blocks of a note at once. They are now split line by
  line.
- **D15: teach the grader what "nothing missing here" looks like.** New
  examples, made by script from the PriMock57 clinicians' omission lists:
  - summary lines they did or did not list as missing;
  - transcript passages their items came from, and passages none came from.

  The all-sources judge, retrained with them and checking every summary
  line, won on dev. The human-marked judge did not gain (it lost planted
  errors), so it stays as it was.

**Test sets, run once after the choices** (files `outputs/judge_eval/*_test_*_D15.json`):

| | All-sources judge, before | **All-sources judge, now** | Human-marked judge, now |
|---|---|---|---|
| Clinician items found (PriMock test) | 0.116 | **0.172** | 0.165 |
| ... omissions | 0.118 | **0.187** | 0.182 |
| ... wrong statements | 0.110 | 0.120 | 0.103 |
| Share of flags a clinician also marked | 0.292 | **0.320** (0.332 after D16) | 0.286 (0.295 after D16) |
| F1 | 0.167 | **0.224** (0.227 after D16) | 0.209 (0.212 after D16) |
| Severity agreement on found items (kappa) | 0.26 | **0.28** | 0.17 |
| Planted errors found and graded (ACI test) | 0.370 | 0.374 | 0.277 |
| Planted critical errors graded critical | 0.436 | 0.445 | 0.091 |
| False alarms per correct note | 6.5 | 6.1 | 4.8 |
| Danger score of a correct note | 28.0 | 32.6 | 20.0 |

For comparison, two clinicians agree on 32% of each other's items.

**6 Dec: two bugs fixed (D16).**
- The judge was counting bare list numbers ("1.", "2.") in the doctor's
  summary as major omissions: 26 junk flags in the dress rehearsal.
- IndicTrans2 wrote "2.5 mg" as "2. 5 mg".

After the fixes the judges find exactly the same clinician items (recall
unchanged). Their flags are a little more often right (0.320 to 0.332;
0.286 to 0.295), and dress-rehearsal danger scores drop by about 3 points
per note. The translation pilot now keeps every digit in all 61 units that
have one. Numbers in brackets above are after D16. Files:
`outputs/judge_eval/*_test_*_D16.json`, `outputs/translation/pilot_auto_checks.json`.

Plain reading:
- The all-sources judge now finds about half again as many of the
  clinicians' items (0.116 to 0.172), and its flags are slightly more often
  right.
- Much of that gain is the bug fix: the human-marked judge got it too and
  rose from F1 0.164 to 0.209 with no retraining.
- Wrong statements in notes are still found rarely (12%). That is where
  D14's idea would help, if the team accepts more false alarms on
  doctor-written notes.
- Re-running the judge gives identical numbers: job I's test runs matched
  job H's exactly.

Dress rehearsal with the new judges (PriMock57 scribes A, B): H2 is still
"not supported" for both judges, because A and B share a speech model.
Mean danger: A 51.8 and B 46.1 (all sources); A 45.5 and B 41.7
(human-marked). Scores are higher than before because more omissions are
found.

---

## 4c. 6 Dec: teaching the judge what correct doctor sentences look like (D17)

The idea of letting the grader check every note sentence (D14) had failed
only because of false alarms on correct, doctor-written ACI notes. The
grader had seen about one correct ACI sentence per note.

New examples, real data only: every sentence of the correct ACI-Bench
training notes, unchanged, labelled "no error". Both judges were retrained
with them and compared on dev data by a rule written first.
- **All-sources judge: adopted.** It now checks every sentence.
- **Human-marked judge: not adopted.** Having seen only correct ACI
  sentences and never wrong ones, it learned "sounds like an ACI note → no
  error" and missed almost all planted errors.

**Test sets, run once after the choice** (files `outputs/judge_eval/*_test_*_D17.json`):

| | All-sources judge, before | **All-sources judge, now** | Human-marked judge |
|---|---|---|---|
| Clinician items found (PriMock57 test) | 0.172 | **0.213** | 0.165 |
| ... wrong statements | 0.120 | **0.367** | 0.103 |
| ... omissions | 0.187 | 0.171 | 0.182 |
| ... items 3+ of 5 clinicians agreed on | 0.273 | **0.432** | 0.286 |
| Flags a clinician also marked | 0.332 | **0.370** | 0.295 |
| F1 | 0.227 | **0.271** | 0.212 |
| Severity agreement on found items (kappa; clinicians among themselves: 0.23) | 0.28 | **0.45** | 0.17 |
| Planted errors found and graded (ACI test) | 0.374 | **0.702** | 0.277 |
| Planted critical errors graded critical | 0.445 | **0.700** | 0.091 |
| False alarms per correct note | 6.1 | **3.1** | 4.8 |

Plain reading:
- The all-sources judge now finds **three times as many wrong statements**,
  and **70% of planted errors** (was 37%).
- It raises **half as many false alarms** on correct notes.
- On the items it finds, it agrees with the clinicians about severity
  better than they agree with each other.
- The costs: slightly fewer omissions found, and the exact severity of a
  found planted error is right less often (67%, was 82%).

---

## 5. Rewriting the conversation as plain statements (dev data only; D11)

The brief's backup for Compare. An LLM (Microsoft Phi-4, which writes none
of the scribes' notes) rewrites each question-answer pair as short
statements ("The patient has no fever."). Tested on PriMock dev
consultations and ACI-Bench dev conversations.

| Variant | F1 vs clinicians | Planted found | Findings per correct note |
|---|---|---|---|
| V0 today's judge | 0.169 | 0.444 | 8.5 |
| V3 statements replace noisy evidence | 0.205 | 0.444 | 12.0 |
| V5 statements, old omission check | 0.163 | 0.444 | **6.9** |

F1 balances finding what the clinicians marked against flagging only what
they marked.

- Statements reduce false "not supported" findings on note sentences: 146
  down to 112.
- Statements used to find omissions double the omissions found, but add
  many findings on correct notes (32 to 139).
- By the rule fixed in advance, no variant won, so **statements are off**.
- V5 cuts false findings by 19% without missing more planted errors. It is
  the one to revisit if the team values fewer false alarms over matching
  the clinicians' lists.

A side finding: questions on their own were being used as evidence ("Any
fever?" "supported" "patient has fever"). Removing them changed nothing
measurable (V1 = V0).

---

## 6. Dress rehearsal of H1 / H2 on PriMock57 (scribes A and B)

Scribes A (Whisper + Llama 3.1 8B) and B (Whisper + Qwen2.5 7B) on the 11
PriMock57 test consultations. These are acted English consultations, so
this only checks the machinery. Files: `outputs/results/primock57*/hypotheses.json`.

| Grader | Flags: critical / major / minor | Mean danger A | Mean danger B |
|---|---|---|---|
| All sources (final) | 20 / 123 / 29 | 28.8 | 25.5 |
| Human-marked only | 4 / 159 / 1 | 23.9 | 23.2 |
| v2 (27 Nov) | 153 / 5 / 17 | 77.2 | 64.8 |

- **H1:** not tested. Only 6 low-WER notes; the test needs at least 10.
- **H2: not supported**, with every grader. A and B share a speech model,
  so their word error rate is identical (a tie). Their ROUGE-L gap (0.008)
  is not reliable: the 95% interval is −0.03 to +0.05. H2 now needs a
  reliable difference in every ranking it uses (D13). Before that fix the
  script had said "supported", which was an artefact.

---

## 7. Hindi speech models (development check, Eka Care Hindi clips)

The same 320 real clips (30 s or shorter) for every model. Normalised word
error rate (WER), lower is better. File: `outputs/dev_checks/hindi_wer_<model>.json`.

| Speech model | All | Conversation clips | Narration clips | Character error rate |
|---|---|---|---|---|
| Whisper large-v3 (scribes A, B) | 0.466 | 0.583 | 0.390 | 0.271 |
| IndicConformer, CTC | 0.279 | 0.331 | 0.245 | 0.161 |
| IndicConformer, RNNT (scribes C, D; D7) | 0.275 | 0.321 | 0.246 | 0.166 |
| Parrotlet-a 2.5 Pro (scribe E; D2) | 0.235 | 0.199 | 0.259 | 0.179 |

Caution: the clips come from Eka Care, which also made Parrotlet, so its
score may be flattering. DISPLACE-M is the fair test.

---

## 8. Translation pilot (100 Eka Hindi units; D8)

IndicTrans2 1B vs the LLM (Qwen2.5 7B). Scripted checks only; the
Hindi-speaking checker decides. Files: `outputs/translation/pilot_sheet.csv`,
`pilot_auto_checks.json`.

| Check | IndicTrans2 | LLM |
|---|---|---|
| Every digit kept (61 units) | 96.7% | 98.4% |
| Negation word present when the Hindi has one (21 units) | 90.5% | 95.2% |
| Codes leaking into the English | 0% | 0% |

- **The LLM changed a medicine name.** The Hindi says rebamipide; the LLM
  wrote "rabeprazole", a different drug. IndicTrans2 kept it. By the brief's
  pass bar this fails the LLM, once the checker confirms it.
- In 55 units the two translators name different medicines. Most are
  spelling variants of Indian brand names; some are real changes. The
  checker should start with those rows.
- Fixed on the way: IndicTrans2 damaged dotted Hindi letters (11 of 100
  outputs, for example "f093Cheel"). Fixed with Unicode NFC normalisation.

---

## 9. What this means for the project

1. **The grader is usable for severity**, on the errors that get found:
   clinician-level agreement on PriMock, 84% right on planted errors. It
   still fails on error types it never saw (section 2), and that is what H3,
   the medical reviewer, must catch.
2. **Finding errors (Compare) is much better, but still the weak part** (section 4c):
   - the all-sources judge finds 21% of the clinicians' items (12% on 28 Nov),
     37% of their wrong statements and 70% of planted errors;
   - it raises about 3 false alarms per correct note (6 before).

   Two clinicians agree on only 32% of each other's items, so the ceiling
   is low, but there is still a gap to close.
3. **Speech:** the Indian models cut Hindi WER roughly in half compared
   with Whisper. That gives H1 and H2 real variety between scribes on
   DISPLACE-M.
4. **Translation:** IndicTrans2 is ahead on the one check that matters most
   (medicine names). The decision waits for the Hindi checker.
5. **Blocking everything: the DISPLACE-M access request** (`docs/DISPLACE_ACCESS_REQUEST.md`).
