# MedScribe Audit

Tests AI medical scribes by **how dangerous** their mistakes are, not only by
how many words they get wrong. Course project, Computing for Medicine, IIIT
Delhi, Group 24.

Research question: *Is the scribe with the fewest word errors also the safest one?*

**Status (28 Nov 2026):** code for every step is written and has run on the
college GPU server. The grader is trained on human-marked errors (PriMock57,
MedVAL, MEDEC) plus scripted planted errors. It has been tested against
clinicians' marks on real AI notes. All five scribes' speech models ran on
real Hindi clips, and the translation pilot ran. **Nothing has run on
DISPLACE-M yet**: access has not been requested (draft in
`docs/DISPLACE_ACCESS_REQUEST.md`), so there are no results for H1-H3.
- `docs/RESULTS_SO_FAR.md`: what was measured.
- `docs/DECISIONS.md`: every decision, with its reason.
- `docs/DESIGN.md`: the method and the changes from the brief.
- GPU server jobs: `scripts/server/`.

## Folder map

```
configs/default.yaml           all settings (models, thresholds, splits)
configs/severity_rules.yaml    severity rules + danger-sign list  <- severity-rules role owns this (DRAFT)
medscribe/                     the code
  data/        loaders for ACI-Bench, MEDEC, PriMock57, DISPLACE-M (adapter, untested)
  prep/        QA units, translation, WER text normalisation
  scribe/      speech-to-text (Whisper, IndicConformer, Parrotlet) and note-writer
  planting/    error planting for grader training (38 operators, real ASR confusions)
  train/       grader fine-tuning and evaluation
  judge/       Extract (NER + ConText), Compare (retrieval + NLI + fact checks), Grade
  analysis/    H1, H2, H3
scripts/00..08 one script per step (run in order)
notebooks/     full run on a 16 GB GPU (Colab / university server)
docs/          design notes, results so far, access request draft
```

## Setup (Windows laptop, done already in `.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python scripts\00_download_open_data.py --smoke
```

Model files go to `.hf_cache/` inside the project (set in `medscribe/__init__.py`).

## Run order

| Step | Command | Runs on |
|---|---|---|
| word lists + real ASR confusions | `python scripts/01_build_lexicons.py` | laptop |
| planted training data | `python scripts/02_build_planted.py` | laptop |
| train grader (+ leave-one-family-out) | `python scripts/03_train_grader.py --lofo` | laptop |
| judge test on planted notes | `python scripts/04_eval_judge_end_to_end.py` | laptop |
| translation pilot / full / spot-check | `python scripts/05_translate.py pilot` | 16 GB GPU (gated models) |
| scribes | `python scripts/06_run_scribes.py --dataset displace-m` | 16 GB GPU |
| judge the notes | `python scripts/07_judge_notes.py --dataset displace-m` | either |
| scores, H1, H2, reviewer sheet, H3 | `python scripts/08_score_and_test.py --dataset displace-m` | either |

Laptop smoke test on English stand-in data (PriMock57, acted consultations):

```powershell
.\.venv\Scripts\python scripts\06_run_scribes.py --dataset primock57 --ids day1_consultation01 --scribes S --smoke --asr-language en
.\.venv\Scripts\python scripts\07_judge_notes.py --dataset primock57 --scribes S --ids day1_consultation01
.\.venv\Scripts\python scripts\08_score_and_test.py --dataset primock57 --scribes S
```

## Things only a person can do

1. Send the DISPLACE-M access request (draft ready).
2. ~~Accept the IndicConformer / IndicTrans2 terms; log in on the GPU machine.~~ Done 28 Nov.
3. ~~Decide on Parrotlet-a as scribe E.~~ Decided 28 Nov: yes, research scoring only (`docs/DECISIONS.md` D2).
4. Severity-rules role: check `configs/severity_rules.yaml`, especially the danger-sign list.
5. Hindi speaker: translation pilot sheet `outputs/translation/pilot_sheet.csv` (start with rows where
   `auto_translators_disagree_on_medicine` is True), then the 20-excerpt spot-check.
6. Medical reviewer: H3 review sheet (about 50 notes).

## Licences of what we use

ACI-Bench CC BY 4.0 · MEDEC CC BY 4.0 · PriMock57 CC BY 4.0 · Eka ASR eval MIT ·
Whisper Apache-2.0 · Qwen2.5 Apache-2.0 · Llama 3.1 Community Licence ·
IndicConformer MIT (gated) · IndicTrans2 MIT (gated) · biomedical-ner-all Apache-2.0 ·
BiomedBERT MIT · Parrotlet-a HAI-DEF terms · Phi-4 MIT (judge statement test, off by default) ·
DISPLACE-M: organisers' consent needed. Exact model versions: `configs/model_revisions.yaml`.
