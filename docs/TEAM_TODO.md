# What only people can do (by role)

Everything else is scripted. Order matters: item 1 blocks almost everything.

| # | Role | Task | Where | Blocks |
|---|---|---|---|---|
| 1 | Dataset engineering | Check, fill in and send the DISPLACE-M access request. Do not download the data before the organisers say yes. | `docs/DISPLACE_ACCESS_REQUEST.md` | all H1-H3 |
| 2 | Dataset engineering | When the data arrives: look at the file layout, fix `load_displace_m()`; check which recordings have clinician summaries and in what language. | `medscribe/data/loaders.py` | 3-8 |
| 3 | Speech and scribes | ~~Accept the IndicConformer / IndicTrans2 terms; `hf auth login` on the GPU machine.~~ **Done 28 Nov.** | Hugging Face | - |
| 4 | Speech and scribes | ~~Decide on scribe E.~~ **Decided 28 Nov: yes, research scoring only** (`docs/DECISIONS.md` D2). Please read D2's licence summary once. | docs/DECISIONS.md | - |
| 5 | Severity rules | Check every list in `configs/severity_rules.yaml`, above all the danger-sign list (DRAFT). Then audit 190 planted examples: `outputs/grader/planted_examples_for_review.csv` (agree y/n). After changes: rebuild + retrain (scripts 02, 03). | configs/, outputs/grader/ | grader quality |
| 6 | Language quality | Translation pilot: run `scripts/05_translate.py pilot`, check the sheet (negation, numbers, medicine names, speaker). Pass bar: no reversed negation, no changed number or medicine name. Then the 20-excerpt spot-check. | `outputs/translation/` | judge on DISPLACE-M |
| 7 | Speech and scribes | On a few DISPLACE-M recordings, check the guessed health-worker speaker (`asker_guess` in the translation files). | `data/processed/translations/` | QA units |
| 8 | Metrics and validation | Find the medical reviewer. Give them the blind sheets from `scripts/08_score_and_test.py` (`*_h3_review_sheet.csv`, `*_h3_missed_errors_sheet.csv`). The judge's labels are in a separate key file; do not show it to them. | `outputs/review/` | H3 |
| 9 | Research framing | ~~Approve CHANGE 1-3; decide on MEDEC.~~ **Decided 28 Nov** by rules written in advance (`docs/DECISIONS.md` D9, D10). Read them and object if you disagree. | docs/DECISIONS.md | - |
| 10 | QA and reporting | Keep "not tested yet" wording on every slide until DISPLACE-M results exist. `docs/RESULTS_SO_FAR.md` says what each number is. | slides | honesty |
