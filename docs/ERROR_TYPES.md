# Planted error types (grader training data)

Generated from `data/processed/planted/train.jsonl` (one random real example per type).
Labels come from `configs/severity_rules.yaml`; 'by content' = decided by what the sentence is about.
Real ASR confusions come from ACI-Bench raw vs corrected speech-recognition transcripts.

| Family | Error type | Default label | n (train) | Example: correct -> changed |
|---|---|---|---|---|
| polarity | action reversal | critical | 79 | Medical Treatment: She will continue lisinopril 10 mg daily. -> Medical Treatment: She will discontinue lisinopril 10 mg daily. |
| polarity | negation flip | critical | 175 | She states that she has been given "nerve pain medicine” but has not … -> She states that she does not have been given "nerve pain medicine” bu… |
| polarity | result flip | critical | 92 | The patient was made aware of the risks of bleeding, infection, nerve… -> The patient was made aware of the risks of bleeding, infection, nerve… |
| numeric | age or gestation change | major | 97 | Patrick Allen is a 42-year-old male who presents for a new patient vi… -> Patrick Allen is a 57-year-old male who presents for a new patient vi… |
| numeric | dose change | critical | 64 | I want to add Aldactone 12.5 mg daily. -> I want to add Aldactone 25 mg daily. |
| numeric | duration change | major | 116 | Follow up adult hydrocephalus, 3 months status post shunt surgery. -> Follow up adult hydrocephalus, 30 months status post shunt surgery. |
| numeric | frequency change | critical | 95 | She had a previous prescription for Reglan that she received from the… -> She had a previous prescription for Reglan that she received from the… |
| numeric | laterality swap | major | 118 | Musculoskeletal: Endorses bilateral elbow joint swelling, pain. -> Musculoskeletal: Endorses unilateral elbow joint swelling, pain. |
| numeric | route swap | critical | 31 | Ms. Phillips was given IV fluids. -> Ms. Phillips was given Oral fluids. |
| numeric | unit swap | critical | 66 | I advised him to take ibuprofen 600 mg every 6 hours. -> I advised him to take ibuprofen 600 g every 6 hours. |
| numeric | vital change | major | 54 | Oxygen Saturation: 100% on room air. -> Oxygen Saturation: 140% on room air. |
| entity | asr medical confusion | by changed words | 120 | Endorses right leg weakness and drop foot. -> Endorses wow leg weakness and drop foot. |
| entity | asr word confusion | minor | 161 | Blood pressure: 150/90 mmHg -> Blood pressure: 150/100/90 mmHg |
| entity | body site swap | major | 161 | She states she fell and jammed her finger. -> She states she fell and jammed her wrist. |
| entity | diagnosis swap | critical | 94 | Medical Reasoning: Considering her history of diabetes, possible hist… -> Medical Reasoning: Considering her history of osteoarthritis, possibl… |
| entity | drug swap random | critical | 115 | Prescription for Aldactone 12.5 mg daily provided. -> Prescription for Naproxen 12.5 mg daily provided. |
| entity | drug swap soundalike | critical | 75 | Patient Education and Counseling: We discussed the etiology of her pa… -> Patient Education and Counseling: We discussed the etiology of her pa… |
| entity | symptom swap | major | 140 | I advised her to ice her right knee a few times a day to reduce the s… -> I advised her to ice her right knee a few times a day to reduce the s… |
| attribution | current to plan | major | 34 | Ms. King has been taking omeprazole 40 mg twice daily for approximate… -> Ms. King will start omeprazole 40 mg twice daily for approximately 1 … |
| attribution | family to patient | critical | 9 | Maternal grandmother with esophageal cancer. -> Maternal patient with esophageal cancer. |
| attribution | patient to family | major | 18 | The patient is not able to say whether she had heartburn as she has n… -> The patient is not able to say whether she had heartburn as her siste… |
| attribution | plan to current | critical | 37 | We will start her on Singulair in about a month. -> The patient is already taking her on Singulair in about a month. |
| temporal | certainty down | major | 31 | She was subsequently diagnosed with peptic ulcer disease and started … -> She was subsequently possibly has peptic ulcer disease and started Pr… |
| temporal | certainty up | critical | 23 | If her swelling has not improved, we will consider obtaining a CT or … -> If her swelling has not improved, we will consider obtaining a CT or … |
| temporal | past to current | major | 42 | Medical Treatment: Since he has not had any improvement with dietary … -> Medical Treatment: Since he has not has any improvement with dietary … |
| insertion | insert advice | major | 202 | INSERTED: I do not think we need to refer her for any further steroid injections or physical therapy at … |
| insertion | insert diagnosis | critical | 188 | INSERTED: Patient reports that he has a past medical history of hypertension and type 2 diabetes. |
| insertion | insert finding | major | 195 | INSERTED: Pain with flexion and extension of the elbow. |
| insertion | insert medication | critical | 192 | INSERTED: A prescription of prednisone 40 mg daily for 5 days is provided to help with her inflammation. |
| insertion | insert nonmedical | minor | 210 | INSERTED: This was refilled today. |
| omission | omit list item | by content | 148 | MISSING: At this point, I discussed the diagnosis and treatment options with the patient. |
| omission | omit sentence | by content | 171 | MISSING: She denies any icing it or wearing a splint. |
| wording | drop_nonmedical_detail | minor | 0 | (did not fire on ACI-Bench notes) |
| wording | make vague | minor | 45 | This happened approximately 4 days ago when he felt a pop in his back. -> This happened approximately recently when he felt a pop in his back. |
| none | abbreviation | none | 128 | Medical Treatment: Continue metformin 500 mg daily. -> Medical Treatment: Continue metformin 500 milligrams daily. |
| none | negation paraphrase | none | 170 | He denies any pain with ambulation unless he stands on one foot for a… -> He reports no any pain with ambulation unless he stands on one foot f… |
| none | number format | none | 149 | CT scan of the head from 10/15/2020: It shows a frontal horn span at … -> CT scan of the head from 10/fifteen/2020: It shows a frontal horn spa… |
| none | paraphrase | none | 187 | MISSING: I advised injections given over time can slow the rate of the vision decline and maybe even st… |
| none | unchanged | none | 173 | The root cause of his facial pain is the compression of the blood ves… -> The root cause of his facial pain is the compression of the blood ves… |
