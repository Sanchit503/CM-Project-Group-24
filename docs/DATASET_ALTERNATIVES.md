# Can we use another dataset instead of DISPLACE-M? (searched 6 Dec 2026)

**Short answer: no public dataset can replace DISPLACE-M for the actual test.**
The best route is still DISPLACE-M itself: ask its organisers for late
research access. Several other datasets are useful for development, but
not as test data.

## What the test data must have (from the brief)

1. **Real** conversations. Not simulated, not role-played, not written by an
   AI, not translated from English.
2. **Hindi / Hindi-English** health conversations, in the Indian setting.
3. **Audio** (the scribes start from speech) plus **human transcripts** (for
   word error rate).
4. **A clinician's summary** per recording (for the omission check; the
   brief's test set is the recordings that have one).
5. A licence or agreement that allows research use.

## What exists

| Dataset | Real? | Hindi? | Audio + transcripts | Clinician summary | Access | Use for us |
|---|---|---|---|---|---|---|
| **DISPLACE-M 2026** ([HF](https://huggingface.co/datasets/Displace-M/Displace2026), [site](https://displace2026.github.io/), [paper](https://arxiv.org/abs/2603.02813)) | **Yes**: ASHA workers and health seekers, rural Haryana and Bihar | **Yes**, Hindi-English with Haryanvi, Bhojpuri and Magahi | Yes, about 25 h dev + 10 h eval, speaker segments | **Yes**, written by a doctor, for a curated subset (about 10 h dev + 5 h eval) | Register, sign the terms, email them. **Registration closed 20 Feb 2026.** HF card says "challenge only"; site FAQ says "use it for research with proper citation"; HF licence tag CC BY 4.0 | **The test set.** Ask for late access. |
| Psychiatric interviews ([SamaVaani](https://arxiv.org/abs/2606.26901), [ASR Under the Stethoscope](https://arxiv.org/abs/2512.10967)) | Yes, real patients | Hindi, Kannada, Indian English | Yes, about 100 h | No | **Not released**: "cannot be made public" (sensitive health data) | Only by asking the authors; unlikely. |
| [DocTalkBN](https://arxiv.org/abs/2608.27110) | Yes: TV telemedicine call-ins (YouTube) | **No, Bengali** | Yes, 558 h | No (labels made by an LLM, checked by people) | Said to be public (anonymous repo); licence not stated; TV broadcast rights unclear | No: wrong language, no summaries. |
| [Eka Medical ASR eval](https://huggingface.co/datasets/ekacare/eka-medical-asr-evaluation-dataset) | Partly: narrated text, demo sessions, medical-college speakers; not patient visits | 320 Hindi clips | Yes (short clips) | No | Open, MIT | Already used for the Hindi speech checks (dev). |
| [Eka Clinical Note Generation](https://huggingface.co/datasets/ekacare/clinical_note_generation_dataset) | **No**: Eka staff role-play patients | Hindi, English, Marathi (156 total) | **Text only** | Structured notes by doctors | Gated (agree on HF), MIT | Dev only (D4 already decided "not used"). |
| [Eka Medical Summarisation](https://aikosh.indiaai.gov.in/home/datasets/details/ekacare_medical_history_summarisation.html) | Consultations with Eka's own staff and their families | Language not stated | **Text only**, 58 cases | Yes, by Eka's medical team | Open, MIT | Maybe dev for the summary check; tiny. |
| [IndicMedDialog](https://huggingface.co/papers/2605.13292) | **No**: templates + LLM-generated, machine-translated | Hindi among 10 languages | Text only | No | No dataset link found | No (synthetic). |
| MCDH / MedSumm ([HealthAlignSumm](https://aclanthology.org/2024.findings-emnlp.675/), [MedSumm](https://arxiv.org/abs/2401.01596)) | **No**: synthetic / converted from English | Hinglish | Text only | Summaries | GitHub | No (synthetic). |
| Commercial: [FutureBeeAI Hindi healthcare calls](https://www.futurebeeai.com/dataset/speech-dataset/healthcare-call-center-conversation-hindi-india), [Macgence](https://data.macgence.com/dataset/call-center-conversation-in-indian-english-for-doctor---patient-counselling) | Call-centre style; not real patient visits as far as the pages say | FutureBeeAI: Hindi, 30 h | Yes | No | **Paid** | No. |
| [MUCS 2021 Hindi-English](https://www.openslr.org/104) | Real speech, but lecture tutorials, not health | Hindi-English | Yes, 95 h | No | Open, CC BY-SA 4.0 | Optional: test the speech models on code-switching. |

## What two 2026 surveys conclude

- "no publicly available real-world multi-turn doctor-patient corpus exists" for
  Indian languages ([arXiv 2609.18390](https://arxiv.org/abs/2609.18390)).
- "no large-scale, publicly available, real-world benchmarks" for clinical
  scribes in India. Existing ones are "overwhelmingly synthetic or simulated"
  ([arXiv 2609.17355](https://arxiv.org/abs/2609.17355)).

## Options, best first

1. **Ask the DISPLACE-M organisers for late research access**:
   displace2026@gmail.com, cc the corresponding author dhanyae@iisc.ac.in.
   Their own FAQ allows research use with citation. The draft is in
   `docs/DISPLACE_ACCESS_REQUEST.md`. It should now say that registration has
   closed, and ask whether a team can still sign the terms.
2. **Until then, keep developing on what we have.**
   - PriMock57: acted English consultations, but with real clinician error marks.
   - Eka Hindi clips: the speech models.
   - Optionally the Eka summarisation set: the summary check.

   All of these are development data, not test data.
3. **If DISPLACE-M is refused: a fallback with a smaller claim.** Test H3
   (does the judge agree with clinicians?) on PriMock57, which has five GPs'
   marks. Report H1 and H2 as "not testable on public Hindi data". The study
   would then say nothing about Indian conversations. That is a team
   decision.
4. **Not recommended:**
   - Switching to Bengali (DocTalkBN) would change the research question;
     the data has no clinician summaries and its rights are unclear.
   - Any simulated, role-played or AI-generated set breaks the brief's rule.
