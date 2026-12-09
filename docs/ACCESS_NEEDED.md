# Access only you (or the team) can get

Everything open is already downloaded, on the laptop and on the GPU server
(`~/medscribe` on [INSTITUTE_GPU_SERVER_ADDRESS]). Status on 28 Nov 2026.

## Done (thank you)

| What | Status |
|---|---|
| IndicConformer 600M (`ai4bharat/indic-conformer-600m-multilingual`) | Terms accepted, downloaded to the server, runs (speech check: WER 0.275 on Eka Hindi clips). |
| IndicTrans2 Indic->En 1B (`ai4bharat/indictrans2-indic-en-1B`) | Terms accepted, downloaded to the server. |
| Hugging Face token on the GPU server | Set (`hf auth whoami` works). Stored in `~/.cache/huggingface/token`, readable only by your account. |

## Still needed

| What | Why | What to do |
|---|---|---|
| **DISPLACE-M** | The test data. Without it H1-H3 cannot be tested. | Send the request in `docs/DISPLACE_ACCESS_REQUEST.md` (team, university email). Download only after the organisers agree. Put it on the GPU server, not in a shared folder. |

## Decided (no action needed; reasons in `docs/DECISIONS.md`)

| What | Decision |
|---|---|
| Eka Care Parrotlet-a 2.5 Pro as scribe E | Yes, for research scoring only (D2). Not gated; downloaded; its terms are accepted by use and summarised in D2. |
| Llama 3.1 8B official repo | Not needed: the ungated 4-bit copy is used; the Llama 3.1 licence applies either way (D3). |
| Eka Care note-generation set | Not used: simulated conversations (D4). |

## Not needed (checked)

- MedVAL-Bench on PhysioNet is credentialed, but its open Hugging Face copy (MIT) is enough and is already used.
- MEDEC-UW (data use agreement with UW): the open MEDEC-MS part is enough.
- CREOLA's 12,999 annotated sentences: I found no public release of the labels.

