"""Download the OPEN data and models (no accounts, no terms to accept).

  python scripts/00_download_open_data.py            # judge models + ACI-Bench + MEDEC + 3 PriMock57 recordings
  python scripts/00_download_open_data.py --smoke    # + Whisper large-v3, Qwen2.5-1.5B, Eka Hindi ASR clips

Not downloaded here (need a decision or an account first):
  DISPLACE-M          - restricted; ask the organisers (docs/DISPLACE_ACCESS_REQUEST.md)
  IndicConformer,
  IndicTrans2         - gated on Hugging Face: accept the terms while logged in, then `hf auth login`
  Llama 3.1           - Llama 3.1 Community Licence (the unsloth 4-bit copy is ungated but the licence still applies)
  Parrotlet-a 2.5 Pro - Health AI Developer Foundations terms; read before use
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import medscribe  # noqa: E402,F401  (HF cache -> project folder)
from huggingface_hub import snapshot_download  # noqa: E402

RAW = ROOT / "data" / "raw"
JUDGE_MODELS = {
    "d4data/biomedical-ner-all": ["*.json", "*.txt", "model.safetensors"],
    "pritamdeka/PubMedBERT-mnli-snli-scinli-scitail-mednli-stsb": ["*.json", "*.txt", "pytorch_model.bin", "1_Pooling/*"],
    "pritamdeka/PubMedBERT-MNLI-MedNLI": ["config.json", "special_tokens_map.json", "tokenizer*.json", "vocab.txt",
                                          "model.safetensors"],
    "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext": ["*.json", "*.txt", "*.md", "pytorch_model.bin"],
}
REPOS = {"aci-bench": "https://github.com/wyim/aci-bench.git",          # CC BY 4.0
         "medec": "https://github.com/abachaa/MEDEC.git",              # CC BY 4.0
         "primock57": "https://github.com/babylonhealth/primock57.git"}  # CC BY 4.0 (audio via git-lfs)
PRIMOCK_IDS = ["day1_consultation01", "day1_consultation02", "day1_consultation03"]


def git_clone(name, url):
    dest = RAW / name
    if dest.exists():
        return
    env = {"GIT_LFS_SKIP_SMUDGE": "1"}
    import os

    subprocess.run(["git", "clone", "--depth", "1", "-q", url, str(dest)], check=True, env={**os.environ, **env})


def primock_audio(ids):
    import urllib.request

    for cid in ids:
        for spk in ("doctor", "patient"):
            f = RAW / "primock57" / "audio" / f"{cid}_{spk}.wav"
            if f.exists() and f.stat().st_size > 1_000_000:
                continue
            url = f"https://media.githubusercontent.com/media/babylonhealth/primock57/main/audio/{cid}_{spk}.wav"
            urllib.request.urlretrieve(url, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in REPOS.items():
        git_clone(name, url)
    primock_audio(PRIMOCK_IDS)
    for repo, pats in JUDGE_MODELS.items():
        snapshot_download(repo, allow_patterns=pats)
    # MedVAL-Bench open copy (MIT; physician risk grades; MIMIC-derived tasks are not in this copy)
    snapshot_download("stanfordmimi/MedVAL-Bench", repo_type="dataset", allow_patterns=["test.csv", "README.md"],
                      local_dir=str(RAW / "medval_bench"))
    if args.smoke:
        snapshot_download("openai/whisper-large-v3", allow_patterns=["*.json", "*.txt", "model.safetensors"])
        snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", allow_patterns=["*.json", "*.txt", "model.safetensors"])
        snapshot_download("ekacare/eka-medical-asr-evaluation-dataset", repo_type="dataset",   # MIT
                          allow_patterns=["hi/*", "README.md", "dataset_info.json"], local_dir=str(RAW / "eka_asr_eval_hi"))
    print("done")


if __name__ == "__main__":
    main()
