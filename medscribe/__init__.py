"""MedScribe Audit: severity-weighted evaluation of AI medical scribes.

Importing this package points the Hugging Face cache at the project folder
(``<project>/.hf_cache``) unless HF_HOME is already set, so large model
downloads land on the project drive and not on C:.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Moving HF_HOME also moves where huggingface_hub looks for the login token. Keep using the token
# that `hf auth login` saved in the default place (only its path is set here; it is never read).
_default_token = Path.home() / ".cache" / "huggingface" / "token"
if "HF_HOME" not in os.environ and "HF_TOKEN" not in os.environ and "HF_TOKEN_PATH" not in os.environ \
        and _default_token.exists():
    os.environ["HF_TOKEN_PATH"] = str(_default_token)
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

if os.name == "nt":
    # Windows consoles default to cp1252, which cannot print Devanagari.
    import sys

    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # pragma: no cover
            pass
    # On this Windows setup huggingface_hub's symlink self-test passes but real symlinks
    # then fail (WinError 1314). Tell it symlinks are unavailable so it copies files.
    try:
        import huggingface_hub.file_download as _fd

        _fd.are_symlinks_supported = lambda *args, **kwargs: False
    except Exception:  # pragma: no cover
        pass
