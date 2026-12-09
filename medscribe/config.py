"""Load the project config (configs/default.yaml) and resolve paths."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from medscribe import PROJECT_ROOT

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(PROJECT_ROOT)
    return cfg


def apply_overrides(cfg: dict[str, Any], sets: list[str] | None) -> dict[str, Any]:
    """Command-line overrides: ["judge.statements.enabled=true", ...]. Values are read as YAML."""
    for s in sets or []:
        key, _, val = s.partition("=")
        node = cfg
        parts = key.strip().split(".")
        for k in parts[:-1]:
            node = node.setdefault(k, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def p(rel: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    rel = Path(rel)
    return rel if rel.is_absolute() else PROJECT_ROOT / rel
