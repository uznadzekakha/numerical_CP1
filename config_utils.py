"""
Utility helpers for loading YAML or JSON configuration files.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

try:
    import yaml
except ImportError:  # pragma: no cover - fallback if PyYAML missing
    yaml = None


def load_config(path: str) -> Dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    if cfg_path.suffix.lower() in {".yaml", ".yml"}:
        if yaml is None:
            raise ImportError("PyYAML is required to parse YAML configs.")
        with cfg_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    if cfg_path.suffix.lower() == ".json":
        with cfg_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    raise ValueError(f"Unsupported config extension: {cfg_path.suffix}")

