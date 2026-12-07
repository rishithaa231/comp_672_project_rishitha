"""Config loading and the --smoke override."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return yaml.safe_load(path.read_text())


def apply_smoke(cfg: dict) -> dict:
    """Shrink everything so a full pass finishes in a minute or two (mechanics check only)."""
    cfg = copy.deepcopy(cfg)
    cfg["seeds"] = cfg["seeds"][:1]
    cfg["smoke"] = {"n_train": 300, "n_dev": 100, "n_test": 100}
    cfg["shuffle"]["n_variants"] = 1
    cfg["analysis"]["n_boot"] = 300
    for m in cfg["models"].values():
        for k, v in m.get("grid", {}).items():
            m["grid"][k] = v[:1]
        fixed = m.setdefault("fixed", {})
        if "max_epochs" in fixed:
            fixed["max_epochs"] = 3
        if "epochs" in fixed:
            fixed["epochs"] = 1
    return cfg
