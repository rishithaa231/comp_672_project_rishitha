"""Split loading with a hard guard that keeps the test set out of tuning code."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .text import normalize

SPLITS = ("train", "dev", "test")


def load_split(name: str, data_dir, allow_test: bool = False) -> pd.DataFrame:
    """Load data_dir/{name}.csv (columns: id, text, label).

    Loading "test" raises unless allow_test=True. Only the final-evaluation, analysis, and demo
    scripts pass allow_test=True; the tuning script never does, so tuning cannot touch test data.
    """
    if name not in SPLITS:
        raise ValueError(f"unknown split '{name}'")
    if name == "test" and not allow_test:
        raise PermissionError("the test split may only be loaded by final-evaluation code (allow_test=True)")
    path = Path(data_dir) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/01_prepare_data.py first")
    df = pd.read_csv(path, keep_default_na=False, dtype={"id": str, "text": str})
    missing = {"id", "text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    if not set(df["label"].unique()) <= {0, 1}:
        raise ValueError(f"{path}: labels must be 0/1")
    if df["id"].duplicated().any():
        raise ValueError(f"{path}: duplicate ids")
    return df


def subsample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Deterministic random subset that keeps the original row order (smoke tests only)."""
    if n >= len(df):
        return df
    rng = np.random.default_rng(seed)
    keep = np.sort(rng.choice(len(df), size=n, replace=False))
    return df.iloc[keep].reset_index(drop=True)


def split_sha256(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    for i, t, y in zip(df["id"], df["text"], df["label"]):
        h.update(f"{i}\t{y}\t{t}\n".encode("utf-8"))
    return h.hexdigest()


def exact_overlap(dfs: dict) -> dict:
    """Count normalized-text duplicates shared between split pairs (leakage check)."""
    sets = {k: {normalize(t) for t in df["text"]} for k, df in dfs.items()}
    out = {}
    keys = list(sets)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            out[f"{a}&{b}"] = len(sets[a] & sets[b])
    return out
