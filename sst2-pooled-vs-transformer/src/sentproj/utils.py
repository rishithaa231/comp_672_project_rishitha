"""Seeding, run metadata (hardware, versions, git), timing, JSON helpers."""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import time
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

import numpy as np

TRACKED_PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "gensim", "datasets",
                    "huggingface_hub", "transformers", "torch", "pyyaml", "joblib"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def package_versions(names=TRACKED_PACKAGES) -> dict:
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def hardware_info() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "torch": None, "cuda_available": False, "gpu": None}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def git_info(root: Path) -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return ""

    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(run("status", "--porcelain"))}


def hf_revision(kind: str, name: str):
    """Best-effort lookup of the current commit sha of a Hugging Face dataset/model repo."""
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        info = api.dataset_info(name) if kind == "dataset" else api.model_info(name)
        return info.sha
    except Exception:
        return None


@contextmanager
def timer():
    box = {"seconds": None}
    t0 = time.perf_counter()
    try:
        yield box
    finally:
        box["seconds"] = time.perf_counter() - t0


def write_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")


def read_json(path: Path):
    return json.loads(Path(path).read_text())
