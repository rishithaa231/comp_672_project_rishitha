"""Shared command-line handling for scripts/*.py."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from .config import ROOT, apply_smoke, load_config


@dataclass
class Ctx:
    cfg: dict
    data_dir: Path
    results_dir: Path
    models: list
    smoke: bool

    @property
    def artifacts_dir(self) -> Path:
        return self.results_dir / "artifacts"


def make_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--data-dir", default=None, help="folder with train/dev/test CSVs")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--models", default=None, help="comma-separated subset of models in the config")
    p.add_argument("--embedding", choices=["gensim", "random"], default=None,
                   help="'random' = smoke-test pseudo-embeddings, never for reported results")
    p.add_argument("--smoke", action="store_true", help="tiny subsets / 1 seed / 1 epoch: mechanics check only")
    return p


def make_ctx(args) -> Ctx:
    cfg = load_config(args.config)
    if args.smoke:
        cfg = apply_smoke(cfg)
    if args.embedding:
        cfg["embedding"]["backend"] = args.embedding
    data_dir = Path(args.data_dir) if args.data_dir else ROOT / cfg["data"]["processed_dir"]
    default_results = "results_smoke" if args.smoke else "results"
    results_dir = Path(args.results_dir) if args.results_dir else ROOT / default_results
    models = args.models.split(",") if args.models else list(cfg["models"])
    for m in models:
        if m not in cfg["models"]:
            raise SystemExit(f"unknown model '{m}'; choose from {list(cfg['models'])}")
    return Ctx(cfg=cfg, data_dir=data_dir, results_dir=results_dir, models=models, smoke=args.smoke)
