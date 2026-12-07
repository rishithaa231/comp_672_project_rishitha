#!/usr/bin/env python
"""Hyperparameter search on DEV only. This script cannot load the test split (see data.load_split).

Writes results/tuning/<model>.csv and results/best_configs.json (frozen input to 03_final_eval.py).
Ties go to the first grid value, so grids list the simplest / most regularized setting first.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentproj.cli import make_ctx, make_parser  # noqa: E402
from sentproj.data import load_split, subsample  # noqa: E402
from sentproj.features import PooledEmbedder, load_embeddings  # noqa: E402
from sentproj.metrics import binary_report  # noqa: E402
from sentproj.models import build_model, expand_grid, needs_embeddings  # noqa: E402
from sentproj.utils import read_json, timer, write_json  # noqa: E402


def main():
    args = make_parser(__doc__).parse_args()
    ctx = make_ctx(args)
    cfg = ctx.cfg
    train, dev = load_split("train", ctx.data_dir), load_split("dev", ctx.data_dir)
    if ctx.smoke:
        train, dev = subsample(train, cfg["smoke"]["n_train"]), subsample(dev, cfg["smoke"]["n_dev"])
    tr_x, tr_y, dv_x, dv_y = list(train["text"]), train["label"].values, list(dev["text"]), dev["label"].values

    embedder = None
    if any(needs_embeddings(cfg["models"][m]) for m in ctx.models):
        lookup, dim = load_embeddings(cfg["embedding"])
        embedder = PooledEmbedder(lookup, dim)

    best_path = ctx.results_dir / "best_configs.json"
    best = read_json(best_path) if best_path.exists() else {}
    tune_seed = cfg["seeds"][0]                      # one seed for tuning; final runs use all seeds
    for name in ctx.models:
        rows = []
        for hp in expand_grid(cfg["models"][name]["grid"]):
            model = build_model(name, cfg, hp, embedder, tune_seed)
            with timer() as t:
                model.fit(tr_x, tr_y, dv_x, dv_y)
            rep = binary_report(dv_y, (model.predict_proba(dv_x) >= 0.5).astype(int))
            rows.append({**hp, "dev_accuracy": rep["accuracy"], "dev_macro_f1": rep["macro_f1"],
                         "fit_seconds": round(t["seconds"], 2)})
            print(f"{name:15s} {hp}  dev_acc={rep['accuracy']:.4f}  ({t['seconds']:.1f}s)", flush=True)
        table = pd.DataFrame(rows)
        (ctx.results_dir / "tuning").mkdir(parents=True, exist_ok=True)
        table.to_csv(ctx.results_dir / "tuning" / f"{name}.csv", index=False)
        i = int(np.argmax(table["dev_accuracy"].values))          # first maximum = simplest on ties
        best[name] = {"hp": {k: table.loc[i, k].item() if hasattr(table.loc[i, k], "item") else table.loc[i, k]
                             for k in cfg["models"][name]["grid"]},
                      "dev_accuracy": float(table.loc[i, "dev_accuracy"]), "tuned_with_seed": tune_seed}
        print(f"==> {name}: best {best[name]['hp']}  dev_acc={best[name]['dev_accuracy']:.4f}\n")
    write_json(best, best_path)
    print(f"wrote {best_path}")


if __name__ == "__main__":
    main()
