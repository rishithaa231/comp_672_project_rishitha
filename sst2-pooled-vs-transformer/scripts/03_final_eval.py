#!/usr/bin/env python
"""Final evaluation. Uses the frozen results/best_configs.json; trains on TRAIN only.

For every model and seed it saves per-example predictions (with ids) for dev, test, and word-shuffled
test copies. Also writes results/compute.csv, results/run_metadata.json, and (seed 0 of each model)
a saved model under results/artifacts/.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from sentproj.cli import make_ctx, make_parser  # noqa: E402
from sentproj.data import load_split, subsample  # noqa: E402
from sentproj.features import PooledEmbedder, load_embeddings  # noqa: E402
from sentproj.models import build_model, needs_embeddings  # noqa: E402
from sentproj.text import shuffle_text  # noqa: E402
from sentproj.utils import (git_info, hardware_info, hf_revision, package_versions, read_json, timer,  # noqa: E402
                            write_json)


def main():
    args = make_parser(__doc__).parse_args()
    ctx = make_ctx(args)
    cfg = ctx.cfg
    best_path = ctx.results_dir / "best_configs.json"
    if not best_path.exists():
        raise SystemExit("run scripts/02_tune_dev.py first: best_configs.json is the frozen input")
    best = read_json(best_path)

    train = load_split("train", ctx.data_dir)
    dev = load_split("dev", ctx.data_dir)
    test = load_split("test", ctx.data_dir, allow_test=True)        # first and only place test is trained/predicted on
    if ctx.smoke:
        train, dev, test = (subsample(train, cfg["smoke"]["n_train"]), subsample(dev, cfg["smoke"]["n_dev"]),
                            subsample(test, cfg["smoke"]["n_test"]))
    tr_x, tr_y = list(train["text"]), train["label"].values
    dv_x, dv_y = list(dev["text"]), dev["label"].values

    # evaluation sets: (split, variant, ids, texts, labels)
    evals = [("dev", "orig", list(dev["id"]), dv_x, dv_y),
             ("test", "orig", list(test["id"]), list(test["text"]), test["label"].values)]
    for k in range(cfg["shuffle"]["n_variants"]):
        shuffled = [shuffle_text(t, k, i) for t, i in zip(test["text"], test["id"])]
        evals.append(("test", f"shuffled{k}", list(test["id"]), shuffled, test["label"].values))

    embedder = None
    if any(needs_embeddings(cfg["models"][m]) for m in ctx.models):
        lookup, dim = load_embeddings(cfg["embedding"])
        embedder = PooledEmbedder(lookup, dim)

    (ctx.results_dir / "predictions").mkdir(parents=True, exist_ok=True)
    compute_rows, t_all = [], time.perf_counter()
    for name in ctx.models:
        mc = cfg["models"][name]
        if name not in best:
            raise SystemExit(f"no tuned config for '{name}' in {best_path}")
        hp = best[name]["hp"]
        seeds = cfg["seeds"][:1] if mc.get("deterministic") else cfg["seeds"]
        rows = []
        for si, seed in enumerate(seeds):
            model = build_model(name, cfg, hp, embedder, seed)
            with timer() as fit_t:
                model.fit(tr_x, tr_y, dv_x, dv_y)
            pred_seconds = None
            for split, variant, ids, texts, labels in evals:
                with timer() as pt:
                    probs = model.predict_proba(texts)
                if split == "test" and variant == "orig":
                    pred_seconds = pt["seconds"]
                rows.append(pd.DataFrame({"id": ids, "split": split, "variant": variant, "seed": seed,
                                          "label": labels, "pred": (probs >= 0.5).astype(int), "prob_pos": probs}))
            compute_rows.append({"model": name, "seed": seed, "fit_seconds": round(fit_t["seconds"], 2),
                                 "predict_test_seconds": round(pred_seconds, 3), "n_params": model.n_params(),
                                 "n_test": len(test), "hp": str(hp)})
            print(f"{name:15s} seed={seed:5d} fit={fit_t['seconds']:.1f}s predict_test={pred_seconds:.2f}s", flush=True)
            if mc["kind"] == "transformer":
                save_it = seed == mc.get("save_weights_seed", seeds[0])
            else:
                save_it = si == 0
            if save_it:
                model.save(ctx.artifacts_dir / name)
        pd.concat(rows).to_csv(ctx.results_dir / "predictions" / f"{name}.csv", index=False)

    compute_path = ctx.results_dir / "compute.csv"
    new = pd.DataFrame(compute_rows)
    if compute_path.exists():                      # keep rows of models not re-run this time
        old = pd.read_csv(compute_path)
        new = pd.concat([old[~old["model"].isin(new["model"])], new])
    new.to_csv(compute_path, index=False)

    meta_path = ctx.results_dir / "run_metadata.json"
    meta = read_json(meta_path) if meta_path.exists() else {}
    meta.update({"config": cfg, "seeds": cfg["seeds"], "hardware": hardware_info(), "packages": package_versions(),
                 "git": git_info(ROOT), "best_configs_file": str(best_path), "smoke": ctx.smoke, "final_eval_total_seconds": round(time.perf_counter() - t_all, 1),
                 "dataset_revision_sha": hf_revision("dataset", cfg["data"]["hf_dataset"]) if not ctx.smoke else None})
    for name in ctx.models:
        if cfg["models"][name]["kind"] == "transformer":
            meta.setdefault("model_revisions", {})[name] = {
                "hf_name": cfg["models"][name]["hf_name"],
                "pinned_revision": cfg["models"][name].get("revision"),
                "latest_hub_sha_at_run": hf_revision("model", cfg["models"][name]["hf_name"])}
    write_json(meta, meta_path)
    print(f"done. predictions in {ctx.results_dir / 'predictions'}")


if __name__ == "__main__":
    main()
