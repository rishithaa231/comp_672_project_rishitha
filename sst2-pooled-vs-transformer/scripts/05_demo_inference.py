#!/usr/bin/env python
"""Demonstrate inference on representative inputs and boundary cases with the saved models.

Writes results/demo_outputs.csv. Models without a saved artifact are skipped.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from sentproj.cli import make_ctx, make_parser  # noqa: E402
from sentproj.features import PooledEmbedder, load_embeddings  # noqa: E402
from sentproj.models import load_model, needs_embeddings  # noqa: E402
from sentproj.predict import predict_safe  # noqa: E402

DEMO_INPUTS = [
    # representative: clear polarity, negation, intensifier, mixed, sarcasm
    "A warm, funny and beautifully acted film.",
    "A dull, lifeless mess from start to finish.",
    "The movie is not good.",
    "The movie is not bad at all.",
    "I did n't hate it, but I did n't love it either.",
    "Great, another two hours of my life I will never get back.",   # sarcasm: expected to be hard
    "Visually stunning but emotionally hollow.",
    # boundary cases
    "",
    "     ",
    None,
    12345,
    "😀😀😀",
    "qwxzv blorptk zzyzx",
    "good " * 3000,
]


def main():
    args = make_parser(__doc__).parse_args()
    ctx = make_ctx(args)
    cfg = ctx.cfg
    embedder = None
    if any(needs_embeddings(cfg["models"][m]) and (ctx.artifacts_dir / m).exists() for m in ctx.models):
        lookup, dim = load_embeddings(cfg["embedding"])
        embedder = PooledEmbedder(lookup, dim)
    rows = []
    for name in ctx.models:
        path = ctx.artifacts_dir / name
        if not path.exists():
            print(f"[skip] {name}: no saved model at {path}")
            continue
        model = load_model(name, cfg, path, embedder)
        for r in predict_safe(model, DEMO_INPUTS, max_chars=cfg["text"]["max_chars"]):
            shown = r["input"] if len(r["input"]) <= 60 else r["input"][:57] + "..."
            rows.append({"model": name, "input": shown, "label": r["label_name"],
                         "prob_pos": None if r["prob_pos"] is None else round(r["prob_pos"], 3),
                         "flags": ",".join(r["flags"])})
    out = pd.DataFrame(rows)
    out.to_csv(ctx.results_dir / "demo_outputs.csv", index=False)
    with pd.option_context("display.max_rows", None, "display.width", 200, "display.max_colwidth", 60):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
