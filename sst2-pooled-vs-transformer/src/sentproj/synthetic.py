"""Tiny synthetic sentiment corpus for SMOKE TESTS ONLY (no network, no real data).

Sentences are template-generated; negation flips polarity so word order carries signal. Results on this
data say nothing about SST-2 and must never be reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

POS = ["great", "wonderful", "charming", "brilliant", "moving", "delightful", "superb", "funny"]
NEG = ["dull", "boring", "awful", "tedious", "bland", "dreadful", "messy", "lifeless"]
FILL_A = ["the film is", "this story feels", "the acting was", "an ending that is", "a script that seems", "it is"]
FILL_B = ["from start to finish .", "in every scene .", "overall .", "for most of its length .", "and that is all ."]
NEGATORS = ["not", "never", "does n't seem", "is n't"]


def make_split(n: int, seed: int, prefix: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        positive_word = rng.random() < 0.5
        word = rng.choice(POS if positive_word else NEG)
        negated = rng.random() < 0.4
        label = int(positive_word != negated)
        parts = [rng.choice(FILL_A)]
        if negated:
            parts.append(rng.choice(NEGATORS))
        parts += [word, rng.choice(FILL_B)]
        rows.append((f"{prefix}-{i:05d}", " ".join(parts), label))
    return pd.DataFrame(rows, columns=["id", "text", "label"])


def write_synthetic(out_dir, n_train=600, n_dev=150, n_test=300, seed=0):
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, n, s in (("train", n_train, seed), ("dev", n_dev, seed + 1), ("test", n_test, seed + 2)):
        make_split(n, s, name).to_csv(out / f"{name}.csv", index=False)
