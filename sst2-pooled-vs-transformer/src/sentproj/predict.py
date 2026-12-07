"""Inference with explicit handling of boundary cases.

Policy
------
* not a string / empty or whitespace-only / no tokens after normalization -> abstain (label None)
* no token known to the model's vocabulary (e.g. emoji only)               -> abstain (label None)
* fewer than half the tokens known                                          -> predict, flag "mostly_unknown_tokens"
* longer than max_chars                                                     -> truncate, flag "truncated_chars"
"""
from __future__ import annotations

from .text import tokenize

LABEL_NAMES = {0: "negative", 1: "positive", None: "abstain"}


def predict_safe(model, texts, threshold: float = 0.5, max_chars: int = 5000) -> list:
    rows, to_score, positions = [], [], []
    for i, t in enumerate(texts):
        row = {"input": t if isinstance(t, str) else repr(t), "label": None, "prob_pos": None, "flags": []}
        if not isinstance(t, str):
            row["flags"].append("not_a_string")
        else:
            if len(t) > max_chars:
                t = t[:max_chars]
                row["flags"].append("truncated_chars")
            if not tokenize(t):
                row["flags"].append("empty_or_no_tokens")
            else:
                to_score.append(t)
                positions.append(i)
        rows.append(row)
    if to_score:
        known = model.known_fraction(to_score)
        probs = model.predict_proba(to_score)
        for pos, k, p in zip(positions, known, probs):
            if k == 0.0:
                rows[pos]["flags"].append("all_tokens_unknown")
                continue
            if k < 0.5:
                rows[pos]["flags"].append("mostly_unknown_tokens")
            rows[pos]["prob_pos"] = float(p)
            rows[pos]["label"] = int(p >= threshold)
    for r in rows:
        r["label_name"] = LABEL_NAMES[r["label"]]
    return rows
