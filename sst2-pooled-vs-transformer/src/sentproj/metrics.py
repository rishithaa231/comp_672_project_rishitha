"""Classification metrics and paired-bootstrap uncertainty (resampling unit = test sentence)."""
from __future__ import annotations

import numpy as np


def binary_report(y, p) -> dict:
    y = np.asarray(y)
    p = np.asarray(p)
    tp = int(((y == 1) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1p = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    f1n = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0
    return {"n": int(len(y)), "accuracy": (tp + tn) / len(y), "precision_pos": prec, "recall_pos": rec,
            "f1_pos": f1p, "f1_neg": f1n, "macro_f1": (f1p + f1n) / 2, "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def _metric_vec(metric: str, y, p):
    """Metric along the last axis; y, p are 0/1 arrays of shape (..., n)."""
    tp = ((y == 1) & (p == 1)).sum(-1)
    tn = ((y == 0) & (p == 0)).sum(-1)
    fp = ((y == 0) & (p == 1)).sum(-1)
    fn = ((y == 1) & (p == 0)).sum(-1)
    if metric == "accuracy":
        return (tp + tn) / (tp + tn + fp + fn)
    if metric == "macro_f1":
        dp = 2 * tp + fp + fn
        dn = 2 * tn + fp + fn
        f1p = np.where(dp > 0, 2 * tp / np.maximum(dp, 1), 0.0)
        f1n = np.where(dn > 0, 2 * tn / np.maximum(dn, 1), 0.0)
        return (f1p + f1n) / 2
    raise ValueError(f"unknown metric '{metric}'")


def _resampled(metric, y, P, idx):
    """Metric on each resample idx (B, n), averaged over the seed rows of P (S, n) -> (B,)."""
    yb = y[idx]
    return np.mean([_metric_vec(metric, yb, row[idx]) for row in P], axis=0)


def _prep(y, *Ps, mask=None):
    y = np.asarray(y, dtype=np.int8)
    Ps = [np.atleast_2d(np.asarray(P, dtype=np.int8)) for P in Ps]
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        y = y[m]
        Ps = [P[:, m] for P in Ps]
    return (y, *Ps)


def bootstrap_ci(y, P, metric="accuracy", n_boot=10000, seed=0, mask=None, chunk=500, alpha=0.05) -> dict:
    """Percentile CI of a metric (seed-averaged) by resampling sentences with replacement."""
    y, P = _prep(y, P, mask=mask)
    n = len(y)
    rng = np.random.default_rng(seed)
    obs = float(_resampled(metric, y, P, np.arange(n)[None, :])[0])
    vals = []
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - start), n))
        vals.append(_resampled(metric, y, P, idx))
    vals = np.concatenate(vals)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"value": obs, "ci_low": float(lo), "ci_high": float(hi), "n": int(n)}


def paired_bootstrap(y, Pa, Pb, metric="accuracy", n_boot=10000, seed=0, mask=None, chunk=500,
                     alpha=0.05) -> dict:
    """Paired bootstrap of metric(B) - metric(A): both models are scored on the same resampled sentences."""
    y, Pa, Pb = _prep(y, Pa, Pb, mask=mask)
    n = len(y)
    rng = np.random.default_rng(seed)
    full = np.arange(n)[None, :]
    a_obs = float(_resampled(metric, y, Pa, full)[0])
    b_obs = float(_resampled(metric, y, Pb, full)[0])
    diffs = []
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - start), n))
        diffs.append(_resampled(metric, y, Pb, idx) - _resampled(metric, y, Pa, idx))
    diffs = np.concatenate(diffs)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"a": a_obs, "b": b_obs, "diff": b_obs - a_obs, "ci_low": float(lo), "ci_high": float(hi),
            "p_diff_le_0": float((diffs <= 0).mean()), "n": int(n)}


def bootstrap_subset_gap(y, Pa, Pb, mask, n_boot=10000, seed=0, chunk=500, alpha=0.05) -> dict:
    """CI for (accuracy gain of B over A on `mask`) - (gain on ~mask); sentences are resampled jointly."""
    y, Pa, Pb = _prep(y, Pa, Pb)
    m = np.asarray(mask, dtype=float)
    d = (Pb == y).mean(0) - (Pa == y).mean(0)   # per-sentence gain, averaged over seeds
    n = len(y)

    def stat(idx):
        di, mi = d[idx], m[idx]
        g1 = (di * mi).sum(1) / np.maximum(mi.sum(1), 1)
        g0 = (di * (1 - mi)).sum(1) / np.maximum((1 - mi).sum(1), 1)
        return g1 - g0

    obs = float(stat(np.arange(n)[None, :])[0])
    gain_in = float((d * m).sum() / max(m.sum(), 1))
    gain_out = float((d * (1 - m)).sum() / max((1 - m).sum(), 1))
    rng = np.random.default_rng(seed)
    vals = []
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - start), n))
        vals.append(stat(idx))
    vals = np.concatenate(vals)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"gain_in_subset": gain_in, "gain_outside": gain_out, "gap": obs, "ci_low": float(lo),
            "ci_high": float(hi), "n_subset": int(m.sum()), "n": int(n)}
