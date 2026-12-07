import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from sentproj.metrics import binary_report, bootstrap_ci, bootstrap_subset_gap, paired_bootstrap


def _data(n=400, acc=0.8, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    flip = rng.random(n) > acc
    return y, np.where(flip, 1 - y, y)


def test_binary_report_matches_sklearn():
    y, p = _data()
    r = binary_report(y, p)
    assert np.isclose(r["accuracy"], accuracy_score(y, p))
    assert np.isclose(r["macro_f1"], f1_score(y, p, average="macro"))
    assert np.isclose(r["precision_pos"], precision_score(y, p))
    assert np.isclose(r["recall_pos"], recall_score(y, p))
    assert r["tp"] + r["tn"] + r["fp"] + r["fn"] == len(y)


def test_identical_models_have_zero_difference():
    y, p = _data()
    r = paired_bootstrap(y, p, p, n_boot=500, seed=1)
    assert r["diff"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0


def test_better_model_gets_interval_above_zero():
    y, pa = _data(n=1000, acc=0.70, seed=1)
    _, pb = _data(n=1000, acc=0.90, seed=2)          # independent errors, same y
    rng = np.random.default_rng(3)
    pb = np.where(rng.random(1000) > 0.90, 1 - y, y)
    r = paired_bootstrap(y, pa, pb, n_boot=1000, seed=0)
    assert r["diff"] > 0.1 and r["ci_low"] > 0


def test_seed_averaging_and_macro_f1_metric():
    y, p1 = _data(seed=1)
    _, p2 = _data(seed=2)
    P = np.stack([p1, p2])
    ci = bootstrap_ci(y, P, metric="accuracy", n_boot=300)
    assert np.isclose(ci["value"], (accuracy_score(y, p1) + accuracy_score(y, p2)) / 2)
    assert ci["ci_low"] <= ci["value"] <= ci["ci_high"]
    f = bootstrap_ci(y, p1, metric="macro_f1", n_boot=300)
    assert np.isclose(f["value"], f1_score(y, p1, average="macro"))


def test_mask_restricts_resampling_to_subset():
    y, p = _data(n=300)
    mask = np.arange(300) < 100
    r = bootstrap_ci(y, p, n_boot=200, mask=mask)
    assert r["n"] == 100 and np.isclose(r["value"], accuracy_score(y[:100], p[:100]))


def test_subset_gap_detects_gain_concentrated_in_subset():
    rng = np.random.default_rng(0)
    n = 2000
    y = rng.integers(0, 2, n)
    mask = rng.random(n) < 0.3
    pa = np.where(rng.random(n) < 0.75, y, 1 - y)                         # 75% everywhere
    pb = np.where(rng.random(n) < np.where(mask, 0.95, 0.80), y, 1 - y)   # +20 pts on subset, +5 outside
    r = bootstrap_subset_gap(y, pa, pb, mask, n_boot=500)
    assert 0.05 < r["gap"] < 0.30 and r["ci_low"] > 0
    assert r["gain_in_subset"] > r["gain_outside"]
