"""End-to-end plumbing test on synthetic data (no network, no torch). Not a scientific result."""
import subprocess
import sys
from pathlib import Path

import pandas as pd

from sentproj.synthetic import write_synthetic

ROOT = Path(__file__).resolve().parents[1]


def _run(script, data, res, *extra):
    cmd = [sys.executable, str(ROOT / "scripts" / script), "--config", str(ROOT / "configs/local_synthetic_test.yaml"),
           "--data-dir", str(data), "--results-dir", str(res), "--embedding", "random", *extra]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]


def test_tuning_script_never_asks_for_the_test_split():
    assert "allow_test" not in (ROOT / "scripts" / "02_tune_dev.py").read_text()
    assert '"test"' not in (ROOT / "scripts" / "02_tune_dev.py").read_text()


def test_pipeline_runs_and_saves_checkable_outputs(tmp_path):
    data, res = tmp_path / "data", tmp_path / "res"
    write_synthetic(data, n_train=300, n_dev=100, n_test=150)
    for s in ("02_tune_dev.py", "03_final_eval.py", "04_analyze.py", "05_demo_inference.py"):
        _run(s, data, res)
    preds = pd.read_csv(res / "predictions" / "glove_pool_ffn.csv")
    assert {"id", "split", "variant", "seed", "label", "pred", "prob_pos"} <= set(preds.columns)
    assert preds["seed"].nunique() == 3                                   # stochastic model: all seeds
    assert pd.read_csv(res / "predictions" / "tfidf_uni_lr.csv")["seed"].nunique() == 1
    shuffle = pd.read_csv(res / "tables" / "shuffle_diagnostic.csv").set_index("model")
    for m in ("tfidf_uni_lr", "glove_pool_lr", "glove_pool_ffn"):           # order-free => exactly unchanged
        assert shuffle.loc[m, "pct_predictions_changed"] == 0.0
    assert shuffle.loc["tfidf_bi_lr", "pct_predictions_changed"] > 0       # bigrams use local order
    comp = pd.read_csv(res / "tables" / "comparisons.csv")
    assert set(comp["id"]) == {"C1", "C2", "C3", "C4"}
    assert (res / "failure_analysis.csv").exists() and (res / "figures" / "accuracy_by_model.png").exists()
    demo = pd.read_csv(res / "demo_outputs.csv")
    assert (demo["label"] == "abstain").any()
