import numpy as np
import pytest

from sentproj.features import PooledEmbedder, RandomEmbeddings
from sentproj.models import PooledFFNModel, PooledLRModel, TfidfLRModel, expand_grid, load_model
from sentproj.predict import predict_safe
from sentproj.synthetic import make_split
from sentproj.text import shuffle_text


@pytest.fixture(scope="module")
def data():
    return make_split(500, 0, "train"), make_split(200, 1, "test")


def _acc(model, df):
    return float(((model.predict_proba(list(df["text"])) >= 0.5) == df["label"].values).mean())


def test_bigrams_capture_negation_that_unigrams_cannot(data):
    tr, te = data
    uni = TfidfLRModel((1, 1), C=10).fit(list(tr["text"]), tr["label"].values)
    bi = TfidfLRModel((1, 2), C=10).fit(list(tr["text"]), tr["label"].values)
    assert _acc(bi, te) > _acc(uni, te) + 0.1


def test_order_free_models_ignore_word_order(data):
    tr, te = data
    texts = list(te["text"])
    shuf = [shuffle_text(t, 0, i) for t, i in zip(texts, te["id"])]
    emb = PooledEmbedder(RandomEmbeddings(30), 30)
    uni = TfidfLRModel((1, 1), C=3).fit(list(tr["text"]), tr["label"].values)
    lr = PooledLRModel(emb, C=1).fit(list(tr["text"]), tr["label"].values)
    ffn = PooledFFNModel(emb, seed=0, hidden=16, max_epochs=3).fit(list(tr["text"]), tr["label"].values)
    for m in (uni, lr, ffn):
        assert np.allclose(m.predict_proba(texts), m.predict_proba(shuf), atol=1e-6)


def test_ffn_model_is_seed_deterministic(data):
    tr, te = data
    emb = PooledEmbedder(RandomEmbeddings(30), 30)
    a = PooledFFNModel(emb, seed=5, hidden=16, max_epochs=4).fit(list(tr["text"]), tr["label"].values)
    b = PooledFFNModel(emb, seed=5, hidden=16, max_epochs=4).fit(list(tr["text"]), tr["label"].values)
    t = list(te["text"])
    assert np.allclose(a.predict_proba(t), b.predict_proba(t))


def test_boundary_cases(data):
    tr, _ = data
    model = TfidfLRModel((1, 2), C=10).fit(list(tr["text"]), tr["label"].values)
    out = predict_safe(model, ["", "   ", None, 42, "😀😀", "asdf qwerty", "the film is great overall .",
                               "great " * 5000])
    by_in = {r["input"]: r for r in out}
    for k in ["", "   "]:
        assert by_in[k]["label"] is None and "empty_or_no_tokens" in by_in[k]["flags"]
    assert by_in["None"]["label"] is None and "not_a_string" in by_in["None"]["flags"]
    assert by_in["42"]["label"] is None
    assert by_in["😀😀"]["label"] is None and "all_tokens_unknown" in by_in["😀😀"]["flags"]
    assert by_in["asdf qwerty"]["label"] is None
    assert by_in["the film is great overall ."]["label"] == 1
    long_row = out[-1]
    assert "truncated_chars" in long_row["flags"] and long_row["label"] is not None


def test_mostly_unknown_is_flagged_but_predicted(data):
    tr, _ = data
    model = TfidfLRModel((1, 1), C=10).fit(list(tr["text"]), tr["label"].values)
    row = predict_safe(model, ["great zzz yyy xxx www"])[0]
    assert row["label"] is not None and "mostly_unknown_tokens" in row["flags"]


def test_pooled_models_save_and_reload_without_pickling_embeddings(data, tmp_path):
    tr, te = data
    emb = PooledEmbedder(RandomEmbeddings(30), 30)
    m = PooledLRModel(emb, C=1).fit(list(tr["text"]), tr["label"].values)
    m.save(tmp_path / "m")
    size = (tmp_path / "m" / "model.joblib").stat().st_size
    assert size < 50_000                                   # no embedding table inside
    cfg = {"models": {"x": {"kind": "pooled_lr"}}}
    m2 = load_model("x", cfg, tmp_path / "m", emb)
    t = list(te["text"])
    assert np.allclose(m.predict_proba(t), m2.predict_proba(t))


def test_expand_grid():
    g = expand_grid({"a": [1, 2], "b": [3]})
    assert g == [{"a": 1, "b": 3}, {"a": 2, "b": 3}]
