"""The four non-transformer models plus the model registry.

Every model exposes: fit(texts, y, dev_texts=None, dev_y=None), predict_proba(texts) -> P(positive),
known_fraction(texts), n_params(), save(dir), load(dir, embedder).
"""
from __future__ import annotations

import itertools
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .ffn import FFNClassifier
from .text import tokenize


class _Base:
    kind = "base"

    def save(self, path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / "model.joblib")

    @classmethod
    def load(cls, path, embedder=None):
        m = joblib.load(Path(path) / "model.joblib")
        if embedder is not None and hasattr(m, "attach"):
            m.attach(embedder)
        return m


class TfidfLRModel(_Base):
    """Bag-of-words (optionally + bigrams) TF-IDF features -> logistic regression (Chapter 4)."""

    kind = "tfidf_lr"

    def __init__(self, ngram_range=(1, 1), C=1.0):
        self.ngram_range, self.C = tuple(ngram_range), C

    def fit(self, texts, y, dev_texts=None, dev_y=None):
        self.vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                                   ngram_range=self.ngram_range, sublinear_tf=True)
        X = self.vec.fit_transform(texts)          # vocabulary and IDF come from TRAIN only
        self.clf = LogisticRegression(C=self.C, max_iter=5000).fit(X, y)
        return self

    def predict_proba(self, texts):
        return self.clf.predict_proba(self.vec.transform(texts))[:, 1]

    def known_fraction(self, texts):
        vocab = self.vec.vocabulary_
        out = []
        for t in texts:
            toks = tokenize(t) if isinstance(t, str) else []
            out.append(sum(w in vocab for w in toks) / len(toks) if toks else 0.0)
        return np.array(out)

    def n_params(self):
        return int(self.clf.coef_.size + 1)


class _PooledBase(_Base):
    """Models on mean-pooled frozen word embeddings. The embedding table is not pickled."""

    def __init__(self, embedder):
        self.embedder = embedder

    def __getstate__(self):
        d = self.__dict__.copy()
        d["embedder"] = None
        return d

    def attach(self, embedder):
        self.embedder = embedder

    def known_fraction(self, texts):
        _, n_tok, n_known = self.embedder.embed(texts)
        return np.where(n_tok > 0, n_known / np.maximum(n_tok, 1), 0.0)


class PooledLRModel(_PooledBase):
    """Mean-pooled GloVe (Chapter 5) -> standardize -> logistic regression (Chapter 4)."""

    kind = "pooled_lr"

    def __init__(self, embedder, C=1.0):
        super().__init__(embedder)
        self.C = C

    def fit(self, texts, y, dev_texts=None, dev_y=None):
        X, _, _ = self.embedder.embed(texts)
        self.scaler = StandardScaler().fit(X)
        self.clf = LogisticRegression(C=self.C, max_iter=5000).fit(self.scaler.transform(X), y)
        return self

    def predict_proba(self, texts):
        X, _, _ = self.embedder.embed(texts)
        return self.clf.predict_proba(self.scaler.transform(X))[:, 1]

    def n_params(self):
        return int(self.clf.coef_.size + 1)


class PooledFFNModel(_PooledBase):
    """Same pooled features -> one-hidden-layer feedforward network (Chapter 6)."""

    kind = "pooled_ffn"

    def __init__(self, embedder, seed=0, **ffn_kwargs):
        super().__init__(embedder)
        self.seed, self.ffn_kwargs = seed, ffn_kwargs

    def fit(self, texts, y, dev_texts=None, dev_y=None):
        X, _, _ = self.embedder.embed(texts)
        self.scaler = StandardScaler().fit(X)
        Xd = self.scaler.transform(self.embedder.embed(dev_texts)[0]) if dev_texts is not None else None
        self.net = FFNClassifier(seed=self.seed, **self.ffn_kwargs)
        self.net.fit(self.scaler.transform(X), np.asarray(y), Xd, None if dev_y is None else np.asarray(dev_y))
        return self

    def predict_proba(self, texts):
        X, _, _ = self.embedder.embed(texts)
        return self.net.predict_proba(self.scaler.transform(X))

    def n_params(self):
        return self.net.n_params()


# ---- registry --------------------------------------------------------------------------------
def expand_grid(grid: dict) -> list:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def needs_embeddings(model_cfg: dict) -> bool:
    return model_cfg["kind"] in ("pooled_lr", "pooled_ffn")


def build_model(name: str, cfg: dict, hp: dict, embedder, seed: int):
    mc = cfg["models"][name]
    kind, fixed = mc["kind"], mc.get("fixed", {})
    if kind == "tfidf_lr":
        return TfidfLRModel(ngram_range=mc["ngram_range"], C=hp["C"])
    if kind == "pooled_lr":
        return PooledLRModel(embedder, C=hp["C"])
    if kind == "pooled_ffn":
        return PooledFFNModel(embedder, seed=seed, **{**fixed, **hp})
    if kind == "transformer":
        from .transformer import TransformerModel

        return TransformerModel(hf_name=mc["hf_name"], revision=mc.get("revision"), seed=seed, **{**fixed, **hp})
    raise ValueError(f"unknown model kind '{kind}'")


def load_model(name: str, cfg: dict, path, embedder):
    kind = cfg["models"][name]["kind"]
    if kind == "transformer":
        from .transformer import TransformerModel

        return TransformerModel.load(path)
    cls = {"tfidf_lr": TfidfLRModel, "pooled_lr": PooledLRModel, "pooled_ffn": PooledFFNModel}[kind]
    return cls.load(path, embedder)
