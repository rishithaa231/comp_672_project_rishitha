"""Pretrained word embeddings and mean pooling (order-free sentence representation)."""
from __future__ import annotations

import hashlib

import numpy as np

from .text import tokenize


class RandomEmbeddings:
    """Deterministic pseudo-embeddings for smoke tests only. They carry no sentiment signal."""

    def __init__(self, dim: int = 50):
        self.vector_size = dim

    @staticmethod
    def _h(w: str) -> int:
        return int(hashlib.sha1(w.encode("utf-8")).hexdigest()[:8], 16)

    def __contains__(self, w: str) -> bool:
        return self._h(w) % 10 != 0          # ~10% of words are "unknown", to exercise OOV handling

    def __getitem__(self, w: str):
        return np.random.RandomState(self._h(w)).randn(self.vector_size).astype(np.float32)


def load_embeddings(emb_cfg: dict):
    """Return (lookup, dim). `lookup` supports `w in lookup` and `lookup[w]`."""
    backend = emb_cfg["backend"]
    if backend == "random":
        lk = RandomEmbeddings(emb_cfg.get("dim", 50))
        return lk, lk.vector_size
    if backend == "gensim":
        import gensim.downloader as api

        kv = api.load(emb_cfg["name"])
        return kv, kv.vector_size
    raise ValueError(f"unknown embedding backend '{backend}'")


class PooledEmbedder:
    """Mean of the word vectors of the known tokens of a sentence; zero vector if none are known."""

    def __init__(self, lookup, dim: int):
        self.lookup = lookup
        self.dim = dim

    def embed(self, texts):
        n = len(texts)
        X = np.zeros((n, self.dim), dtype=np.float32)
        n_tok = np.zeros(n, dtype=int)
        n_known = np.zeros(n, dtype=int)
        for i, t in enumerate(texts):
            toks = tokenize(t) if isinstance(t, str) else []
            vecs = [self.lookup[w] for w in toks if w in self.lookup]
            n_tok[i], n_known[i] = len(toks), len(vecs)
            if vecs:
                X[i] = np.mean(vecs, axis=0)
        return X, n_tok, n_known
