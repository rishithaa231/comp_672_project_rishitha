"""One-hidden-layer feedforward classifier written from scratch in NumPy (course Chapter 6).

x -> Linear(d, h) -> ReLU -> (inverted) Dropout -> Linear(h, 1) -> sigmoid, trained with binary
cross-entropy, minibatch Adam, and early stopping on dev accuracy. Gradients are derived by hand and
verified against finite differences in tests/test_ffn.py.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit


class FFNClassifier:
    def __init__(self, hidden=128, dropout=0.3, lr=1e-3, batch_size=64, max_epochs=60, patience=6,
                 weight_decay=0.0, seed=0):
        self.hidden, self.dropout, self.lr = hidden, dropout, lr
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.weight_decay, self.seed = weight_decay, seed
        self.p: dict = {}
        self.history: list = []

    # ---- parameters -------------------------------------------------------------------------
    def init_params(self, d: int, rng) -> None:
        h = self.hidden
        self.p = {"W1": rng.standard_normal((d, h)) * np.sqrt(2.0 / d), "b1": np.zeros(h),
                  "W2": rng.standard_normal((h, 1)) * np.sqrt(1.0 / h), "b2": np.zeros(1)}

    def n_params(self) -> int:
        return int(sum(v.size for v in self.p.values()))

    # ---- forward / backward -----------------------------------------------------------------
    def forward(self, X, train=False, rng=None):
        z1 = X @ self.p["W1"] + self.p["b1"]
        a1 = np.maximum(z1, 0.0)
        mask = None
        if train and self.dropout > 0:
            mask = (rng.random(a1.shape) >= self.dropout) / (1.0 - self.dropout)
            a1 = a1 * mask
        logits = (a1 @ self.p["W2"] + self.p["b2"]).ravel()
        return logits, (z1, a1, mask)

    def loss_and_grads(self, X, y, train=False, rng=None):
        logits, (z1, a1, mask) = self.forward(X, train=train, rng=rng)
        n = len(y)
        loss = float(np.mean(np.logaddexp(0.0, logits) - y * logits))   # stable BCE-with-logits
        dlog = ((expit(logits) - y) / n)[:, None]
        g = {"W2": a1.T @ dlog, "b2": dlog.sum(0)}
        da1 = dlog @ self.p["W2"].T
        if mask is not None:
            da1 = da1 * mask
        dz1 = da1 * (z1 > 0)
        g["W1"] = X.T @ dz1
        g["b1"] = dz1.sum(0)
        if self.weight_decay:
            for k in ("W1", "W2"):
                g[k] = g[k] + self.weight_decay * self.p[k]
        return loss, g

    def _adam(self, g, t, b1=0.9, b2=0.999, eps=1e-8):
        for k in self.p:
            self._m[k] = b1 * self._m[k] + (1 - b1) * g[k]
            self._v[k] = b2 * self._v[k] + (1 - b2) * g[k] ** 2
            mhat = self._m[k] / (1 - b1 ** t)
            vhat = self._v[k] / (1 - b2 ** t)
            self.p[k] = self.p[k] - self.lr * mhat / (np.sqrt(vhat) + eps)

    # ---- training / inference ---------------------------------------------------------------
    def fit(self, X, y, X_dev=None, y_dev=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        self.init_params(X.shape[1], rng)
        self._m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.p.items()}
        best_acc, best_p, bad, t = -1.0, None, 0, 0
        self.history = []
        for epoch in range(self.max_epochs):
            perm = rng.permutation(len(X))
            losses = []
            for s in range(0, len(X), self.batch_size):
                b = perm[s:s + self.batch_size]
                loss, g = self.loss_and_grads(X[b], y[b], train=True, rng=rng)
                t += 1
                self._adam(g, t)
                losses.append(loss)
            rec = {"epoch": epoch + 1, "train_loss": float(np.mean(losses))}
            stop = False
            if X_dev is not None:
                acc = float(((self.predict_proba(X_dev) >= 0.5) == np.asarray(y_dev)).mean())
                rec["dev_acc"] = acc
                if acc > best_acc + 1e-9:
                    best_acc, best_p, bad = acc, {k: v.copy() for k, v in self.p.items()}, 0
                else:
                    bad += 1
                    stop = bad >= self.patience
            self.history.append(rec)
            if stop:
                break
        if best_p is not None:
            self.p = best_p
        return self

    def predict_proba(self, X):
        logits, _ = self.forward(np.asarray(X, dtype=np.float64))
        return expit(logits)
