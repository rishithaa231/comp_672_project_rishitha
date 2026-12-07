import numpy as np

from sentproj.ffn import FFNClassifier


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((12, 5))
    y = rng.integers(0, 2, 12).astype(float)
    net = FFNClassifier(hidden=7, dropout=0.0, weight_decay=0.0, seed=1)
    net.init_params(5, rng)
    _, grads = net.loss_and_grads(X, y)
    eps = 1e-6
    for name, arr in net.p.items():
        flat = arr.reshape(-1)
        for j in rng.choice(flat.size, size=min(6, flat.size), replace=False):
            old = flat[j]
            flat[j] = old + eps
            lp, _ = net.loss_and_grads(X, y)
            flat[j] = old - eps
            lm, _ = net.loss_and_grads(X, y)
            flat[j] = old
            num = (lp - lm) / (2 * eps)
            assert abs(num - grads[name].reshape(-1)[j]) < 1e-6, name


def test_learns_a_nonlinear_task_that_a_linear_model_cannot():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (1500, 2))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(float)          # XOR-like
    tr, dv = slice(0, 1000), slice(1000, 1500)
    net = FFNClassifier(hidden=32, dropout=0.0, lr=0.01, max_epochs=80, patience=15, seed=0)
    net.fit(X[tr], y[tr], X[dv], y[dv])
    acc = ((net.predict_proba(X[dv]) >= 0.5) == y[dv]).mean()
    assert acc > 0.9


def test_same_seed_same_result_and_dropout_runs():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((200, 6))
    y = (X[:, 0] > 0).astype(float)
    a = FFNClassifier(hidden=16, dropout=0.3, max_epochs=5, seed=3).fit(X, y)
    b = FFNClassifier(hidden=16, dropout=0.3, max_epochs=5, seed=3).fit(X, y)
    assert np.allclose(a.predict_proba(X), b.predict_proba(X))
    assert a.n_params() == 6 * 16 + 16 + 16 + 1
