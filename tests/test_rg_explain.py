"""Rank-graduation scores of explanations on cases with known answers."""
import numpy as np

from xaitruth.rg_explain import (RGERefits, add_noise, aurga, aurge, aurgr, deletion_curve,
                                 rga_explanation)


class Linear:
    def __init__(self, w):
        self.w = np.asarray(w, float)

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return 1 / (1 + np.exp(-(X @ self.w[: X.shape[1]])))


def test_rga_identical_reversed_random():
    t = np.array([5.0, 3, 2, 1, 0.5, 0.1])
    assert rga_explanation(t, t) == 1.0
    assert abs(rga_explanation(t, -t)) < 1e-12
    rng = np.random.default_rng(0)
    vals = [rga_explanation(t, rng.permutation(t)) for _ in range(4000)]
    assert abs(np.mean(vals) - 0.5) < 0.02


def test_aurga_constant_and_falling():
    assert aurga([100, 50, 20, 10, 5], [1, 1, 1, 1, 1]) == 1.0
    assert aurga([100, 50, 20], [1.0, 0.8, 0.6]) < 1.0


def test_aurge_true_order_beats_reversed():
    rng = np.random.default_rng(1)
    w = np.array([3.0, 2, 1, 0.5, 0, 0])
    X = rng.normal(size=(1000, 6)); B = rng.normal(size=(200, 6))
    m = Linear(w)
    good = aurge(deletion_curve(m, X, B, np.argsort(-w), seed=2))
    bad = aurge(deletion_curve(m, X, B, np.argsort(w), seed=2))
    assert good > bad + 0.2
    c = deletion_curve(m, X, B, np.argsort(-w), seed=2)
    assert c[0] == 1.0 and abs(c[-1] - 0.5) < 0.1          # everything masked: about random ranking


def test_aurgr_and_noise():
    assert aurgr([0.1, 0.2, 0.3, 0.4, 0.5], [1, 1, 1, 1, 1]) == 1.0
    assert aurgr([0.1, 0.5], [0.9, 0.7]) < 1.0
    X = np.ones((10, 3))
    assert np.array_equal(add_noise(X, [1, 1, 1], 0.0), X)
    assert not np.array_equal(add_noise(X, [1, 1, 1], 0.2, seed=1), X)


def test_rge_refits_rank_strong_feature_first():
    rng = np.random.default_rng(3)
    w = np.array([2.0, 0.5, 0.0])
    X = rng.normal(size=(500, 3)); y = (rng.random(500) < 1 / (1 + np.exp(-X @ w))).astype(int)
    from sklearn.linear_model import LogisticRegression

    class LR:
        def fit(self, X, y):
            self.m = LogisticRegression().fit(X, y); return self
        def predict_proba(self, X):
            return self.m.predict_proba(X)[:, 1]

    full = LR().fit(X, y)
    imp = RGERefits(LR, X, y).importance(full, X)
    assert imp.argmax() == 0 and imp[2] < imp[1]


def test_masked_model_and_explanation_curve():
    import numpy as np
    from xaitruth.rg_explain import MaskedModel, mask_columns, rge_explanation_curve, add_noise, aurge

    class Lin:
        name = "Lin"
        w = np.array([3.0, 2.0, 1.0, 0.0])
        def decision_function(self, X): return np.asarray(X) @ self.w
        def predict_proba(self, X): return 1 / (1 + np.exp(-self.decision_function(X)))

    rng = np.random.default_rng(0); X = rng.normal(size=(500, 4)); mu = X.mean(0)
    m = MaskedModel(Lin(), [0], mu)
    # the masked model ignores column 0 and passes other attributes through
    X2 = X.copy(); X2[:, 0] += 5
    assert np.allclose(m.decision_function(X), m.decision_function(X2)) and m.name == "Lin"
    # permutation-type importance of a masked column is exactly zero
    def imp(cols):
        mm = MaskedModel(Lin(), cols, mu); base = mm.decision_function(X); out = []
        for j in range(4):
            Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j]); out.append(np.mean(np.abs(mm.decision_function(Xp) - base)))
        return np.array(out)
    full = imp([])
    assert imp([0])[0] == 0.0
    c = rge_explanation_curve(imp, full, np.argsort(-full), mu)
    assert c[0] == 1.0 and c[1] < 1.0 and 0 <= aurge(c) <= 1
    assert np.allclose(mask_columns(X, [1], mu)[:, 1], mu[1])
    # continuous-only noise leaves the other columns unchanged
    Xn = add_noise(X, X.std(0), 0.5, seed=1, cols=[0, 2])
    assert np.array_equal(Xn[:, [1, 3]], X[:, [1, 3]]) and not np.array_equal(Xn[:, 0], X[:, 0])
    # same seed, same draw on a column whether or not other columns get noise
    assert np.allclose(add_noise(X, X.std(0), 0.5, seed=1)[:, 0], Xn[:, 0])
