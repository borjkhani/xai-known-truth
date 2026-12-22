"""Rank-graduation scores of an explanation method (v4.0, following Giudici & Kolesnikov 2026, MLWA 23:100821).

Simple idea
-----------
Each score asks how an explanation holds up when a test is made gradually harder, and takes the area under the
resulting curve, so that a method that keeps its quality longer scores higher (all scores lie in [0, 1]).

* AURGA (fidelity): the true explanation plays the role of Y and the estimated explanation the role of Y-hat in the
  Rank Graduation Accuracy, RGA(Y, Y-hat). The test is made harder by removing training data (smaller samples).
* AURGE (explainability / concentration): remove the variables one by one in the order of the explainer's own
  estimated importance and measure how far the model's predictions move away from the full predictions,
  RGE_k = 1 - RGA(y-hat_full, y-hat_without top k). A faithful, concentrated explanation makes them move fastest.
* AURGR (robustness): add Gaussian noise of increasing intensity to all inputs and compare the explanation on noisy
  inputs with the clean one, RGR(alpha) = RGA(clean explanation, noisy explanation).

Removed variables are masked by the values of a background borrower (the same fitted model is used throughout).
"""
from __future__ import annotations

import numpy as np

from .safe_metrics import rga

_trapz = getattr(np, "trapezoid", None) or np.trapz


def _area(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    return float(_trapz(y, x) / (x[-1] - x[0]))


# ------------------------------------------------------------------ fidelity
def rga_explanation(true_imp, est_imp) -> float:
    """RGA with the true importance as Y and the estimated importance as Y-hat (1 = same ordering of the values)."""
    return float(rga(np.asarray(true_imp, float), np.asarray(est_imp, float)))


def aurga(sizes, rga_values, n_max=None) -> float:
    """Area under RGA as training data are removed: x = share of data removed, from 0 (n_max) to 1 - n_min/n_max."""
    s = np.asarray(sizes, float); v = np.asarray(rga_values, float)
    o = np.argsort(-s); s, v = s[o], v[o]
    n_max = n_max or s[0]
    return _area(1 - s / n_max, v)


# ------------------------------------------------------------------ explainability (deletion curve)
def deletion_curve(model, X, background, order, n_draws: int = 5, seed: int = 0) -> np.ndarray:
    """c_k = RGA(y-hat_full, y-hat with the first k variables of `order` masked), k = 0..K.

    Masking: each test row takes the masked variables from a randomly drawn background row (jointly), averaged over
    n_draws draws.
    """
    rng = np.random.default_rng(seed)
    full = model.predict_proba(X)
    K = X.shape[1]
    idx = [rng.integers(0, len(background), len(X)) for _ in range(n_draws)]
    c = np.ones(K + 1)
    for k in range(1, K + 1):
        cols = list(order[:k])
        p = np.zeros(len(X))
        for d in range(n_draws):
            Xm = X.copy(); Xm[:, cols] = background[idx[d]][:, cols]
            p += model.predict_proba(Xm)
        c[k] = rga(full, p / n_draws)
    return c


def aurge(curve) -> float:
    """Area under RGE_k = 1 - c_k, rescaled so that losing all ranking at once (c = 0.5 from k = 1) gives 1."""
    c = np.asarray(curve, float); K = len(c) - 1
    g = np.clip(2 * (1 - c), 0, 1)
    return _area(np.arange(K + 1) / K, g)


# ------------------------------------------------------------------ robustness (input noise)
def add_noise(X, sd, alpha: float, seed: int = 0, cols=None) -> np.ndarray:
    """X + N(0, (alpha * sd_j)^2) on column j, for every column or only for `cols` (e.g. the continuous ones).

    The random draws are made for every column, so a given seed perturbs a column the same way whether or not the
    other columns are included."""
    if alpha == 0:
        return X.copy()
    rng = np.random.default_rng(seed)
    e = rng.normal(size=X.shape) * (alpha * np.asarray(sd, float))[None, :]
    if cols is not None:
        keep = np.ones(X.shape[1], bool); keep[list(cols)] = False
        e[:, keep] = 0.0
    return X + e


def aurgr(alphas, rgr_values) -> float:
    """Area under RGR(alpha) over the noise levels, with RGR(0) = 1."""
    a = np.asarray(alphas, float); v = np.asarray(rgr_values, float)
    if a[0] != 0:
        a = np.r_[0.0, a]; v = np.r_[1.0, v]
    return _area(a, v)


# ------------------------------------------------------------------ RGE explainer with refits done once
class RGERefits:
    """RGE_k = 1 - RGA(y-hat_full, y-hat of the model refitted without k); the K refits are fitted once and can then be
    evaluated on clean or noisy test inputs."""

    def __init__(self, factory, X, y):
        self.K = X.shape[1]
        self.models = []
        for k in range(self.K):
            keep = [j for j in range(self.K) if j != k]
            self.models.append((keep, factory().fit(X[:, keep], y)))

    def importance(self, model, X_test) -> np.ndarray:
        full = model.predict_proba(X_test)
        return np.abs(np.array([1.0 - rga(full, m.predict_proba(X_test[:, keep])) for keep, m in self.models]))


# ---------------------------------------------------------------- explanation-based explainability (v4.1)
class MaskedModel:
    """The fitted model with some variables removed: they are held at fixed values (their training means) inside the
    model, so its output no longer depends on them. Every other attribute is passed through to the fitted model."""

    def __init__(self, model, cols, values):
        self._m = model
        self._cols = np.asarray(list(cols), int)
        self._vals = np.asarray(values, float)[self._cols] if len(self._cols) else np.zeros(0)

    def _fix(self, X):
        X = np.array(X, dtype=float, copy=True)
        if self._cols.size:
            X[..., self._cols] = self._vals
        return X

    def decision_function(self, X):
        return self._m.decision_function(self._fix(X))

    def predict_proba(self, X):
        return self._m.predict_proba(self._fix(X))

    def __getattr__(self, name):
        return getattr(self._m, name)


def mask_columns(X, cols, values) -> np.ndarray:
    """Copy of X with the columns `cols` set to `values[cols]`."""
    X = np.array(X, dtype=float, copy=True)
    cols = list(cols)
    if cols:
        X[:, cols] = np.asarray(values, float)[cols]
    return X


def rge_explanation_curve(importance_fn, full_importance, order, values) -> np.ndarray:
    """c_k = RGA(I-hat, I-hat_k), k = 0..K, where I-hat_k is the explanation after removing the first k variables of
    `order`: importance_fn(cols) must return the explainer's global importance with those variables removed (held at
    `values`); the removed variables get importance zero. AURGE is then aurge(c)."""
    I = np.asarray(full_importance, float); K = len(I)
    c = np.ones(K + 1)
    for k in range(1, K + 1):
        cols = list(order[:k])
        Ik = np.asarray(importance_fn(cols), float).copy()
        Ik[cols] = 0.0
        c[k] = rga(I, Ik)
    return c
