"""The three credit-risk models under test.

Simple idea
-----------
* Scorecard: the classic bank model. Each characteristic is cut into bands,
  each band gets points, points are added up. Easy to read, but it can only
  add effects, never combine them.
* Gradient boosting: many small decision trees, each fixing the errors of
  the previous ones. Flexible and usually the most accurate on tables.
* Neural network: layers of simple units that can learn smooth curves and
  combinations of inputs.

Scientific description
----------------------
* LogisticScorecard: quantile binning (10 bins; integer features use their
  own levels when there are few) -> Weight-of-Evidence encoding -> L2
  logistic regression. Its log-odds is additive in per-feature terms
  beta_j * WoE_j(x_j), so its interventional SHAP values are exact.
* GBM: XGBoost (hist), early stopping on a validation split.
* NeuralNet: standardised inputs -> MLP (64, 32) with ReLU, Adam, early
  stopping (scikit-learn).
All models expose decision_function(X) = predicted log-odds, so that every
explanation is computed on the same scale as the truth.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def _split(y, seed: int, X=None, group_duplicates: bool = False):
    """80/20 train/validation split for early stopping.

    With group_duplicates=True and copies of rows present (bootstrap refits), identical rows are kept on the same side, so the validation rows are
    never copies of training rows (otherwise early stopping never triggers on a bootstrap sample). With False the
    split is the original one, unchanged.
    """
    rng = np.random.default_rng(seed)
    if group_duplicates:
        _, inv = np.unique(np.asarray(X, float), axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        group_duplicates = inv.max() + 1 < len(y)        # only when there are copies of rows
    if not group_duplicates:
        idx = rng.permutation(len(y)); cut = int(0.8 * len(y))
        return idx[:cut], idx[cut:]
    groups = rng.permutation(inv.max() + 1)
    val_groups = groups[int(0.8 * groups.size):]
    va = np.isin(inv, val_groups)
    return np.where(~va)[0], np.where(va)[0]


class LogisticScorecard:
    name = "Scorecard"

    def __init__(self, n_bins: int = 10, C: float = 1.0, eps: float = 0.5):
        self.n_bins, self.C, self.eps = n_bins, C, eps

    def _bin(self, j: int, x: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.edges_[j], x, side="right")

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, float)
        self.edges_, self.woe_ = [], []
        pos, neg = y.sum(), (1 - y).sum()
        for j in range(X.shape[1]):
            x = X[:, j]
            q = np.unique(np.quantile(x, np.linspace(0, 1, self.n_bins + 1)[1:-1]))
            self.edges_.append(q)
            b = np.searchsorted(q, x, side="right")
            nb = q.size + 1
            bad = np.bincount(b, weights=y, minlength=nb) + self.eps
            good = np.bincount(b, weights=1 - y, minlength=nb) + self.eps
            self.woe_.append(np.log((bad / pos) / (good / neg)))
        W = self.transform(X)
        self.lr_ = LogisticRegression(C=self.C, max_iter=2000).fit(W, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        return np.column_stack([self.woe_[j][self._bin(j, X[:, j])] for j in range(X.shape[1])])

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self.lr_.decision_function(self.transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.lr_.predict_proba(self.transform(X))[:, 1]

    def exact_shap(self, X: np.ndarray, background: np.ndarray) -> np.ndarray:
        """Exact interventional SHAP (additive model): beta_j*(WoE_j(x) - E WoE_j)."""
        W, Wb = self.transform(X), self.transform(background)
        return self.lr_.coef_[0] * (W - Wb.mean(axis=0))


class GBM:
    name = "GBM"

    def __init__(self, seed: int = 0, **params):
        self.seed = seed
        self.params = dict(n_estimators=2000, learning_rate=0.03, max_depth=4,
                           subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                           reg_lambda=1.0, tree_method="hist", early_stopping_rounds=100,
                           eval_metric="logloss")
        self.params.update(params)

    def fit(self, X, y, X_val=None, y_val=None):
        import xgboost as xgb
        if X_val is None:
            tr, va = _split(y, self.seed, X, getattr(self, "group_duplicates", False))
            X, X_val, y, y_val = X[tr], X[va], y[tr], y[va]
        self.model_ = xgb.XGBClassifier(random_state=self.seed, **self.params)
        self.model_.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
        return self

    def decision_function(self, X):
        return self.model_.predict(np.asarray(X, float), output_margin=True)

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, float))[:, 1]


class NeuralNet:
    """MLP with early stopping on validation LOG LOSS and a small tuning grid.

    scikit-learn's built-in early stopping monitors validation accuracy, which
    with rare defaults rewards a constant prediction and stops training almost
    at once. Here each epoch is one partial_fit pass; the weights with the lowest
    validation log loss are kept (patience 20 epochs). The grid (2 widths x
    3 L2 penalties) is searched on the same 20% validation split.
    """
    name = "NeuralNet"
    GRID = [((64, 32), 1e-4), ((64, 32), 1e-3), ((64, 32), 1e-2),
            ((32, 16), 1e-4), ((32, 16), 1e-3), ((32, 16), 1e-2)]

    def __init__(self, seed: int = 0, hidden=None, alpha=None, max_epochs: int = 300, patience: int = 20):
        self.seed, self.hidden, self.alpha = seed, hidden, alpha
        self.max_epochs, self.patience = max_epochs, patience

    def _train(self, Xtr, ytr, Xva, yva, hidden, alpha):
        import copy
        from sklearn.metrics import log_loss
        m = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, learning_rate_init=1e-3,
                          batch_size=256, random_state=self.seed)
        best, best_state, wait = np.inf, None, 0
        for _ in range(self.max_epochs):
            m.partial_fit(Xtr, ytr, classes=np.array([0, 1]))
            ll = log_loss(yva, np.clip(m.predict_proba(Xva)[:, 1], 1e-12, 1 - 1e-12), labels=[0, 1])
            if ll < best - 1e-6:
                best, best_state, wait = ll, (copy.deepcopy(m.coefs_), copy.deepcopy(m.intercepts_)), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        m.coefs_, m.intercepts_ = best_state
        return m, best

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.sc_ = StandardScaler().fit(X)
        Z = self.sc_.transform(X)
        tr, va = _split(y, self.seed, X, getattr(self, "group_duplicates", False))
        grid = ([(self.hidden, 1e-3 if self.alpha is None else self.alpha)] if self.hidden is not None else self.GRID)
        best = (np.inf, None)
        for h, a in grid:
            m, ll = self._train(Z[tr], y[tr], Z[va], y[va], h, a)
            if ll < best[0]:
                best = (ll, m, h, a)
        _, self.model_, self.hidden_, self.alpha_ = best
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(self.sc_.transform(np.asarray(X, float)))[:, 1]

    def decision_function(self, X):
        p = np.clip(self.predict_proba(X), 1e-12, 1 - 1e-12)
        return logit(p)


class LogitRaw:
    """Plain logistic regression on standardised raw characteristics (no binning).

    Additive and linear in each input, so interventional SHAP is exact:
    phi_j = beta_j * (z_j - mean_background z_j).
    """
    name = "LogitRaw"

    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, X, y):
        self.sc_ = StandardScaler().fit(X)
        self.lr_ = LogisticRegression(C=self.C, max_iter=2000).fit(self.sc_.transform(X), y)
        return self

    def decision_function(self, X):
        return self.lr_.decision_function(self.sc_.transform(np.asarray(X, float)))

    def predict_proba(self, X):
        return self.lr_.predict_proba(self.sc_.transform(np.asarray(X, float)))[:, 1]

    def exact_shap(self, X, background):
        Z, Zb = self.sc_.transform(X), self.sc_.transform(background)
        return self.lr_.coef_[0] * (Z - Zb.mean(axis=0))


class GAM:
    """Glass-box additive model: per-feature quantile transform -> cubic B-spline
    basis (6 knots) -> L2 logistic regression. Its log-odds is a sum of one smooth
    curve per characteristic, so interventional SHAP is exact (sum of each
    feature's basis terms minus their background mean)."""
    name = "GAM"

    def __init__(self, n_knots: int = 6, C: float = 1.0):
        self.n_knots, self.C = n_knots, C

    def _basis(self, X):
        from sklearn.preprocessing import SplineTransformer
        U = self.qt_.transform(np.asarray(X, float))
        return self.sp_.transform(U)

    def fit(self, X, y):
        from sklearn.preprocessing import QuantileTransformer, SplineTransformer
        X = np.asarray(X, float)
        self.qt_ = QuantileTransformer(n_quantiles=min(200, len(X)), output_distribution="uniform", subsample=200_000,
                                       random_state=0).fit(X)
        self.sp_ = SplineTransformer(n_knots=self.n_knots, degree=3, extrapolation="constant").fit(self.qt_.transform(X))
        self.p_ = X.shape[1]
        self.lr_ = LogisticRegression(C=self.C, max_iter=3000).fit(self._basis(X), y)
        return self

    def decision_function(self, X):
        return self.lr_.decision_function(self._basis(X))

    def predict_proba(self, X):
        return self.lr_.predict_proba(self._basis(X))[:, 1]

    def exact_shap(self, X, background):
        B, Bb = self._basis(X), self._basis(background)
        contrib = self.lr_.coef_[0] * (B - Bb.mean(axis=0))
        k = B.shape[1] // self.p_
        return contrib.reshape(len(B), self.p_, k).sum(axis=2)


class ScorecardIV(LogisticScorecard):
    """WoE scorecard with information-value screening, as practitioners build it:
    characteristics with IV < 0.02 ("not predictive") are dropped."""
    name = "ScorecardIV"

    def __init__(self, iv_min: float = 0.02, **kw):
        super().__init__(**kw)
        self.iv_min = iv_min

    def fit(self, X, y):
        super().fit(X, y)                       # bins, WoE and a full fit
        X = np.asarray(X, float); pos, neg = y.sum(), (1 - y).sum()
        iv = []                                 # IV on coarse classes (5 quantile bins), as in practice
        for j in range(X.shape[1]):
            q = np.unique(np.quantile(X[:, j], [0.2, 0.4, 0.6, 0.8]))
            b = np.searchsorted(q, X[:, j], side="right"); nb = q.size + 1
            bad = (np.bincount(b, weights=y, minlength=nb) + self.eps) / pos
            good = (np.bincount(b, weights=1 - y, minlength=nb) + self.eps) / neg
            iv.append(float(np.sum((bad - good) * np.log(bad / good))))
        self.iv_ = np.array(iv)
        self.keep_ = self.iv_ >= self.iv_min
        W = self.transform(X)
        self.lr_ = LogisticRegression(C=self.C, max_iter=2000).fit(W, y)
        return self

    def transform(self, X):
        W = super().transform(X)
        if hasattr(self, "keep_"):
            W = W * self.keep_          # dropped characteristics contribute nothing
        return W


MODELS = {"Scorecard": LogisticScorecard, "ScorecardIV": ScorecardIV, "LogitRaw": LogitRaw, "GAM": GAM,
          "GBM": GBM, "NeuralNet": NeuralNet}


def make_model(name: str, seed: int = 0):
    """Instantiate a model by name; only the stochastic models take a seed."""
    cls = MODELS[name]
    return cls(seed=seed) if name in ("GBM", "NeuralNet") else cls()
