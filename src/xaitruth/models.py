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
            rng = np.random.default_rng(self.seed)
            idx = rng.permutation(len(y)); cut = int(0.8 * len(y))
            X, X_val, y, y_val = X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]
        self.model_ = xgb.XGBClassifier(random_state=self.seed, **self.params)
        self.model_.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
        return self

    def decision_function(self, X):
        return self.model_.predict(np.asarray(X, float), output_margin=True)

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, float))[:, 1]


class NeuralNet:
    name = "NeuralNet"

    def __init__(self, seed: int = 0, hidden=(64, 32), alpha: float = 1e-3):
        self.seed, self.hidden, self.alpha = seed, hidden, alpha

    def fit(self, X, y):
        self.sc_ = StandardScaler().fit(X)
        self.model_ = MLPClassifier(hidden_layer_sizes=self.hidden, alpha=self.alpha,
                                    early_stopping=True, validation_fraction=0.2,
                                    n_iter_no_change=20, max_iter=500,
                                    random_state=self.seed).fit(self.sc_.transform(X), y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(self.sc_.transform(np.asarray(X, float)))[:, 1]

    def decision_function(self, X):
        p = np.clip(self.predict_proba(X), 1e-12, 1 - 1e-12)
        return logit(p)


MODELS = {"Scorecard": LogisticScorecard, "GBM": GBM, "NeuralNet": NeuralNet}
