"""Truth-free accuracy and explainability measures from the SAFE AI framework.

Simple idea
-----------
In real life nobody knows the true default rule, so validators judge a model
by measures they CAN compute: how well it ranks risky borrowers (accuracy)
and how much its predictions depend on each characteristic (explainability).
We compute these measures and then check, using our answer key, whether they
point to the model whose explanations are actually right.

Scientific description
----------------------
* RGA, Rank Graduation Accuracy (Giudici & Raffinetti, 2025, ADAC):
  concordance between the ranks of predictions and observed responses,
      RGA = (C(yhat) - C_min) / (C_max - C_min),
  C(yhat) = sum_i i * y_(i|yhat) with y ordered by increasing yhat (ties
  averaged), C_max / C_min the same sum with y ordered increasingly /
  decreasingly.
* RGE, Rank Graduation Explainability (Babaei, Giudici & Raffinetti, 2025,
  ESWA): importance of feature k as 1 - RGA(yhat, yhat_{-k}), the loss of
  rank concordance between full-model predictions and predictions without
  feature k. Both "refit" (drop the column and re-train) and "mask"
  (replace the column by background values) variants are available.
  Choices used in the paper (stated in its Section 4): the "refit" variant,
  re-training on a subsample of at most 20,000 borrowers, evaluated on 5,000
  test borrowers. The "mask" variant is kept for comparison. Whether refit or
  mask matches the authors' intended definition is an open question we put to
  the method's authors.
* Lorenz Zonoid of predictions (Giudici & Raffinetti, 2020): the Gini
  coefficient of non-negative predictions, 2 Cov(yhat, r(yhat)) / (n mean).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def _concordance(y: np.ndarray, order_by: np.ndarray) -> float:
    y = np.asarray(y, float)
    r = rankdata(order_by, method="average")
    # average y within ties of order_by, then sum rank-position * y
    uniq, inv = np.unique(r, return_inverse=True)
    y_avg = np.bincount(inv, weights=y) / np.bincount(inv)
    y_ord = y_avg[inv][np.argsort(r, kind="stable")]
    i = np.arange(1, y.size + 1)
    return float(np.sum(i * y_ord))


def rga(y: np.ndarray, yhat: np.ndarray) -> float:
    y = np.asarray(y, float)
    i = np.arange(1, y.size + 1)
    cmax = float(np.sum(i * np.sort(y)))
    cmin = float(np.sum(i * np.sort(y)[::-1]))
    if cmax == cmin:
        return float("nan")
    return (_concordance(y, yhat) - cmin) / (cmax - cmin)


def rge(model_factory, X_train, y_train, X_test, yhat_full, mode: str = "refit",
        background=None, fitted_model=None, seed: int = 0) -> np.ndarray:
    """RGE_k = 1 - RGA(yhat_full, yhat_without_k) for every feature k.

    mode="refit": model_factory() is re-trained without column k.
    mode="mask":  fitted_model is used, column k replaced by background values.
    """
    p = X_train.shape[1]
    out = np.zeros(p)
    rng = np.random.default_rng(seed)
    for k in range(p):
        keep = [j for j in range(p) if j != k]
        if mode == "refit":
            m = model_factory().fit(X_train[:, keep], y_train)
            yk = m.predict_proba(X_test[:, keep])
        else:  # mask: average prediction over background values of column k
            bg = background[rng.choice(len(background), size=min(50, len(background)), replace=False), k]
            yk = np.zeros(X_test.shape[0])
            for v in bg:
                Xm = X_test.copy(); Xm[:, k] = v
                yk += fitted_model.predict_proba(Xm)
            yk /= bg.size
        out[k] = 1.0 - rga(yhat_full, yk)
    return out


def lorenz_zonoid(yhat: np.ndarray) -> float:
    yhat = np.asarray(yhat, float)
    n, mu = yhat.size, yhat.mean()
    if mu <= 0:
        return float("nan")
    r = rankdata(yhat, method="average")
    return float(2 * np.cov(yhat, r, bias=True)[0, 1] / (n * mu))
