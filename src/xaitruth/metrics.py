"""Scores that compare an explanation with the known truth.

Simple idea
-----------
We grade each explanation like an exam against the answer key:
did it name the right characteristics, in the right order, pushing in the
right direction, and did it avoid blaming innocent look-alikes? For each
borrower we also check whether the top "reasons for decline" are the true
ones, because that is what a customer is told.

Scientific description
----------------------
Global (feature level), with importance I_j = mean_i |phi_ij|:
* rank_spearman, rank_kendall: rank agreement of I with I*.
* driver_recall_at_k: share of the k truly most important features that are
  in the estimated top k (k = number of strong drivers by default).
* null_mass: share of total estimated importance given to features whose
  true effect is zero (proxies + noise). Truth is 0 for the interventional
  key.
* sign_agreement: share of true drivers whose estimated effect direction
  (sign of corr(x_j, phi_j)) matches the truth.
Local (borrower level):
* local_rel_error: ||phi_i - phi*_i|| / ||phi*_i||, median over borrowers.
* local_corr: median over borrowers of corr(phi_i, phi*_i) across features.
* reason_code_agreement: mean Jaccard overlap between the top-k
  risk-increasing features of phi_i and of phi*_i (adverse-action reasons).
Shapes:
* shape_error: L2 distance between the estimated and the true centred effect
  curves, on a grid, normalised by the true curve's spread.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr


def rank_spearman(I_hat, I_true) -> float:
    return float(spearmanr(I_hat, I_true).statistic)


def rank_kendall(I_hat, I_true) -> float:
    return float(kendalltau(I_hat, I_true).statistic)


def driver_recall_at_k(I_hat, I_true, k: int = 5) -> float:
    top_true = set(np.argsort(-np.asarray(I_true))[:k])
    top_hat = set(np.argsort(-np.asarray(I_hat))[:k])
    return len(top_true & top_hat) / k


def null_mass(I_hat, null_idx) -> float:
    I_hat = np.asarray(I_hat, float)
    return float(I_hat[null_idx].sum() / I_hat.sum()) if I_hat.sum() > 0 else float("nan")


def sign_agreement(X, phi_hat, phi_true, driver_idx) -> float:
    ok = []
    for j in driver_idx:
        st = np.sign(np.corrcoef(X[:, j], phi_true[:, j])[0, 1])
        sh = np.sign(np.corrcoef(X[:, j], phi_hat[:, j])[0, 1]) if np.std(phi_hat[:, j]) > 0 else 0
        ok.append(st == sh)
    return float(np.mean(ok))


def local_rel_error(phi_hat, phi_true) -> float:
    num = np.linalg.norm(phi_hat - phi_true, axis=1)
    den = np.linalg.norm(phi_true, axis=1) + 1e-12
    return float(np.median(num / den))


def local_corr(phi_hat, phi_true) -> float:
    c = []
    for a, b in zip(phi_hat, phi_true):
        if np.std(a) > 0 and np.std(b) > 0:
            c.append(np.corrcoef(a, b)[0, 1])
    return float(np.median(c)) if c else float("nan")


def reason_code_agreement(phi_hat, phi_true, k: int = 3) -> float:
    """Mean Jaccard overlap of the top-k risk-increasing features per borrower."""
    scores = []
    for a, b in zip(phi_hat, phi_true):
        tb = {j for j in np.argsort(-b)[:k] if b[j] > 0}
        ta = {j for j in np.argsort(-a)[:k] if a[j] > 0}
        if tb or ta:
            scores.append(len(ta & tb) / len(ta | tb))
    return float(np.mean(scores)) if scores else float("nan")


def shape_error(x_grid, f_hat, f_true) -> float:
    f_hat = np.asarray(f_hat) - np.mean(f_hat)
    f_true = np.asarray(f_true) - np.mean(f_true)
    s = np.std(f_true)
    return float(np.sqrt(np.mean((f_hat - f_true) ** 2)) / s) if s > 0 else float("nan")


def all_global(I_hat, I_true, null_idx, k: int = 5) -> dict:
    return dict(spearman=rank_spearman(I_hat, I_true), kendall=rank_kendall(I_hat, I_true),
                recall_at_k=driver_recall_at_k(I_hat, I_true, k), null_mass=null_mass(I_hat, null_idx))


def all_local(X, phi_hat, phi_true, driver_idx) -> dict:
    return dict(local_rel_error=local_rel_error(phi_hat, phi_true),
                local_corr=local_corr(phi_hat, phi_true),
                reason_codes=reason_code_agreement(phi_hat, phi_true),
                sign_agreement=sign_agreement(X, phi_hat, phi_true, driver_idx))


def declined_reason_codes(pd_hat, phi_hat, phi_true, share: float = 0.2) -> dict:
    """Reason codes as given in practice: only for declined applicants (the
    `share` with the highest predicted PD). Returns top-3 and top-4 Jaccard
    overlap with the true risk-increasing reasons and the rate at which the
    first stated reason is the true first reason."""
    pd_hat = np.asarray(pd_hat)
    k = max(1, int(round(share * len(pd_hat))))
    idx = np.argsort(-pd_hat)[:k]
    a, b = phi_hat[idx], phi_true[idx]
    first = [np.argmax(x) == np.argmax(t) for x, t in zip(a, b) if t.max() > 0]
    return dict(rc_declined_top3=reason_code_agreement(a, b, 3), rc_declined_top4=reason_code_agreement(a, b, 4),
                rc_declined_first=float(np.mean(first)) if first else float("nan"))


# ---------------------------------------------------------------------------
# Concentration and Gini correlation (added after comments by P. Giudici)
# ---------------------------------------------------------------------------
# Simply: "concentration" asks whether an explanation puts most of the weight
# on a few characteristics (a short, parsimonious explanation) or spreads it
# over many. The Gini correlation asks whether two importance vectors agree
# in the *sizes* of the importances as well as in their order.
#
# Scientifically:
# * importance_concentration(I): Gini coefficient (one-dimensional Lorenz
#   Zonoid) of the importance shares, 2 Cov(I, rank(I)) / (K mean(I)); 0 when
#   all K features are equally important, (K-1)/K when one feature carries all
#   (Calzarossa, Giudici & Zieni 2025, Artif. Intell. Rev. 58:150).
# * gini_correlation(x, y) = Cov(x, F_y(y)) / Cov(x, F_x(x)) with empirical
#   cdfs from average ranks (Schechtman & Yitzhaki 1987; bounds [-1, 1] for any
#   marginals, Schechtman & Yitzhaki 1999, Econ. Lett. 63:133). It is not
#   symmetric: G(x, y) uses the values of x and the ranks of y.

def importance_concentration(I) -> float:
    from scipy.stats import rankdata
    I = np.abs(np.asarray(I, float))
    k, mu = I.size, I.mean()
    if mu <= 0:
        return float("nan")
    return float(2 * np.cov(I, rankdata(I), bias=True)[0, 1] / (k * mu))


def gini_correlation(x, y) -> float:
    """G(x, y) = Cov(x, F_y(y)) / Cov(x, F_x(x)): values of x, ranks of y."""
    from scipy.stats import rankdata
    x = np.asarray(x, float); y = np.asarray(y, float)
    den = np.cov(x, rankdata(x), bias=True)[0, 1]
    if den <= 0:
        return float("nan")
    return float(np.cov(x, rankdata(y), bias=True)[0, 1] / den)


def gini_correlations(I_hat, I_true) -> dict:
    """Both directions and their mean, for an estimated and a true importance vector."""
    a, b = gini_correlation(I_hat, I_true), gini_correlation(I_true, I_hat)
    return dict(gini_est_true=a, gini_true_est=b, gini_mean=float(np.nanmean([a, b])))
