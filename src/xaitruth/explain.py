"""Explanation methods applied to the fitted models.

Simple idea
-----------
These are the tools a bank validator would actually use to ask a model
"why?". Each tool gives either a per-borrower breakdown (local) or a
ranking of which characteristics matter most (global).

Scientific description
----------------------
Local attributions, all on the log-odds scale:
* shap_interventional: Shapley values with an independent (marginal) masker.
  Exact for the scorecard, TreeSHAP (interventional) for GBM, exact
  permutation explainer for the neural network.
* shap_conditional_gaussian: the practitioner's conditional estimate
  (Aas, Jullum & Loland, 2021, Gaussian approach). The validator does NOT
  know the copula; a multivariate normal is fitted to standardised X and used
  to sample the out-of-coalition features.
Global measures:
* permutation_importance: increase in log loss when one column is shuffled.
* shapley_lorenz: Shapley decomposition of the Lorenz Zonoid of predicted
  PDs (Giudici & Raffinetti, 2021) with coalitions evaluated by masking
  (interventional) rather than refitting, sampled by permutations.
* RGE: see safe_metrics.rge.
Model-agnostic baselines (added in v3.0):
* kernel_shap: KernelSHAP (Lundberg & Lee, 2017) on the log-odds, with a
  k-means summary of the background as the masker (interventional).
* lime_attributions: LIME (Ribeiro, Singh & Guestrin, 2016) on the log-odds,
  library defaults (quartile discretisation, kernel width 0.75*sqrt(p)).
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from .safe_metrics import lorenz_zonoid


# ------------------------------------------------------------------ local SHAP
def shap_interventional(model, X: np.ndarray, background: np.ndarray, seed: int = 0) -> np.ndarray:
    if hasattr(model, "exact_shap"):
        return model.exact_shap(X, background)
    import shap
    if model.name == "GBM":
        masker = shap.maskers.Independent(background, max_samples=background.shape[0])
        ex = shap.TreeExplainer(model.model_, data=masker,
                                feature_perturbation="interventional", model_output="raw")
        return np.asarray(ex.shap_values(X))
    masker = shap.maskers.Independent(background, max_samples=background.shape[0])
    ex = shap.explainers.Permutation(model.decision_function, masker, seed=seed)
    return ex(X, max_evals=2 * X.shape[1] * 10 + 1, silent=True).values


def shap_conditional_gaussian_loop(model, X: np.ndarray, X_train: np.ndarray, n_perm: int = 32,
                              n_mc: int = 128, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mu, sd = X_train.mean(0), X_train.std(0) + 1e-12
    Zt = (X_train - mu) / sd
    S = np.corrcoef(Zt, rowvar=False)
    p = X.shape[1]
    cache: dict = {}

    def parts(Sset):
        if Sset not in cache:
            idx = np.array(Sset, dtype=int); rest = np.setdiff1d(np.arange(p), idx)
            if idx.size:
                A = S[np.ix_(rest, idx)] @ np.linalg.inv(S[np.ix_(idx, idx)])
                C = S[np.ix_(rest, rest)] - A @ S[np.ix_(rest, idx)].T
            else:
                A, C = np.zeros((p, 0)), S
            L = np.linalg.cholesky(C + 1e-9 * np.eye(rest.size)) if rest.size else np.zeros((0, 0))
            cache[Sset] = (idx, rest, A, L)
        return cache[Sset]

    def value(Sset, z, eps):
        idx, rest, A, L = parts(Sset)
        Z = np.tile(z, (n_mc, 1))
        if rest.size:
            m = A @ z[idx] if idx.size else np.zeros(rest.size)
            Z[:, rest] = m + eps[:, : rest.size] @ L.T
        return float(model.decision_function(Z * sd + mu).mean())

    phi = np.zeros(X.shape)
    for i, x in enumerate(X):
        z = (x - mu) / sd
        eps = rng.standard_normal((n_mc, p))
        for _ in range(n_perm // 2):
            perm = rng.permutation(p)
            for order in (perm, perm[::-1]):
                Sl: list = []
                prev = value(tuple(), z, eps)
                for j in order:
                    Sl.append(int(j)); cur = value(tuple(sorted(Sl)), z, eps)
                    phi[i, j] += cur - prev; prev = cur
        phi[i] /= 2 * (n_perm // 2)
    return phi



def _orders_and_coalitions(rng, p: int, n_perm: int):
    """Draw the permutations exactly as the loop version does and list every coalition they visit."""
    orders = []
    for _ in range(n_perm // 2):
        perm = rng.permutation(p)
        orders += [perm, perm[::-1]]
    coal = {(): None}
    for order in orders:
        Sl: list = []
        for j in order:
            Sl.append(int(j)); coal[tuple(sorted(Sl))] = None
    return orders, list(coal)


def _accumulate(orders, V: dict, p: int) -> np.ndarray:
    phi = np.zeros(p)
    for order in orders:
        Sl: list = []; prev = V[()]
        for j in order:
            Sl.append(int(j)); cur = V[tuple(sorted(Sl))]
            phi[j] += cur - prev; prev = cur
    return phi / len(orders)


def shap_conditional_gaussian(model, X: np.ndarray, X_train: np.ndarray, n_perm: int = 32,
                              n_mc: int = 128, seed: int = 0) -> np.ndarray:
    """Same estimator, same random numbers as shap_conditional_gaussian_loop, but every
    coalition of one borrower is evaluated in ONE model call (instead of one call per
    coalition step), and each distinct coalition is evaluated once."""
    rng = np.random.default_rng(seed)
    mu, sd = X_train.mean(0), X_train.std(0) + 1e-12
    S = np.corrcoef((X_train - mu) / sd, rowvar=False)
    p = X.shape[1]
    cache: dict = {}

    def parts(Sset):
        if Sset not in cache:
            idx = np.array(Sset, dtype=int); rest = np.setdiff1d(np.arange(p), idx)
            if idx.size:
                A = S[np.ix_(rest, idx)] @ np.linalg.inv(S[np.ix_(idx, idx)])
                C = S[np.ix_(rest, rest)] - A @ S[np.ix_(rest, idx)].T
            else:
                A, C = np.zeros((p, 0)), S
            L = np.linalg.cholesky(C + 1e-9 * np.eye(rest.size)) if rest.size else np.zeros((0, 0))
            cache[Sset] = (idx, rest, A, L)
        return cache[Sset]

    phi = np.zeros(X.shape)
    for i, x in enumerate(X):
        z = (x - mu) / sd
        eps = rng.standard_normal((n_mc, p))
        orders, keys = _orders_and_coalitions(rng, p, n_perm)
        Zall = np.empty((len(keys), n_mc, p))
        for c, key in enumerate(keys):
            idx, rest, A, L = parts(key)
            Zall[c] = z
            if rest.size:
                m = A @ z[idx] if idx.size else np.zeros(rest.size)
                Zall[c][:, rest] = m + eps[:, : rest.size] @ L.T
        vals = model.decision_function(Zall.reshape(-1, p) * sd + mu).reshape(len(keys), n_mc).mean(1)
        phi[i] = _accumulate(orders, dict(zip(keys, vals)), p)
    return phi


def kernel_shap(model, X: np.ndarray, background: np.ndarray, n_bg: int = 50,
                nsamples="auto", seed: int = 0) -> np.ndarray:
    """KernelSHAP attributions on the log-odds scale (n x p)."""
    import shap
    rng = np.random.default_rng(seed)
    if background.shape[0] > n_bg:
        bg = shap.kmeans(background, n_bg)          # weighted centroids; keep the weights
    else:
        bg = background
    np.random.seed(int(rng.integers(2**31 - 1)))   # KernelExplainer samples with the global RNG
    ex = shap.KernelExplainer(model.decision_function, bg)
    return np.asarray(ex.shap_values(X, nsamples=nsamples, silent=True))


def lime_attributions(model, X: np.ndarray, X_train: np.ndarray, num_samples: int = 1000,
                      seed: int = 0) -> np.ndarray:
    """LIME weights on the log-odds scale (n x p), library defaults otherwise."""
    from lime.lime_tabular import LimeTabularExplainer
    p = X.shape[1]
    ex = LimeTabularExplainer(X_train, mode="regression", random_state=seed,
                              feature_names=[f"x{j}" for j in range(p)])
    out = np.zeros_like(X, dtype=float)
    for i in range(X.shape[0]):
        e = ex.explain_instance(X[i], model.decision_function, num_features=p, num_samples=num_samples)
        for j, w in e.as_map()[1]:
            out[i, j] = w
    return out


# ---------------------------------------------------------------- global
def permutation_importance(model, X, y, n_repeats: int = 5, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)

    def logloss(p):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    base = logloss(model.predict_proba(X))
    imp = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        for _ in range(n_repeats):
            Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
            imp[j] += logloss(model.predict_proba(Xp)) - base
    return imp / n_repeats


def shapley_lorenz(model, X, background, n_perm: int = 20, n_bg: int = 50, seed: int = 0) -> np.ndarray:
    """Shapley values of v(S) = LorenzZonoid(PD_S), PD_S = E_bg[PD(x_S, X_Sbar)]."""
    rng = np.random.default_rng(seed)
    n, p = X.shape
    bg = background[rng.choice(background.shape[0], size=min(n_bg, background.shape[0]), replace=False)]
    cache: dict = {}

    def v(Sset):
        if Sset not in cache:
            idx = list(Sset)
            if not idx:
                cache[Sset] = 0.0
            else:
                tiled = np.repeat(bg[None, :, :], n, axis=0).reshape(-1, p)
                tiled[:, idx] = np.repeat(X[:, idx], bg.shape[0], axis=0)
                pd_s = expit(model.decision_function(tiled)).reshape(n, -1).mean(1)
                cache[Sset] = lorenz_zonoid(pd_s)
        return cache[Sset]

    phi = np.zeros(p)
    for _ in range(n_perm):
        order = rng.permutation(p); Sl: list = []; prev = v(tuple())
        for j in order:
            Sl.append(int(j)); cur = v(tuple(sorted(Sl)))
            phi[j] += cur - prev; prev = cur
    return phi / n_perm
