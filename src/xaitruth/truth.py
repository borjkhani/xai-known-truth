"""Ground-truth explanations of the known default model.

Simple idea
-----------
Shapley values split one borrower's risk score into "how much each
characteristic pushed it up or down". Because we know the true risk rule,
we can compute these shares exactly, and use them as the answer key.

There are two answer keys, because there are two reasonable questions:

* Interventional ("true to the model"): what does the rule itself do with
  each input, holding the others' distribution fixed? A feature that the rule
  ignores always gets zero here, even if it is correlated with a driver.
* Conditional ("true to the data"): how much does knowing this feature tell
  us about the risk, given what we already know? Correlated look-alikes can
  get credit here because they carry information.

Scientific description
----------------------
For a game v(S), the Shapley value is
    phi_j = sum_{S not containing j} |S|!(p-|S|-1)!/p! [v(S u {j}) - v(S)].
The true log-odds eta is a sum of main effects g_j and pairwise terms h_jk,
and Shapley values are linear in the game, so the interventional values
(v(S) = E_{X_Sbar}[eta(x_S, X_Sbar)] with X_Sbar from its marginal law) are
exact in closed form:
    g_j          : phi_j = g_j(x_j) - E g_j(X_j)
    h_jk         : phi_j = 1/2 [E_{X_k} h(x_j, X_k) - E h(X_j, X_k)]
                         + 1/2 [h(x_j, x_k) - E_{X_j} h(X_j, x_k)]
Expectations are taken over a large background sample from the DGP.
The conditional values use v(S) = E[eta(X) | Z_S = z_S] on the latent
Gaussian copula scale (exact conditional law), estimated by antithetic
permutation sampling with Monte Carlo inner expectations.
"""
from __future__ import annotations

import numpy as np

from .dgp import P, TrueModel, _marginals


def interventional_shap(model: TrueModel, X: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Exact interventional Shapley values of the true log-odds, shape (n, P).

    Additivity holds by construction:
        phi.sum(1) == eta(X) - mean(eta(background))   (up to MC of the mean)
    """
    X = np.asarray(X, float)
    B = np.asarray(background, float)
    n = X.shape[0]
    phi = np.zeros((n, P))
    for j in range(P):
        phi[:, j] += model.main_effect(j, X[:, j]) - model.main_effect(j, B[:, j]).mean()
    for (j, k), h in model.interactions.items():
        E_all = h(B[:, j], B[:, k]).mean()
        # E over the background of the OTHER feature, for each instance
        E_k_given_xj = np.array([h(np.full(B.shape[0], xj), B[:, k]).mean() for xj in X[:, j]])
        E_j_given_xk = np.array([h(B[:, j], np.full(B.shape[0], xk)).mean() for xk in X[:, k]])
        full = h(X[:, j], X[:, k])
        phi[:, j] += 0.5 * (E_k_given_xj - E_all) + 0.5 * (full - E_j_given_xk)
        phi[:, k] += 0.5 * (E_j_given_xk - E_all) + 0.5 * (full - E_k_given_xj)
    return phi


class _ConditionalGame:
    """v(S) = E[eta(X) | Z_S = z_S] under the Gaussian copula."""

    def __init__(self, model: TrueModel, n_mc: int, rng: np.random.Generator):
        self.m = model
        self.S = model.Sigma
        self.n_mc = n_mc
        self.rng = rng
        self._cache: dict = {}

    def _parts(self, S: tuple):
        if S not in self._cache:
            idx = np.array(S, dtype=int)
            rest = np.setdiff1d(np.arange(P), idx)
            if idx.size == 0:
                A = np.zeros((P, 0))
                L = np.linalg.cholesky(self.S)
            else:
                Sss = self.S[np.ix_(idx, idx)]
                Srs = self.S[np.ix_(rest, idx)]
                A = Srs @ np.linalg.inv(Sss)
                C = self.S[np.ix_(rest, rest)] - A @ Srs.T
                L = np.linalg.cholesky(C + 1e-12 * np.eye(rest.size)) if rest.size else np.zeros((0, 0))
            self._cache[S] = (idx, rest, A, L)
        return self._cache[S]

    def value(self, S: tuple, z: np.ndarray, eps: np.ndarray) -> float:
        idx, rest, A, L = self._parts(S)
        Zs = np.tile(z, (self.n_mc, 1))
        if rest.size:
            mu = A @ z[idx] if idx.size else np.zeros(rest.size)
            Zs[:, rest] = mu + eps[:, : rest.size] @ L.T
        return float(self.m.log_odds(_marginals(Zs)).mean())


def conditional_shap_loop(model: TrueModel, Z: np.ndarray, n_perm: int = 64,
                     n_mc: int = 256, seed: int = 0) -> np.ndarray:
    """Conditional ("observational") Shapley values of the true log-odds.

    Z are the latent Gaussian coordinates of the instances (from
    TrueModel.sample_latent). Uses antithetic permutation sampling and
    common random numbers across coalitions. Shape (n, P).
    """
    rng = np.random.default_rng(seed)
    game = _ConditionalGame(model, n_mc, rng)
    n = Z.shape[0]
    phi = np.zeros((n, P))
    for i in range(n):
        z = Z[i]
        eps = rng.standard_normal((n_mc, P))
        acc = np.zeros(P)
        for _ in range(n_perm // 2):
            perm = rng.permutation(P)
            for order in (perm, perm[::-1]):
                S: list = []
                prev = game.value(tuple(sorted(S)), z, eps)
                for j in order:
                    S.append(int(j))
                    cur = game.value(tuple(sorted(S)), z, eps)
                    acc[j] += cur - prev
                    prev = cur
        phi[i] = acc / (2 * (n_perm // 2))
    return phi


def conditional_shap(model: TrueModel, Z: np.ndarray, n_perm: int = 64,
                     n_mc: int = 256, seed: int = 0) -> np.ndarray:
    """Same values and random numbers as conditional_shap_loop; all coalitions of one
    borrower go through the marginals and the true log-odds in one batch."""
    from .explain import _accumulate, _orders_and_coalitions
    rng = np.random.default_rng(seed)
    game = _ConditionalGame(model, n_mc, rng)
    phi = np.zeros((Z.shape[0], P))
    for i, z in enumerate(Z):
        eps = rng.standard_normal((n_mc, P))
        orders, keys = _orders_and_coalitions(rng, P, n_perm)
        Zall = np.empty((len(keys), n_mc, P))
        for c, key in enumerate(keys):
            idx, rest, A, L = game._parts(key)
            Zall[c] = z
            if rest.size:
                mu = A @ z[idx] if idx.size else np.zeros(rest.size)
                Zall[c][:, rest] = mu + eps[:, : rest.size] @ L.T
        vals = model.log_odds(_marginals(Zall.reshape(-1, P))).reshape(len(keys), n_mc).mean(1)
        phi[i] = _accumulate(orders, dict(zip(keys, vals)), P)
    return phi


def global_importance(phi: np.ndarray) -> np.ndarray:
    """Global importance = mean absolute attribution per feature."""
    return np.abs(phi).mean(axis=0)


def true_effect_direction(model: TrueModel, X: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Sign of the association between a feature and its attribution (+1 risk-increasing)."""
    s = np.zeros(P)
    for j in range(P):
        if np.std(phi[:, j]) > 1e-12 and np.std(X[:, j]) > 0:
            s[j] = np.sign(np.corrcoef(X[:, j], phi[:, j])[0, 1])
    return s
