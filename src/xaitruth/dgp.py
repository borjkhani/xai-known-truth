"""Data-generating process (DGP) with a KNOWN true default model.

Simple idea
-----------
We invent a loan portfolio where we decide, ourselves, exactly how each
borrower characteristic changes the chance of default. Because we wrote the
rule, we know the "right answer" that any explanation method should find.

Scientific description
----------------------
Predictors are drawn from a Gaussian copula: a latent vector Z ~ N(0, Sigma)
is mapped to realistic marginals X_j = F_j^{-1}(Phi(Z_j)). The correlation
strength is controlled by a single parameter rho that scales a fixed
dependence pattern, so rho = 0 gives independent predictors.

The true log-odds of default is

    eta(x) = b0 + sum_j g_j(x_j) + sum_(j,k) h_jk(x_j, x_k),

with main effects g_j (linear or nonlinear) and pairwise interactions h_jk.
Default is Y ~ Bernoulli(sigmoid(eta(X))). The intercept b0 is calibrated
so the portfolio default rate equals a chosen target.

Three "proxy" features (savings_ratio, n_accounts, card_balance) and one
pure-noise feature have NO effect on default, but the proxies are correlated
with true drivers. They test whether explanations wrongly blame look-alikes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.special import expit

FEATURES = [
    "income",            # 0 driver (protective)
    "dti",               # 1 driver (debt-to-income)
    "utilisation",       # 2 driver (revolving utilisation)
    "n_delinq",          # 3 driver (past delinquencies)
    "credit_age",        # 4 driver (protective, saturating)
    "ltv",               # 5 driver (loan-to-value), interacts with dti
    "n_inquiries",       # 6 weak driver
    "emp_tenure",        # 7 weak driver (protective)
    "savings_ratio",     # 8 NULL proxy of income
    "n_accounts",        # 9 NULL proxy of credit_age
    "card_balance",      # 10 NULL proxy of utilisation
    "noise",             # 11 NULL, independent
]
P = len(FEATURES)
DRIVERS = list(range(8))
NULLS = [8, 9, 10, 11]

# Dependence pattern A (off-diagonal); Sigma = I + rho * A.
_PAIRS = {
    (0, 8): 0.9,    # income ~ savings_ratio (proxy)
    (2, 10): 0.9,   # utilisation ~ card_balance (proxy)
    (4, 9): 0.9,    # credit_age ~ n_accounts (proxy)
    (0, 1): -0.5,   # income ~ dti
    (1, 5): 0.5,    # dti ~ ltv
    (4, 7): 0.5,    # credit_age ~ emp_tenure
    (3, 6): 0.4,    # delinquencies ~ inquiries
    (2, 3): 0.3,    # utilisation ~ delinquencies
}


def correlation_matrix(rho: float) -> np.ndarray:
    """Latent correlation matrix Sigma(rho) = I + rho * A (checked PD)."""
    S = np.eye(P)
    for (i, j), w in _PAIRS.items():
        S[i, j] = S[j, i] = rho * w
    if np.linalg.eigvalsh(S).min() <= 1e-8:
        raise ValueError(f"Sigma not positive definite for rho={rho}")
    return S


def _marginals(Z: np.ndarray) -> np.ndarray:
    """Map latent Gaussian Z (n, P) to realistic marginals X (n, P)."""
    U = stats.norm.cdf(Z)
    U = np.clip(U, 1e-9, 1 - 1e-9)
    X = np.empty_like(Z)
    X[:, 0] = np.exp(10.6 + 0.45 * Z[:, 0]) / 1000.0           # income, kEUR/yr
    X[:, 1] = stats.beta.ppf(U[:, 1], 3, 6)                    # dti in (0,1)
    X[:, 2] = stats.beta.ppf(U[:, 2], 1.2, 2.0)                # utilisation
    X[:, 3] = stats.poisson.ppf(U[:, 3], 0.4)                  # delinquencies
    X[:, 4] = stats.gamma.ppf(U[:, 4], 3.0, scale=3.0)         # credit age, yrs
    X[:, 5] = stats.beta.ppf(U[:, 5], 6, 3)                    # ltv
    X[:, 6] = stats.poisson.ppf(U[:, 6], 1.2)                  # inquiries
    X[:, 7] = stats.gamma.ppf(U[:, 7], 2.0, scale=2.5)         # tenure, yrs
    X[:, 8] = stats.beta.ppf(U[:, 8], 2, 8)                    # savings ratio
    X[:, 9] = stats.poisson.ppf(U[:, 9], 6.0)                  # n accounts
    X[:, 10] = np.exp(7.5 + 0.8 * Z[:, 10]) / 1000.0           # card balance, kEUR
    X[:, 11] = Z[:, 11]                                        # noise
    return X


# ---------------------------------------------------------------- true effects
# Every component is centred later by the truth module, so constants here are
# irrelevant to attributions; they only move the intercept.

def _g(j: int, x: np.ndarray, scenario: str) -> np.ndarray:
    """Main effect g_j(x_j) on the log-odds scale.

    Inputs are clipped to the valid support (income >= 1 kEUR, counts >= 0)
    because some explainers (e.g. Gaussian conditional sampling) create
    impossible borrowers; the DGP itself never produces such values.
    """
    nonlin = scenario in ("nonlinear", "interaction")
    if j == 0:   # income: protective, log-shaped
        return -0.9 * np.log(np.maximum(x, 1.0) / 40.0)
    if j == 1:   # dti: linear, or convex above 0.40
        return 3.0 * x if not nonlin else 2.0 * x + 25.0 * np.maximum(x - 0.40, 0) ** 2
    if j == 2:   # utilisation: linear, or threshold at 0.70
        return 1.5 * x if not nonlin else 0.6 * x + 1.6 / (1 + np.exp(-(x - 0.70) / 0.03))
    if j == 3:   # delinquencies: linear or concave
        return 0.6 * x if not nonlin else 1.0 * np.log1p(np.maximum(x, 0.0))
    if j == 4:   # credit age: protective, saturating if nonlinear
        return -0.06 * x if not nonlin else -1.2 * (1 - np.exp(-x / 4.0))
    if j == 5:   # ltv
        return 1.2 * x
    if j == 6:   # inquiries (weak)
        return 0.15 * x
    if j == 7:   # tenure (weak, protective)
        return -0.04 * x
    return np.zeros_like(x, dtype=float)  # null features


# Pairwise interactions: (j, k) -> function
def _h_dti_ltv(xj: np.ndarray, xk: np.ndarray) -> np.ndarray:
    """dti x ltv: leverage risk is worst when both are high."""
    return 4.0 * (xj - 0.33) * (xk - 0.67)


def _h_util_delinq(xj: np.ndarray, xk: np.ndarray) -> np.ndarray:
    """utilisation x delinquencies: high usage hurts more with past arrears."""
    return 0.8 * (xj - 0.37) * np.log1p(np.maximum(xk, 0.0))


INTERACTIONS = {(1, 5): _h_dti_ltv, (2, 3): _h_util_delinq}

SCENARIOS = ("linear", "nonlinear", "interaction")


@dataclass
class TrueModel:
    """The known default model for one scenario."""
    scenario: str = "interaction"
    rho: float = 0.5
    default_rate: float = 0.08
    b0: float = field(default=0.0, init=False)

    def __post_init__(self):
        if self.scenario not in SCENARIOS:
            raise ValueError(self.scenario)
        self.Sigma = correlation_matrix(self.rho)
        self._L = np.linalg.cholesky(self.Sigma)
        self.b0 = self._calibrate_intercept()

    # components -----------------------------------------------------------
    def main_effect(self, j: int, x: np.ndarray) -> np.ndarray:
        return _g(j, np.asarray(x, dtype=float), self.scenario)

    @property
    def interactions(self) -> dict:
        return INTERACTIONS if self.scenario == "interaction" else {}

    def eta_no_intercept(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros(X.shape[0])
        for j in range(P):
            out += self.main_effect(j, X[:, j])
        for (j, k), h in self.interactions.items():
            out += h(X[:, j], X[:, k])
        return out

    def log_odds(self, X: np.ndarray) -> np.ndarray:
        return self.b0 + self.eta_no_intercept(X)

    def pd(self, X: np.ndarray) -> np.ndarray:
        return expit(self.log_odds(X))

    # sampling -------------------------------------------------------------
    def sample_latent(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.standard_normal((n, P)) @ self._L.T

    def sample_X(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return _marginals(self.sample_latent(n, rng))

    def sample(self, n: int, seed: int = 0):
        """Return X (n, P), y (n,), true PD (n,)."""
        rng = np.random.default_rng(seed)
        X = self.sample_X(n, rng)
        p = self.pd(X)
        y = rng.binomial(1, p)
        return X, y, p

    def _calibrate_intercept(self, n: int = 200_000) -> float:
        rng = np.random.default_rng(12345)
        e = self.eta_no_intercept(self.sample_X(n, rng))
        lo, hi = -30.0, 30.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if expit(mid + e).mean() > self.default_rate:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)
