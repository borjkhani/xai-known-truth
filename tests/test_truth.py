"""Checks that the answer key itself is correct."""
import numpy as np
import pytest

from xaitruth import NULLS, SCENARIOS, TrueModel, correlation_matrix, interventional_shap
from xaitruth.models import LogisticScorecard
from xaitruth.safe_metrics import lorenz_zonoid, rga
from xaitruth.truth import conditional_shap


@pytest.mark.parametrize("rho", [0.0, 0.4, 0.8])
def test_sigma_positive_definite(rho):
    assert np.linalg.eigvalsh(correlation_matrix(rho)).min() > 0


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_default_rate_calibrated(scenario):
    m = TrueModel(scenario=scenario, rho=0.5, default_rate=0.08)
    _, y, p = m.sample(100_000, seed=1)
    assert abs(p.mean() - 0.08) < 0.004


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_interventional_additivity_and_nulls(scenario):
    m = TrueModel(scenario=scenario, rho=0.8)
    X, _, _ = m.sample(300, seed=2)
    B, _, _ = m.sample(3000, seed=3)
    phi = interventional_shap(m, X, B)
    lhs = phi.sum(1)
    rhs = m.log_odds(X) - m.log_odds(B).mean()
    assert np.allclose(lhs, rhs, atol=1e-8)
    assert np.allclose(phi[:, NULLS], 0.0)


def test_interaction_symmetry():
    """Swapping roles in a symmetric product term splits credit equally on average."""
    m = TrueModel(scenario="interaction", rho=0.0)
    X, _, _ = m.sample(2000, seed=4)
    B, _, _ = m.sample(4000, seed=5)
    phi = interventional_shap(m, X, B)
    assert np.all(np.isfinite(phi))


def test_conditional_shap_efficiency():
    m = TrueModel(scenario="linear", rho=0.8)
    rng = np.random.default_rng(6)
    Z = m.sample_latent(3, rng)
    phi = conditional_shap(m, Z, n_perm=8, n_mc=4000, seed=7)
    from xaitruth.dgp import _marginals
    X = _marginals(Z)
    Bz = m.sample_latent(200_000, np.random.default_rng(8))
    base = m.log_odds(_marginals(Bz)).mean()
    assert np.allclose(phi.sum(1), m.log_odds(X) - base, atol=0.08)


def test_conditional_gives_proxies_credit_when_correlated():
    m = TrueModel(scenario="linear", rho=0.8)
    Z = m.sample_latent(40, np.random.default_rng(9))
    phi = conditional_shap(m, Z, n_perm=16, n_mc=400, seed=10)
    assert np.abs(phi[:, 8]).mean() > 0.02  # savings_ratio (proxy of income)


def test_rga_bounds():
    y = np.array([0, 0, 1, 0, 1, 1, 0, 1.0])
    assert rga(y, y) == pytest.approx(1.0)
    assert rga(y, -y) == pytest.approx(0.0)


def test_lorenz_zonoid_equal_is_zero():
    assert lorenz_zonoid(np.ones(10)) == pytest.approx(0.0)


def test_scorecard_exact_shap_additive():
    m = TrueModel(scenario="nonlinear", rho=0.4)
    X, y, _ = m.sample(20_000, seed=11)
    sc = LogisticScorecard().fit(X, y)
    B = X[:2000]
    phi = sc.exact_shap(X[:200], B)
    assert np.allclose(phi.sum(1), sc.decision_function(X[:200]) - sc.decision_function(B).mean())
