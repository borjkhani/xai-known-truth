"""The batched conditional-Shapley functions must give the same values as the loop versions."""
import numpy as np

from xaitruth import TrueModel
from xaitruth.dgp import _marginals
from xaitruth.explain import shap_conditional_gaussian, shap_conditional_gaussian_loop
from xaitruth.models import MODELS
from xaitruth.truth import conditional_shap, conditional_shap_loop


def test_truth_batched_equals_loop():
    tm = TrueModel("interaction", 0.8, 0.08)
    Z = tm.sample_latent(3, np.random.default_rng(2))
    a = conditional_shap_loop(tm, Z, n_perm=8, n_mc=32, seed=3)
    b = conditional_shap(tm, Z, n_perm=8, n_mc=32, seed=3)
    assert np.allclose(a, b, atol=1e-10)


def test_model_batched_equals_loop():
    tm = TrueModel("nonlinear", 0.4, 0.08)
    X, y, _ = tm.sample(3000, seed=1)
    Xc = _marginals(tm.sample_latent(3, np.random.default_rng(4)))
    m = MODELS["Scorecard"]().fit(X, y)
    a = shap_conditional_gaussian_loop(m, Xc, X, n_perm=8, n_mc=32, seed=5)
    b = shap_conditional_gaussian(m, Xc, X, n_perm=8, n_mc=32, seed=5)
    assert np.allclose(a, b, atol=1e-10)
