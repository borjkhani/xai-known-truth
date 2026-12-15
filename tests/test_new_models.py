"""New models: exact SHAP must be additive; the neural net must learn with rare defaults."""
import numpy as np
from sklearn.metrics import roc_auc_score

from xaitruth import TrueModel
from xaitruth.explain import shap_interventional
from xaitruth.metrics import declined_reason_codes
from xaitruth.models import make_model


def _data(dr=0.08, n=5000):
    tm = TrueModel("interaction", 0.4, dr)
    X, y, _ = tm.sample(n, seed=1)
    Xt, yt, _ = tm.sample(3000, seed=2)
    return X, y, Xt, yt


def test_additive_models_exact_shap_sums_to_logodds():
    X, y, Xt, _ = _data()
    B = X[:300]
    for name in ["LogitRaw", "GAM", "ScorecardIV"]:
        m = make_model(name).fit(X, y)
        phi = shap_interventional(m, Xt[:50], B)
        lhs = phi.sum(1)
        rhs = m.decision_function(Xt[:50]) - m.decision_function(B).mean()
        assert np.allclose(lhs, rhs, atol=1e-6), name


def test_scorecard_iv_drops_noise():
    X, y, _, _ = _data(n=20000)
    m = make_model("ScorecardIV").fit(X, y)
    assert not m.keep_[11]          # pure noise feature has IV < 0.02


def test_neural_net_learns_with_rare_defaults():
    X, y, Xt, yt = _data(dr=0.02)
    m = make_model("NeuralNet", seed=0).fit(X, y)
    assert roc_auc_score(yt, m.predict_proba(Xt)) > 0.6


def test_declined_reason_codes_perfect_when_equal():
    rng = np.random.default_rng(0)
    phi = rng.normal(size=(100, 12)); pdv = rng.random(100)
    r = declined_reason_codes(pdv, phi, phi)
    assert r["rc_declined_top3"] == 1.0 and r["rc_declined_first"] == 1.0
