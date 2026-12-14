"""Small end-to-end run: every model and explainer executes and returns sane shapes."""
import numpy as np

from xaitruth import NULLS, DRIVERS, TrueModel, global_importance, interventional_shap
from xaitruth import metrics as M
from xaitruth.explain import (permutation_importance, shap_conditional_gaussian,
                              shap_interventional, shapley_lorenz)
from xaitruth.models import GBM, LogisticScorecard, NeuralNet
from xaitruth.safe_metrics import rga, rge


def test_smoke():
    tm = TrueModel(scenario="interaction", rho=0.8, default_rate=0.08)
    X, y, _ = tm.sample(6000, seed=1)
    Xt, yt, _ = tm.sample(3000, seed=2)
    B = X[:200]
    Xe = Xt[:40]
    phi_true = interventional_shap(tm, Xe, B)
    for model in (LogisticScorecard().fit(X, y), GBM(n_estimators=200).fit(X, y),
                  NeuralNet(hidden=(16,)).fit(X, y)):
        phi = shap_interventional(model, Xe, B)
        assert phi.shape == phi_true.shape
        g = M.all_global(global_importance(phi), global_importance(phi_true), NULLS)
        loc = M.all_local(Xe, phi, phi_true, DRIVERS)
        assert -1 <= g["spearman"] <= 1 and 0 <= loc["reason_codes"] <= 1
        assert 0.5 < rga(yt, model.predict_proba(Xt)) <= 1
    phic = shap_conditional_gaussian(model, Xe[:3], X, n_perm=4, n_mc=32)
    assert phic.shape == (3, X.shape[1])
    assert permutation_importance(model, Xt[:500], yt[:500], n_repeats=1).shape == (12,)
    assert shapley_lorenz(model, Xt[:100], B, n_perm=2, n_bg=10).shape == (12,)
    r = rge(lambda: LogisticScorecard(), X[:3000], y[:3000], Xt[:500],
            LogisticScorecard().fit(X[:3000], y[:3000]).predict_proba(Xt[:500]))
    assert r.shape == (12,)
