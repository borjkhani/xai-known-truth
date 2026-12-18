import numpy as np
from xaitruth.metrics import gini_correlation, gini_correlations, importance_concentration


def test_concentration_bounds():
    assert abs(importance_concentration(np.ones(12))) < 1e-12              # equal shares -> 0
    e = np.zeros(12); e[3] = 1.0
    assert abs(importance_concentration(e) - 11 / 12) < 1e-12              # one feature -> (K-1)/K
    assert abs(importance_concentration(3 * e) - 11 / 12) < 1e-12          # scale free


def test_concentration_hand_example():
    # shares 1,2,3,4: Gini = sum_i sum_j |x_i - x_j| / (2 n^2 mean) = 20 / (2*16*2.5) = 0.25
    assert abs(importance_concentration([1, 2, 3, 4]) - 0.25) < 1e-12


def test_gini_correlation_bounds_and_monotone():
    rng = np.random.default_rng(0)
    x = rng.lognormal(size=200)
    assert abs(gini_correlation(x, np.exp(x)) - 1) < 1e-12                 # any increasing transform -> 1
    assert abs(gini_correlation(x, -x) + 1) < 1e-12                        # decreasing -> -1
    for _ in range(50):
        y = rng.normal(size=200)
        g = gini_correlation(x, y)
        assert -1 - 1e-12 <= g <= 1 + 1e-12


def test_gini_correlation_asymmetric_and_ties():
    true = np.array([5, 4, 3, 2, 1, 0.5, 0.2, 0.1, 0, 0, 0, 0.])
    est = np.array([5, 4, 3, 2, 1, 0.5, 0.2, 0.1, 0.3, 0.0, 0.0, 0.0])    # a null feature gets some weight
    d = gini_correlations(est, true)
    assert 0.9 < d["gini_est_true"] <= 1 and 0.9 < d["gini_true_est"] <= 1
    assert d["gini_est_true"] != d["gini_true_est"]
