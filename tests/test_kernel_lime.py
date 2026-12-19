"""KernelSHAP and LIME on a model whose Shapley values are known exactly."""
import numpy as np

from xaitruth.explain import kernel_shap, lime_attributions


class Linear:
    """f(x) = b0 + x @ w on the log-odds; interventional SHAP = w * (x - mean(bg))."""
    def __init__(self, w, b0=-2.0):
        self.w, self.b0 = np.asarray(w, float), b0

    def decision_function(self, X):
        return self.b0 + X @ self.w


W = np.array([2.0, -1.0, 0.5, 0.0, 0.0, 0.25])


def test_kernel_shap_matches_exact_on_linear_model():
    rng = np.random.default_rng(0)
    bg = rng.normal(size=(40, 6))
    X = rng.normal(size=(10, 6))
    m = Linear(W)
    phi = kernel_shap(m, X, bg, n_bg=50, seed=1)
    exact = W * (X - bg.mean(0))
    assert np.allclose(phi, exact, atol=1e-6)


def test_kernel_shap_kmeans_background_close_to_exact():
    rng = np.random.default_rng(1)
    bg = rng.normal(size=(500, 6))
    X = rng.normal(size=(5, 6))
    phi = kernel_shap(Linear(W), X, bg, n_bg=20, seed=2)
    exact = W * (X - bg.mean(0))
    assert np.max(np.abs(phi - exact)) < 0.05


def test_lime_ranks_strongest_feature_first_and_shape():
    rng = np.random.default_rng(2)
    Xtr = rng.normal(size=(2000, 6))
    X = rng.normal(size=(20, 6))
    L = lime_attributions(Linear(W), X, Xtr, num_samples=1000, seed=3)
    assert L.shape == X.shape
    imp = np.abs(L).mean(0)
    assert imp.argmax() == 0
    assert imp[3] < 0.1 * imp[0] and imp[4] < 0.1 * imp[0]
