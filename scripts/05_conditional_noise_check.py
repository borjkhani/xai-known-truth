"""How much of the conditional explainer's error floor is Monte Carlo noise?

Simple idea
-----------
The "true to the data" answer key is itself estimated by random sampling, and so
is the explainer we grade against it. Two random estimates of the SAME quantity
never agree exactly. Here we measure that disagreement, so we can tell how much
of the explainer's error is just sampling noise and how much is its Gaussian
shortcut.

Scientific description
----------------------
For the interaction scenario at rho in {0, 0.4, 0.8} and 5 replications (200
borrowers each, 20,000 training borrowers, 8% defaults), compute the median
relative error against the conditional key (32 permutations x 128 draws, as in
the grid) of:
  A. a second, independent estimate of the key with the same budget (noise of the key);
  B. the exact-copula conditional estimator with the explainer's budget
     (16 x 64): no Gaussian approximation, only Monte Carlo error;
  C. the Gaussian conditional explainer on the true model (as in the grid).
B is the Monte Carlo floor at the explainer's budget; C - B is the part due to
the Gaussian approximation of the copula and the marginals.
Output: results/summary_grid/T15_conditional_noise.csv
"""
from __future__ import annotations

import importlib.util
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from xaitruth import TrueModel                                        # noqa: E402
from xaitruth.dgp import _marginals                                   # noqa: E402
from xaitruth.explain import shap_conditional_gaussian                # noqa: E402
from xaitruth.metrics import local_rel_error, local_corr              # noqa: E402
from xaitruth.truth import conditional_shap                           # noqa: E402

spec = importlib.util.spec_from_file_location("rg", ROOT / "scripts" / "02_run_grid.py")
rg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rg)

rows = []
for rho in (0.0, 0.4, 0.8):
    for rep in range(5):
        seed = 20261214 + 7919 * rep + zlib.crc32(f"interaction|{rho}|20000|0.08".encode()) % 100_000
        tm = TrueModel("interaction", rho, 0.08)
        X, _, _ = tm.sample(20000, seed=seed)
        Zc = tm.sample_latent(200, np.random.default_rng(seed + 2))
        Xc = _marginals(Zc)
        key = conditional_shap(tm, Zc, n_perm=32, n_mc=128, seed=seed + 3)
        key2 = conditional_shap(tm, Zc, n_perm=32, n_mc=128, seed=seed + 1003)
        exact_cop = conditional_shap(tm, Zc, n_perm=16, n_mc=64, seed=seed + 2003)
        gauss = shap_conditional_gaussian(rg.OracleModel(tm), Xc, X, n_perm=16, n_mc=64, seed=seed)
        for name, est in [("A_second_key_estimate", key2), ("B_exact_copula_explainer_budget", exact_cop),
                          ("C_gaussian_explainer", gauss)]:
            rows.append(dict(rho=rho, rep=rep, estimate=name, local_rel_error=local_rel_error(est, key),
                             local_corr=local_corr(est, key)))
        print(rho, rep, flush=True)
out = pd.DataFrame(rows)
summ = out.groupby(["estimate", "rho"])[["local_rel_error", "local_corr"]].agg(["mean", "std"]).round(3)
summ.to_csv(ROOT / "results" / "summary_grid" / "T15_conditional_noise.csv")
print(summ)
