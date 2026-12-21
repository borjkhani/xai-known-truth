"""Rank-graduation scores of seven explainers (v4.0): data for AURGA, AURGE and AURGR.

Simple idea
-----------
For the 90 robustness portfolios, at five training sizes, each of six models is fitted once and explained by seven
methods. We store:
  * every explainer's global importance on clean inputs, at every size (fidelity curve -> AURGA);
  * at the reference size (20,000 borrowers), the importance recomputed on test inputs with Gaussian noise of
    increasing intensity (robustness curve -> AURGR);
  * at the reference size, the deletion curve: how the predictions change when the variables are masked in the order
    of each explainer's estimated importance (explainability curve -> AURGE).
The scores themselves are computed afterwards by scripts/13_rg_tables.py.

Usage:  python scripts/12_rg_metrics.py --config configs/rg_metrics.yaml --jobs 6
Each finished portfolio is saved to results/raw/rg_metrics_cells/; re-running resumes.
"""
from __future__ import annotations

import argparse
import itertools
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from xaitruth import TrueModel, global_importance, interventional_shap
from xaitruth.explain import (kernel_shap, lime_attributions, permutation_importance,
                              shap_conditional_gaussian, shap_interventional, shapley_lorenz)
from xaitruth.models import MODELS, make_model
from xaitruth.rg_explain import RGERefits, add_noise, deletion_curve
from xaitruth.truth import conditional_shap

ROOT = Path(__file__).resolve().parents[1]


def explain(mdl, X, Xt, yt, Xe, Xc, B, cfg, seed, rge_cache):
    """Global importance of every explainer; the same seed for clean and noisy inputs, so only the inputs differ."""
    out, secs = {}, {}
    m = cfg["n_explain_new"]

    def timed(name, f):
        t = time.time(); out[name] = np.asarray(f(), float); secs[name] = time.time() - t

    timed("shap_interventional", lambda: global_importance(shap_interventional(mdl, Xe, B, seed=seed)))
    timed("shap_conditional_gaussian", lambda: global_importance(shap_conditional_gaussian(mdl, Xc, X, n_perm=16, n_mc=64, seed=seed)))
    timed("permutation_importance", lambda: np.abs(permutation_importance(mdl, Xt[:5000], yt[:5000], 3, seed)))
    timed("shapley_lorenz", lambda: np.abs(shapley_lorenz(mdl, Xt[:1000], B, n_perm=10, n_bg=30, seed=seed)))
    timed("kernel_shap", lambda: global_importance(kernel_shap(mdl, Xe[:m], B, n_bg=cfg["kernel_n_bg"],
                                                              nsamples=cfg["kernel_nsamples"], seed=seed)))
    timed("lime", lambda: global_importance(lime_attributions(mdl, Xe[:m], X, num_samples=cfg["lime_samples"], seed=seed)))
    timed("rge_refit", lambda: rge_cache.importance(mdl, Xt[:5000]))
    return out, secs


def run_portfolio(scenario, rho, n, dr, rep, cfg):
    # the same seed and draws as scripts/02_run_grid.py and scripts/07_robustness.py
    seed = cfg["seed"] + 7919 * rep + zlib.crc32(f"{scenario}|{rho}|{n}|{dr}".encode()) % 100_000
    rng = np.random.default_rng(seed)
    tm = TrueModel(scenario=scenario, rho=rho, default_rate=dr)
    X, y, _ = tm.sample(n, seed=seed)
    Xt, yt, _ = tm.sample(cfg["n_test"], seed=seed + 1)
    Zc = tm.sample_latent(cfg["n_explain_conditional"], np.random.default_rng(seed + 2))
    from xaitruth.dgp import _marginals
    Xc = _marginals(Zc)
    Xe = Xt[: cfg["n_explain"]]
    B = X[rng.choice(n, size=min(cfg["n_background"], n), replace=False)]
    base = dict(scenario=scenario, rho=rho, n_train=n, default_rate=dr, rep=rep)
    I = {"interventional": global_importance(interventional_shap(tm, Xe, B)),
         "conditional": global_importance(conditional_shap(tm, Zc, n_perm=32, n_mc=128, seed=seed + 3)),
         "interventional_sub": global_importance(interventional_shap(tm, Xe[: cfg["n_explain_new"]], B))}
    rows = [dict(base, model="truth", explainer=k, kind="clean", alpha=0.0, seconds=0.0,
                 **{f"imp_{j}": float(v[j]) for j in range(len(v))}) for k, v in I.items()]
    ref = n == cfg["reference_n"]
    sd = X.std(axis=0)
    sub = np.random.default_rng(seed + 5).choice(len(y), size=min(len(y), cfg["rge_subsample"]), replace=False)
    for name in cfg["models"]:
        mdl = make_model(name, seed); mdl.fit(X, y)                      # the original fit, as in 07 (boot = -1)
        fac = (lambda s=seed + 1999, mdl=mdl, name=name:
               MODELS[name](seed=s, hidden=mdl.hidden_, alpha=mdl.alpha_) if name == "NeuralNet" else make_model(name, s))
        cache = RGERefits(fac, X[sub], y[sub])
        imps, secs = explain(mdl, X, Xt, yt, Xe, Xc, B, cfg, seed + 1, cache)
        for ex, v in imps.items():
            rows.append(dict(base, model=name, explainer=ex, kind="clean", alpha=0.0, seconds=secs[ex],
                             **{f"imp_{j}": float(v[j]) for j in range(len(v))}))
        if not ref:
            continue
        # robustness: explanations on noisy test inputs (training data, background and model unchanged)
        for a in cfg["noise_levels"]:
            ns = seed + 300 + int(round(1000 * a))
            Xt_n = add_noise(Xt, sd, a, ns)
            Xc_n = add_noise(Xc, sd, a, ns + 1)
            imps_n, secs_n = explain(mdl, X, Xt_n, yt, Xt_n[: cfg["n_explain"]], Xc_n, B, cfg, seed + 1, cache)
            for ex, v in imps_n.items():
                rows.append(dict(base, model=name, explainer=ex, kind="noise", alpha=a, seconds=secs_n[ex],
                                 **{f"imp_{j}": float(v[j]) for j in range(len(v))}))
        # explainability: deletion curves in the order of each explainer's estimated importance (and of the truth)
        orders = {ex: np.argsort(-v, kind="stable") for ex, v in imps.items()}
        orders["truth_interventional"] = np.argsort(-I["interventional"], kind="stable")
        Xd = Xt[: cfg["n_deletion"]]
        for ex, o in orders.items():
            c = deletion_curve(mdl, Xd, B, o, n_draws=cfg["deletion_draws"], seed=seed + 7)
            rows.append(dict(base, model=name, explainer=ex, kind="deletion", alpha=0.0, seconds=0.0,
                             **{f"del_{k}": float(c[k]) for k in range(len(c))}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "rg_metrics.yaml"))
    ap.add_argument("--jobs", type=int, default=-2)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", type=int, default=None, help="run only the first N portfolios (timing test)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.quick:
        cfg.update(scenarios=["interaction"], rho=[0.8], default_rate=[0.08], replications=1, n_train=[20000],
                   models=["Scorecard", "GBM"])
    cells = list(itertools.product(cfg["scenarios"], cfg["rho"], cfg["n_train"], cfg["default_rate"],
                                   range(cfg["replications"])))
    if a.only:
        cells = cells[: a.only]
    tag = (Path(a.config).stem + "_quick") if a.quick else Path(a.config).stem
    part = ROOT / "results" / "raw" / f"{tag}_cells"; part.mkdir(parents=True, exist_ok=True)
    cell_file = lambda c: part / f"{c[0]}_rho{c[1]}_n{c[2]}_dr{c[3]}_rep{c[4]}.csv"

    def run_and_save(c):
        t0 = time.time()
        rows = run_portfolio(*c, cfg)
        tmp = cell_file(c).with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); tmp.replace(cell_file(c))
        return time.time() - t0

    todo = [c for c in cells if not cell_file(c).exists()]
    # the slowest portfolios (largest n) first, so the workers finish together
    todo.sort(key=lambda c: -c[2])
    print(f"{len(cells)} portfolios, {len(cells) - len(todo)} already done, {len(todo)} to run", flush=True)
    from joblib import Parallel, delayed
    Parallel(n_jobs=a.jobs, verbose=10)(delayed(run_and_save)(c) for c in todo)
    df = pd.concat([pd.read_csv(cell_file(c)) for c in cells], ignore_index=True)
    out = ROOT / "results" / "raw" / f"{tag}_results.csv"
    df.to_csv(out, index=False)
    print("done.", len(df), "rows ->", out)


if __name__ == "__main__":
    main()
