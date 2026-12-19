"""Robustness of the explainers: how much does each explanation change across bootstrap refits?

Follows the robustness check of Calzarossa, Giudici & Zieni (2025, Artificial Intelligence Review):
the training portfolio is resampled with replacement B times, the model is refitted on each
resample, and every explainer is computed again on the same test borrowers. The script stores
each global importance vector, so concentration, rank stability and "significant" features
(5th percentile above the uniform level 1/K) can be computed afterwards (scripts/08_robustness_tables.py).

The portfolios are the main grid's own (same seeds as scripts/02_run_grid.py), at one training size.

Usage:  python scripts/07_robustness.py --config configs/robustness.yaml --jobs 16
Each finished portfolio is saved to results/raw/robustness_cells/; re-running resumes.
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
from xaitruth.safe_metrics import rge
from xaitruth.truth import conditional_shap

ROOT = Path(__file__).resolve().parents[1]


def explain_all(mdl, name, X, y, Xt, yt, Xe, Xc, B, cfg, seed, rge_factory):
    """Global importance (length 12) of every explainer for one fitted model."""
    out, secs = {}, {}
    E = cfg["explainers"]
    if "shap_interventional" in E:
        t = time.time(); out["shap_interventional"] = global_importance(shap_interventional(mdl, Xe, B, seed=seed)); secs["shap_interventional"] = time.time() - t
    if "shap_conditional_gaussian" in E:
        t = time.time(); out["shap_conditional_gaussian"] = global_importance(
            shap_conditional_gaussian(mdl, Xc, X, n_perm=16, n_mc=64, seed=seed)); secs["shap_conditional_gaussian"] = time.time() - t
    if "permutation_importance" in E:
        t = time.time(); out["permutation_importance"] = np.abs(permutation_importance(mdl, Xt[:5000], yt[:5000], 3, seed)); secs["permutation_importance"] = time.time() - t
    if "shapley_lorenz" in E:
        t = time.time(); out["shapley_lorenz"] = np.abs(shapley_lorenz(mdl, Xt[:1000], B, n_perm=10, n_bg=30, seed=seed)); secs["shapley_lorenz"] = time.time() - t
    m = cfg.get("n_explain_new", 100)       # KernelSHAP and LIME explain the first m borrowers of Xe
    if "kernel_shap" in E:
        t = time.time(); out["kernel_shap"] = global_importance(kernel_shap(
            mdl, Xe[:m], B, n_bg=cfg.get("kernel_n_bg", 50), nsamples=cfg.get("kernel_nsamples", "auto"), seed=seed)); secs["kernel_shap"] = time.time() - t
    if "lime" in E:
        t = time.time(); out["lime"] = global_importance(lime_attributions(
            mdl, Xe[:m], X, num_samples=cfg.get("lime_samples", 1000), seed=seed)); secs["lime"] = time.time() - t
    if rge_factory is not None:
        rng = np.random.default_rng(seed + 5)
        sub = rng.choice(len(y), size=min(len(y), cfg["rge_subsample"]), replace=False)
        ph = mdl.predict_proba(Xt[:5000])
        t = time.time(); out["rge_refit"] = np.abs(rge(rge_factory, X[sub], y[sub], Xt[:5000], ph)); secs["rge_refit"] = time.time() - t
    return out, secs


def run_portfolio(scenario, rho, n, dr, rep, cfg):
    # the same seed and draws as scripts/02_run_grid.py, so these are the grid's own portfolios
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
    I_int = global_importance(interventional_shap(tm, Xe, B))
    I_cond = global_importance(conditional_shap(tm, Zc, n_perm=32, n_mc=128, seed=seed + 3))
    base = dict(scenario=scenario, rho=rho, n_train=n, default_rate=dr, rep=rep)
    keys = [("interventional", I_int), ("conditional", I_cond)]
    if {"kernel_shap", "lime"} & set(cfg["explainers"]):     # the same borrowers as KernelSHAP and LIME
        keys.append(("interventional_sub", global_importance(interventional_shap(tm, Xe[: cfg.get("n_explain_new", 100)], B))))
    rows = [dict(base, model="truth", explainer=k, boot=-1, seconds=0.0,
                 **{f"imp_{j}": v[j] for j in range(len(v))}) for k, v in keys]
    brng = np.random.default_rng(seed + 99)
    for name in cfg["models"]:
        mdl0 = make_model(name, seed); mdl0.fit(X, y)          # NN: tuned once, settings reused below
        def new_model(s, name=name, mdl0=mdl0):
            # refits are trained on bootstrap samples: keep copies of a row on one side of the early-stopping split
            # (v3.0 fix; without it boosting and the network never stop early on a bootstrap sample)
            m = (MODELS[name](seed=s, hidden=mdl0.hidden_, alpha=mdl0.alpha_) if name == "NeuralNet"
                 else make_model(name, s))
            m.group_duplicates = True
            return m
        n_boot = cfg.get("bootstrap_refits_by_n", {}).get(n, cfg["bootstrap_refits"])
        for b in range(-1, n_boot):                              # b = -1: the original fit
            if b < 0:
                mdl, Xb, yb = mdl0, X, y
            else:
                bi = brng.integers(0, n, n); Xb, yb = X[bi], y[bi]
                mdl = new_model(seed + 1000 + b); mdl.fit(Xb, yb)
            use_rge = "rge_refit" in cfg["explainers"] and (b < cfg.get("rge_bootstraps", cfg["bootstrap_refits"]))
            fac = (lambda s=seed + 2000 + b: new_model(s)) if use_rge else None
            imps, secs = explain_all(mdl, name, Xb, yb, Xt, yt, Xe, Xc, B, cfg, seed + b + 1, fac)
            for ex, I in imps.items():
                rows.append(dict(base, model=name, explainer=ex, boot=b, seconds=secs[ex],
                                 **{f"imp_{j}": float(I[j]) for j in range(len(I))}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "robustness.yaml"))
    ap.add_argument("--jobs", type=int, default=-2)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", type=int, default=None, help="run only the first N portfolios (timing test)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.quick:
        cfg.update(scenarios=["interaction"], rho=[0.8], default_rate=[0.08], replications=1, bootstrap_refits=2,
                   rge_bootstraps=1, n_test=5000, n_explain=100, n_explain_conditional=10, n_background=100,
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
    print(f"{len(cells)} portfolios, {len(cells) - len(todo)} already done, {len(todo)} to run", flush=True)
    from joblib import Parallel, delayed
    Parallel(n_jobs=a.jobs, verbose=10)(delayed(run_and_save)(c) for c in todo)
    df = pd.concat([pd.read_csv(cell_file(c)) for c in cells], ignore_index=True)
    df.to_csv(ROOT / "results" / "raw" / f"{tag}_results.csv", index=False)
    print("done.", len(df), "rows")


if __name__ == "__main__":
    main()
