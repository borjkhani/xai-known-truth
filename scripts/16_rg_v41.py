"""v4.1: explanation-based explainability (AURGE) and robustness to noise on continuous variables (AURGR).

Simple idea
-----------
Following Prof. Giudici's answers of 22 Dec 2026:
  * Explainability now compares explanations, not predictions: the variables are removed one at a time in the order of
    each method's own importance, the method explains the model again, and RGE_k = 1 - RGA(full explanation,
    explanation without the first k variables).
  * Robustness adds Gaussian noise only to the continuous variables (the three counts are left as they are), with
    stronger noise, 0.2 to 1.0 standard deviations.
Fidelity (AURGA) is unchanged and taken from scripts/12_rg_metrics.py.

Scientific version
------------------
The 90 portfolios of configs/rg_metrics.yaml at the reference size (20,000 borrowers), the same seeds and the same
original fits as scripts/12_rg_metrics.py. "Removing" variables means holding them at their training means inside the
model (MaskedModel), and also in the explained borrowers and the background, so that the model no longer depends on
them; their importance is then set to zero. RGE explainers reuse their drop-one refits. Noise: N(0, (alpha sd_j)^2) on
the continuous columns of the test, explanation and conditional sets only.

Usage: python scripts/16_rg_v41.py --config configs/rg_v41.yaml --jobs 6
Each finished portfolio is saved to results/raw/rg_v41_cells/; re-running resumes.
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from xaitruth import TrueModel, global_importance
from xaitruth.explain import (kernel_shap, lime_attributions, permutation_importance,
                              shap_conditional_gaussian, shap_interventional, shapley_lorenz)
from xaitruth.models import MODELS, make_model
from xaitruth.rg_explain import MaskedModel, RGERefits, add_noise, mask_columns, rge_explanation_curve

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("s12", ROOT / "scripts" / "12_rg_metrics.py")
s12 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(s12)
EXPL = ["shap_interventional", "shap_conditional_gaussian", "permutation_importance", "shapley_lorenz",
        "kernel_shap", "lime", "rge_refit"]


def explain_one(ex, mdl, X, Xt, yt, Xe, Xc, B, cfg, seed, rge_cache):
    """Global importance of one explainer, with exactly the calls of scripts/12_rg_metrics.explain."""
    m = cfg["n_explain_new"]
    if ex == "shap_interventional":
        return global_importance(shap_interventional(mdl, Xe, B, seed=seed))
    if ex == "shap_conditional_gaussian":
        return global_importance(shap_conditional_gaussian(mdl, Xc, X, n_perm=16, n_mc=64, seed=seed))
    if ex == "permutation_importance":
        return np.abs(permutation_importance(mdl, Xt[:5000], yt[:5000], 3, seed))
    if ex == "shapley_lorenz":
        return np.abs(shapley_lorenz(mdl, Xt[:1000], B, n_perm=10, n_bg=30, seed=seed))
    if ex == "kernel_shap":
        # after masking, the background can have fewer distinct rows than k-means centroids: use at most that many
        nb = min(cfg["kernel_n_bg"], len(np.unique(B, axis=0)))
        return global_importance(kernel_shap(mdl, Xe[:m], B, n_bg=nb, nsamples=cfg["kernel_nsamples"], seed=seed))
    if ex == "lime":
        return global_importance(lime_attributions(mdl, Xe[:m], X, num_samples=cfg["lime_samples"], seed=seed))
    if ex == "rge_refit":
        return rge_cache.importance(mdl, Xt[:5000])
    raise ValueError(ex)


def run_portfolio(scenario, rho, n, dr, rep, cfg):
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
    mu, sd = X.mean(0), X.std(0)
    cont = cfg["continuous_cols"]
    sub = np.random.default_rng(seed + 5).choice(len(y), size=min(len(y), cfg["rge_subsample"]), replace=False)
    rows = []
    for name in cfg["models"]:
        mdl = make_model(name, seed); mdl.fit(X, y)                      # the original fit, as in scripts 07 and 12
        fac = (lambda s=seed + 1999, mdl=mdl, name=name:
               MODELS[name](seed=s, hidden=mdl.hidden_, alpha=mdl.alpha_) if name == "NeuralNet" else make_model(name, s))
        cache = RGERefits(fac, X[sub], y[sub])
        clean = {}
        for ex in EXPL:
            t = time.time()
            v = np.asarray(explain_one(ex, mdl, X, Xt, yt, Xe, Xc, B, cfg, seed + 1, cache), float)
            clean[ex] = v
            rows.append(dict(base, model=name, explainer=ex, kind="clean", alpha=0.0, k=0, seconds=time.time() - t,
                             **{f"imp_{j}": float(v[j]) for j in range(len(v))}))
        # robustness: noise on the continuous columns only
        for a in cfg["noise_levels"]:
            ns = seed + 300 + int(round(1000 * a))
            Xt_n = add_noise(Xt, sd, a, ns, cols=cont); Xc_n = add_noise(Xc, sd, a, ns + 1, cols=cont)
            for ex in EXPL:
                t = time.time()
                v = np.asarray(explain_one(ex, mdl, X, Xt_n, yt, Xt_n[: cfg["n_explain"]], Xc_n, B, cfg, seed + 1, cache), float)
                rows.append(dict(base, model=name, explainer=ex, kind="noise", alpha=a, k=0, seconds=time.time() - t,
                                 **{f"imp_{j}": float(v[j]) for j in range(len(v))}))
        # explainability: the explanation after removing the first k variables of the explainer's own order
        for ex in EXPL:
            order = np.argsort(-clean[ex], kind="stable")
            t = time.time(); raw = {}

            def imp_fn(cols, ex=ex):
                if len(cols) == len(mu):
                    return np.zeros(len(mu))
                mm = MaskedModel(mdl, cols, mu)
                v = np.asarray(explain_one(ex, mm, X, mask_columns(Xt, cols, mu), yt, mask_columns(Xe, cols, mu),
                                           mask_columns(Xc, cols, mu), mask_columns(B, cols, mu), cfg, seed + 1, cache), float)
                raw[len(cols)] = float(np.abs(v[list(cols)]).sum() / max(np.abs(v).sum(), 1e-300))   # share left on removed
                return v

            c = rge_explanation_curve(imp_fn, clean[ex], order, mu)
            rows.append(dict(base, model=name, explainer=ex, kind="deletion_expl", alpha=0.0, k=0, seconds=time.time() - t,
                             **{f"del_{k}": float(c[k]) for k in range(len(c))},
                             **{f"removed_share_{k}": raw.get(k, np.nan) for k in range(1, len(c))}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "rg_v41.yaml"))
    ap.add_argument("--jobs", type=int, default=-2)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.quick:
        cfg.update(scenarios=["interaction"], rho=[0.8], default_rate=[0.08], replications=1, models=["Scorecard", "GBM"])
    cells = list(itertools.product(cfg["scenarios"], cfg["rho"], [cfg["reference_n"]], cfg["default_rate"], range(cfg["replications"])))
    tag = (Path(a.config).stem + "_quick") if a.quick else Path(a.config).stem
    part = ROOT / "results" / "raw" / f"{tag}_cells"; part.mkdir(parents=True, exist_ok=True)
    cell_file = lambda c: part / f"{c[0]}_rho{c[1]}_n{c[2]}_dr{c[3]}_rep{c[4]}.csv"

    def run_and_save(c):
        rows = run_portfolio(*c, cfg)
        tmp = cell_file(c).with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); tmp.replace(cell_file(c))

    todo = [c for c in cells if not cell_file(c).exists()]
    print(f"{len(cells)} portfolios, {len(cells) - len(todo)} already done, {len(todo)} to run", flush=True)
    from joblib import Parallel, delayed
    Parallel(n_jobs=a.jobs, verbose=10)(delayed(run_and_save)(c) for c in todo)
    df = pd.concat([pd.read_csv(cell_file(c)) for c in cells], ignore_index=True)
    out = ROOT / "results" / "raw" / f"{tag}_results.csv"
    df.to_csv(out, index=False)
    print("done.", len(df), "rows ->", out)


if __name__ == "__main__":
    main()
