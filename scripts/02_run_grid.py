"""Main experiment: every (scenario, rho, n, default rate, replication) cell.

For each simulated portfolio we
  1. fit Scorecard, GBM and NeuralNet;
  2. score accuracy (AUC, Brier, RGA) on a fresh test portfolio;
  3. compute the exact true explanations (interventional + conditional);
  4. explain each fitted model (and, as an oracle reference, the TRUE model
     with the same explainer, which isolates explainer error from model error);
  5. compare explanations with the truth and compute truth-free measures
     (RGE, Shapley-Lorenz, explanation stability across bootstrap refits).
One CSV row per (cell, replication, model, explainer, truth key).

Usage:  python scripts/02_run_grid.py --config configs/grid.yaml --jobs 4
        python scripts/02_run_grid.py --quick        (tiny grid for checking)
Each finished cell is saved to results/raw/<config>_cells/; re-running the same command resumes.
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
from scipy.special import expit
from scipy.stats import kendalltau
from sklearn.metrics import brier_score_loss, roc_auc_score

from xaitruth import DRIVERS, NULLS, TrueModel, global_importance, interventional_shap
from xaitruth import metrics as M
from xaitruth.explain import (permutation_importance, shap_conditional_gaussian,
                              shap_interventional, shapley_lorenz)
from xaitruth.models import MODELS, make_model
from xaitruth.safe_metrics import rga, rge
from xaitruth.truth import conditional_shap

ROOT = Path(__file__).resolve().parents[1]


class OracleModel:
    """The true model wrapped like a fitted model (for explainer-error reference)."""
    name = "Oracle"

    def __init__(self, tm: TrueModel):
        self.tm = tm

    def decision_function(self, X):
        return self.tm.log_odds(X)

    def predict_proba(self, X):
        return self.tm.pd(X)


def run_cell(scenario, rho, n, dr, rep, cfg):
    seed = cfg["seed"] + 7919 * rep + zlib.crc32(f"{scenario}|{rho}|{n}|{dr}".encode()) % 100_000  # stable across processes
    rng = np.random.default_rng(seed)
    tm = TrueModel(scenario=scenario, rho=rho, default_rate=dr)
    X, y, _ = tm.sample(n, seed=seed)
    Xt, yt, pt = tm.sample(cfg["n_test"], seed=seed + 1)
    Zc = tm.sample_latent(cfg["n_explain_conditional"], np.random.default_rng(seed + 2))
    from xaitruth.dgp import _marginals
    Xc = _marginals(Zc)                                  # borrowers for conditional keys
    Xe = Xt[: cfg["n_explain"]]                          # borrowers for interventional keys
    B = X[rng.choice(n, size=min(cfg["n_background"], n), replace=False)]

    truth_int = interventional_shap(tm, Xe, B)
    truth_cond = conditional_shap(tm, Zc, n_perm=32, n_mc=128, seed=seed + 3)
    I_true_int = global_importance(truth_int)
    I_true_cond = global_importance(truth_cond)

    base = dict(scenario=scenario, rho=rho, n_train=n, default_rate=dr, rep=rep,
                true_auc=roc_auc_score(yt, pt))
    rows = []
    fitted = {}
    for name in cfg["models"] + ["Oracle"]:
        t0 = time.time()
        if name == "Oracle":
            mdl = OracleModel(tm)
        else:
            mdl = make_model(name, seed)
            mdl.fit(X, y)
            fitted[name] = mdl
        ph = mdl.predict_proba(Xt)
        acc = dict(auc=roc_auc_score(yt, ph), brier=brier_score_loss(yt, ph), rga=rga(yt, ph))

        # explanations ------------------------------------------------------
        expl = {}
        phi_i = shap_interventional(mdl, Xe, B, seed=seed) if name != "Oracle" else truth_int
        expl["shap_interventional"] = ("interventional", phi_i, Xe)
        phi_c = shap_conditional_gaussian(mdl, Xc, X, n_perm=16, n_mc=64, seed=seed)
        expl["shap_conditional_gaussian"] = ("conditional", phi_c, Xc)

        glob = {"permutation_importance": permutation_importance(mdl, Xt[:5000], yt[:5000], 3, seed),
                "shapley_lorenz": shapley_lorenz(mdl, Xt[:1000], B, n_perm=10, n_bg=30, seed=seed)}
        if name != "Oracle" and "rge_refit" in cfg["explainers"]:
            sub = rng.choice(n, size=min(n, 20_000), replace=False)
            fac = ((lambda: MODELS["NeuralNet"](seed=seed, hidden=mdl.hidden_, alpha=mdl.alpha_))
                   if name == "NeuralNet" else (lambda nm=name: make_model(nm, seed)))  # NN: reuse tuned settings
            glob["rge_refit"] = rge(fac, X[sub], y[sub], Xt[:5000], ph[:5000])

        # truth-free stability: B bootstrap refits, mean Kendall of SHAP importance with the original
        stab = np.nan
        if name != "Oracle":
            taus = []
            for b in range(cfg.get("bootstrap_refits", 1)):
                bi = rng.integers(0, n, n)
                m2 = make_model(name, seed + 11 + b)
                if name == "NeuralNet" and hasattr(mdl, "hidden_"):
                    m2 = MODELS[name](seed=seed + 11 + b, hidden=mdl.hidden_, alpha=mdl.alpha_)  # no re-tuning
                m2.fit(X[bi], y[bi])
                taus.append(kendalltau(global_importance(phi_i),
                                       global_importance(shap_interventional(m2, Xe[:300], B, seed))).statistic)
            stab = float(np.mean(taus))
        rc_dec = M.declined_reason_codes(mdl.predict_proba(Xe), phi_i, truth_int)

        for ex, (key, phi, Xs) in expl.items():
            truth = truth_int if key == "interventional" else truth_cond
            for tkey, tphi, Itrue in (("interventional", truth_int, I_true_int),
                                      ("conditional", truth_cond, I_true_cond)):
                Ih = global_importance(phi)
                g = M.all_global(Ih, Itrue, NULLS)
                r = dict(base, model=name, explainer=ex, truth=tkey, **acc, **g,
                         stability=stab, seconds=time.time() - t0,
                         **{f"imp_{j}": Ih[j] for j in range(len(Ih))},
                         **{f"true_imp_{j}": Itrue[j] for j in range(len(Itrue))})
                if tkey == key:  # local metrics only on the same borrowers
                    r.update(M.all_local(Xs, phi, tphi, DRIVERS))
                    if ex == "shap_interventional":
                        r.update(rc_dec)
                rows.append(r)
        for ex, I_hat in glob.items():
            for tkey, Itrue in (("interventional", I_true_int), ("conditional", I_true_cond)):
                rows.append(dict(base, model=name, explainer=ex, truth=tkey, **acc,
                                 **M.all_global(np.abs(I_hat), Itrue, NULLS), stability=stab,
                                 seconds=time.time() - t0,
                                 **{f"imp_{j}": abs(I_hat[j]) for j in range(len(I_hat))},
                                 **{f"true_imp_{j}": Itrue[j] for j in range(len(Itrue))}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "grid.yaml"))
    ap.add_argument("--jobs", type=int, default=-2, help="parallel workers; -2 = all cores but one")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.quick:
        cfg.update(scenarios=["interaction"], rho=[0.0, 0.8], n_train=[5000], default_rate=[0.08],
                   replications=1, n_test=5000, n_explain=200, n_explain_conditional=20,
                   n_background=100)
    cells = list(itertools.product(cfg["scenarios"], cfg["rho"], cfg["n_train"],
                                   cfg["default_rate"], range(cfg["replications"])))
    tag = "quick" if a.quick else Path(a.config).stem
    out = ROOT / "results" / "raw"
    part = out / f"{tag}_cells"; part.mkdir(parents=True, exist_ok=True)

    def cell_file(c):
        sc, rho, n, dr, rep = c
        return part / f"{sc}_rho{rho}_n{n}_dr{dr}_rep{rep}.csv"

    def run_and_save(c):
        rows = run_cell(*c, cfg)
        tmp = cell_file(c).with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(cell_file(c))  # atomic: a cell file exists only when complete
        return len(rows)

    todo = [c for c in cells if not cell_file(c).exists()]
    print(f"{len(cells)} cells, {len(cells) - len(todo)} already done, {len(todo)} to run", flush=True)
    from joblib import Parallel, delayed
    Parallel(n_jobs=a.jobs, verbose=10)(delayed(run_and_save)(c) for c in todo)
    df = pd.concat([pd.read_csv(cell_file(c)) for c in cells], ignore_index=True)
    df.to_csv(out / f"{tag}_results.csv", index=False)
    print(df.groupby(["rho", "model", "explainer", "truth"])[["auc", "spearman", "null_mass"]].mean().round(3))


if __name__ == "__main__":
    main()
