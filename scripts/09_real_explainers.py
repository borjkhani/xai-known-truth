"""All five explainers on the Taiwan credit-card data: robustness across non-overlapping training samples (T27).

The truth is unknown here, so explainers are compared on agreement between two fits trained on
non-overlapping samples of the same size (rank agreement of global importance, same main reason for
declined clients), on concentration and on runtime. Same split, features and samples as the real-data
section (scripts in results/real_taiwan). Usage: python scripts/09_real_explainers.py taiwan.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from xaitruth.explain import (kernel_shap, lime_attributions, permutation_importance, shap_conditional_gaussian,
                              shap_interventional, shapley_lorenz)
from xaitruth.metrics import importance_concentration
from xaitruth.models import make_model
from xaitruth.safe_metrics import rge

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "real_taiwan"
FEAT = ["LIMIT_BAL"] + [f"PAY_{k}" for k in (0, 2, 3, 4, 5, 6)] + [f"BILL_AMT{k}" for k in range(1, 7)] + [f"PAY_AMT{k}" for k in range(1, 7)]
MODS = ["Scorecard", "GAM", "GBM"]
SIZES = [2000, 12000]
PAIRS = 10
NEW_ONLY = "--new-only" in sys.argv      # v3.0: add KernelSHAP and LIME to the existing results
N_NEW = 100                            # borrowers explained by KernelSHAP and LIME


def explain(m, name, X, y, Xe, Xt, yt, seed):
    B = X[np.random.default_rng(seed).choice(len(y), 200, replace=False)]
    res, secs = {}, {}
    if NEW_ONLY:
        t = time.time(); pk = kernel_shap(m, Xe[:N_NEW], B, n_bg=50, seed=seed); res["kernel_shap"] = (np.abs(pk).mean(0), pk); secs["kernel_shap"] = time.time() - t
        t = time.time(); pl = lime_attributions(m, Xe[:N_NEW], X, num_samples=1000, seed=seed); res["lime"] = (np.abs(pl).mean(0), pl); secs["lime"] = time.time() - t
        return res, secs
    t = time.time(); phi = shap_interventional(m, Xe, B, seed=seed); res["shap_interventional"] = (np.abs(phi).mean(0), phi); secs["shap_interventional"] = time.time() - t
    t = time.time(); phc = shap_conditional_gaussian(m, Xe[:50], X, n_perm=16, n_mc=64, seed=seed); res["shap_conditional_gaussian"] = (np.abs(phc).mean(0), None); secs["shap_conditional_gaussian"] = time.time() - t
    t = time.time(); res["permutation_importance"] = (np.abs(permutation_importance(m, Xt, yt, 3, seed)), None); secs["permutation_importance"] = time.time() - t
    t = time.time(); res["shapley_lorenz"] = (np.abs(shapley_lorenz(m, Xt[:1000], B, n_perm=10, n_bg=30, seed=seed)), None); secs["shapley_lorenz"] = time.time() - t
    t = time.time(); res["rge_refit"] = (np.abs(rge(lambda: make_model(name, seed + 7), X, y, Xt, m.predict_proba(Xt))), None); secs["rge_refit"] = time.time() - t
    return res, secs


def one(n, r, Xp, yp, Xe, Xt, yt):
    perm = np.random.default_rng(1000 * n + r).permutation(len(yp)); halves = [perm[:n], perm[n:2 * n]]
    rows = []
    for m_ in MODS:
        fits = []
        for h, idx in enumerate(halves):
            seed = 1000 * n + 10 * r + h
            m = make_model(m_, seed=seed).fit(Xp[idx], yp[idx])
            res, secs = explain(m, m_, Xp[idx], yp[idx], Xe, Xt, yt, seed)
            fits.append((res, secs, m.predict_proba(Xe)))
        (a, sa, pa), (b, sb, pb) = fits
        dec = np.argsort(-(pa + pb))[: len(Xe) // 5]
        for ex in a:
            Ia, Ib = a[ex][0], b[ex][0]
            row = dict(n_train=n, pair=r, model=m_, explainer=ex, rank_agreement=spearmanr(Ia, Ib).statistic,
                       conc=np.mean([importance_concentration(Ia), importance_concentration(Ib)]),
                       seconds=np.mean([sa[ex], sb[ex]]))
            if a[ex][1] is not None:
                k = len(a[ex][1])
                d = dec if k == len(Xe) else np.argsort(-(pa[:k] + pb[:k]))[: k // 5]   # declined among those explained
                row["first_reason_same"] = float(np.mean(a[ex][1][d].argmax(1) == b[ex][1][d].argmax(1)))
            rows.append(row)
    return rows


def main():
    df = pd.read_csv([a for a in sys.argv[1:] if not a.startswith("--")][0])
    X_all = df[FEAT].to_numpy(float); y_all = df["default payment next month"].to_numpy(int)
    rng = np.random.default_rng(20261217)                     # the same test split as the real-data section
    te = np.concatenate([rng.choice(np.where(y_all == c)[0], int(round(6000 * (y_all == c).mean())), replace=False) for c in (0, 1)])
    pool = np.setdiff1d(np.arange(len(y_all)), te)
    Xt, yt = X_all[te], y_all[te]; Xe = Xt[rng.choice(len(te), 1000, replace=False)]
    Xp, yp = X_all[pool], y_all[pool]
    jobs = [(n, r) for n in SIZES for r in range(PAIRS)]
    rows = Parallel(n_jobs=2, verbose=10)(delayed(one)(n, r, Xp, yp, Xe, Xt, yt) for n, r in jobs)
    R = pd.DataFrame([x for rr in rows for x in rr])
    if NEW_ONLY:
        old = pd.read_csv(OUT / "explainers_pairs.csv")
        R = pd.concat([old[~old.explainer.isin(R.explainer.unique())], R], ignore_index=True)
    R.to_csv(OUT / "explainers_pairs.csv", index=False)
    t = R.groupby(["explainer", "model", "n_train"])[["rank_agreement", "first_reason_same", "conc", "seconds"]].mean().round(3)
    t.to_csv(ROOT / "results" / "summary_grid_v2" / "T27_taiwan_explainers.csv")
    print(R.groupby(["explainer", "n_train"])[["rank_agreement", "conc", "seconds"]].mean().round(3))


if __name__ == "__main__":
    main()
