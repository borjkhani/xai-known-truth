"""Tables T26 (simulation) and T27 (Taiwan data) on the robustness of each explainer.

Reads results/raw/robustness_results.csv (scripts/07_robustness.py). For each portfolio, model and
explainer, over the original fit (boot = -1) and its bootstrap refits (boot >= 0):
  rank_stability    mean Spearman correlation between each refit's importance and the original's
  conc_sd           standard deviation of the concentration across refits (lower = more robust)
  n_significant     features whose 5th-percentile importance share across refits exceeds 1/K
                    (Calzarossa, Giudici & Zieni 2025)
  sig_true_drivers  share of the significant features that are true drivers
  sig_recall        share of the truth's significant features (share > 1/K) that the explainer also finds
  fidelity          Spearman and Gini correlation of the original fit's importance with the truth
  seconds           median time per explanation
Usage: python scripts/08_robustness_tables.py [results/raw/robustness_results.csv]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from xaitruth import DRIVERS
from xaitruth.metrics import gini_correlations, importance_concentration

ROOT = Path(__file__).resolve().parents[1]
K = 12


def summarise(d):
    imp = [f"imp_{j}" for j in range(K)]
    key = ["scenario", "rho", "n_train", "default_rate", "rep"]
    truth = d[d.model == "truth"].set_index(key + ["explainer"])[imp]
    rows = []
    for kv, g in d[d.model != "truth"].groupby(key + ["model", "explainer"]):
        *port, m, ex = kv
        tkey = ("conditional" if ex == "shap_conditional_gaussian"
                else "interventional_sub" if ex in ("kernel_shap", "lime") else "interventional")
        T = truth.loc[tuple(port) + (tkey,)].to_numpy(float)
        A = g.sort_values("boot")[imp].to_numpy(float)
        A = np.abs(A); S = A / A.sum(axis=1, keepdims=True)       # importance shares
        I0, R = S[0], S[1:]
        stab = np.mean([spearmanr(I0, r).statistic for r in R]) if len(R) else np.nan
        conc = np.array([importance_concentration(r) for r in S])
        lb = np.percentile(R if len(R) else S, 5, axis=0)
        sig = set(np.where(lb > 1 / K)[0]); tsig = set(np.where(T / T.sum() > 1 / K)[0])
        gc = gini_correlations(I0, T)
        rows.append(dict(zip(key, port), model=m, explainer=ex, n_boot=len(R), rank_stability=stab,
                         conc=conc[0], conc_sd=conc[1:].std(ddof=1) if len(R) > 1 else np.nan,
                         conc_true=importance_concentration(T), n_significant=len(sig),
                         sig_true_drivers=len(sig & set(DRIVERS)) / len(sig) if sig else np.nan,
                         sig_recall=len(sig & tsig) / len(tsig) if tsig else np.nan,
                         spearman=spearmanr(I0, T).statistic, gini_mean=gc["gini_mean"],
                         seconds=g.seconds.median()))
    return pd.DataFrame(rows)


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "raw" / "robustness_results.csv"
    d = pd.read_csv(src)
    # v3.0: boosting and the network refitted with the duplicate-aware early-stopping split (replaces their v2.0
    # refits), and KernelSHAP and LIME for all models. Later files override earlier ones row by row.
    for f in ("robustness_fix_results.csv", "robustness_new_explainers_results.csv"):
        f = ROOT / "results" / "raw" / f
        if len(sys.argv) == 1 and f.exists():
            d = pd.concat([d, pd.read_csv(f)], ignore_index=True)
    d = d.drop_duplicates(subset=["scenario", "rho", "n_train", "default_rate", "rep", "model", "explainer", "boot"],
                          keep="last")
    P = summarise(d)
    tag = "quick" if "quick" in src.name else ""
    P.to_csv(ROOT / "results" / "raw" / f"robustness{('_' + tag) if tag else ''}_per_portfolio.csv", index=False)
    cols = ["rank_stability", "conc", "conc_true", "conc_sd", "n_significant", "sig_true_drivers", "sig_recall",
            "spearman", "gini_mean", "seconds"]
    t = P.groupby(["explainer", "model"])[cols].mean().round(3)
    t["portfolios"] = P.groupby(["explainer", "model"]).size()
    out = ROOT / "results" / "summary_grid_v2" / f"T26_robustness{('_' + tag) if tag else ''}.csv"
    t.to_csv(out)
    print(P.groupby("explainer")[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
