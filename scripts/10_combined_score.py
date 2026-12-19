"""Combined multi-criteria score of the explainers (table T28) and fidelity across sample sizes for all seven
explainers on the robustness portfolios (table T25b).

Simple idea
-----------
No single criterion is enough to trust an explanation method. For every portfolio, model and explainer we score
three criteria from 0 (worst) to 1 (best) and take their plain mean:
  fidelity       the Gini correlation between the explainer's importance and the true importance
  robustness     the rank stability of the importance across 20 bootstrap refits
  concentration  closeness of the explanation's concentration to the true concentration:
                 1 - |C - C*| / ((K-1)/K), the gap as a share of the full concentration scale
As a check that does not depend on the scales, the explainers are also ranked within each portfolio and model on
each criterion, and the three ranks are averaged.

Inputs: results/raw/robustness_per_portfolio.csv (scripts/08_robustness_tables.py, all seven explainers),
        results/raw/grid_v2_conc_gini.csv.gz (scripts/06_concentration_gini.py, the five original explainers).
Outputs: results/summary_grid_v2/T28_combined_score.csv, T28_combined_by_model.csv, T25b_fidelity_seven.csv,
         results/raw/combined_per_portfolio.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
K = 12
CMAX = (K - 1) / K
PORT = ["scenario", "rho", "n_train", "default_rate", "rep"]


def scores(P: pd.DataFrame) -> pd.DataFrame:
    P = P.copy()
    P["fidelity"] = P.gini_mean.clip(0, 1)
    P["robustness"] = P.rank_stability.clip(0, 1)
    P["concentration"] = (1 - (P.conc - P.conc_true).abs() / CMAX).clip(0, 1)
    P["combined"] = P[["fidelity", "robustness", "concentration"]].mean(axis=1)
    # truth-free variant for comparison only: raw concentration as 'higher is better'
    P["combined_raw_conc"] = pd.concat([P.fidelity, P.robustness, P.conc / CMAX], axis=1).mean(axis=1)
    g = P.groupby(PORT + ["model"])
    for c in ("fidelity", "robustness", "concentration"):
        P[f"rank_{c}"] = g[c].rank(ascending=False, method="average")
    P["mean_rank"] = P[["rank_fidelity", "rank_robustness", "rank_concentration"]].mean(axis=1)
    P["best_combined"] = g.combined.transform(lambda s: (s == s.max()) / (s == s.max()).sum())
    P["best_mean_rank"] = g.mean_rank.transform(lambda s: (s == s.min()) / (s == s.min()).sum())
    return P


def main():
    P = pd.read_csv(ROOT / "results" / "raw" / "robustness_per_portfolio.csv")
    full = P[P.n_boot >= 2].copy()                    # n = 20,000: all three criteria
    S = scores(full)
    S.to_csv(ROOT / "results" / "raw" / "combined_per_portfolio.csv", index=False)
    cols = ["fidelity", "robustness", "concentration", "combined", "mean_rank", "best_combined", "best_mean_rank",
            "combined_raw_conc"]
    T = S.groupby("explainer")[cols].mean().round(3).sort_values("combined", ascending=False)
    T["n"] = S.groupby("explainer").size()
    out = ROOT / "results" / "summary_grid_v2"
    T.to_csv(out / "T28_combined_score.csv")
    S.groupby(["explainer", "model"])[cols].mean().round(3).to_csv(out / "T28_combined_by_model.csv")
    S.groupby(["explainer", "default_rate"])[cols].mean().round(3).to_csv(out / "T28_combined_by_default_rate.csv")
    print(T.to_string())
    print(S.groupby(["default_rate", "explainer"]).combined.mean().unstack(0).round(3).to_string())

    # fidelity and concentration across sample sizes on the same 90 portfolio cells, all seven explainers
    G = pd.read_csv(ROOT / "results" / "raw" / "grid_v2_conc_gini.csv.gz")
    G["target"] = np.where(G.explainer == "shap_conditional_gaussian", "conditional", "interventional")
    G = G[(G.truth == G.target) & (G.model != "Oracle")]
    cells = full[PORT[:2] + PORT[3:]].drop_duplicates()
    G = G.merge(cells, on=PORT[:2] + PORT[3:])
    new = P[P.explainer.isin(["kernel_shap", "lime"])]
    F = pd.concat([G[PORT + ["model", "explainer", "gini_mean", "spearman", "conc", "conc_true"]],
                   new[PORT + ["model", "explainer", "gini_mean", "spearman", "conc", "conc_true"]]], ignore_index=True)
    F["conc_gap"] = F.conc - F.conc_true
    T25b = F.groupby(["explainer", "n_train"])[["gini_mean", "spearman", "conc", "conc_gap"]].mean().round(3)
    T25b["n"] = F.groupby(["explainer", "n_train"]).size()
    T25b.to_csv(out / "T25b_fidelity_seven.csv")
    print(T25b.to_string())


if __name__ == "__main__":
    main()
