"""Concentration of each explanation and its Gini correlation with the truth (tables T24-T25).

Computed from the explanations already saved by the revision run (results/raw/grid_v2_results.csv.gz),
so no new simulation is needed.

T24  concentration (Gini of the importance shares) of each explainer, by model and training size,
     next to the concentration of the true explanation; "excess" = explainer minus truth.
T25  agreement with the true importance: Spearman (ranks only) and Gini correlation (values and
     ranks; both directions and their mean), by explainer, model and training size.
Each explainer is compared with the truth that it targets: conditional SHAP with the conditional
key, all others with the interventional key (T25 also gives every explainer against both keys).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from xaitruth.metrics import gini_correlations, importance_concentration

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "summary_grid_v2"


def main():
    d = pd.read_csv(ROOT / "results" / "raw" / "grid_v2_results.csv.gz")
    imp = [f"imp_{j}" for j in range(12)]; tim = [f"true_imp_{j}" for j in range(12)]
    I, T = d[imp].to_numpy(float), d[tim].to_numpy(float)
    d["conc"] = [importance_concentration(r) for r in I]
    d["conc_true"] = [importance_concentration(r) for r in T]
    G = pd.DataFrame([gini_correlations(a, b) for a, b in zip(I, T)], index=d.index)
    d = pd.concat([d, G], axis=1)
    d["target"] = np.where(d.explainer == "shap_conditional_gaussian", "conditional", "interventional")
    keep = ["scenario", "rho", "n_train", "default_rate", "rep", "model", "explainer", "truth", "spearman",
            "conc", "conc_true", "gini_est_true", "gini_true_est", "gini_mean"]
    d[keep].to_csv(ROOT / "results" / "raw" / "grid_v2_conc_gini.csv.gz", index=False)

    own = d[d.truth == d.target].copy(); own["conc_excess"] = own.conc - own.conc_true
    t24 = own.groupby(["explainer", "model", "n_train"]).agg(
        conc=("conc", "mean"), conc_true=("conc_true", "mean"), excess=("conc_excess", "mean"),
        excess_sd=("conc_excess", "std"), n=("conc", "size")).round(4).reset_index()
    t24.to_csv(OUT / "T24_concentration.csv", index=False)
    t25 = d.groupby(["truth", "explainer", "model", "n_train"]).agg(
        spearman=("spearman", "mean"), gini_mean=("gini_mean", "mean"), gini_est_true=("gini_est_true", "mean"),
        gini_true_est=("gini_true_est", "mean"), n=("spearman", "size")).round(4).reset_index()
    t25.to_csv(OUT / "T25_gini_correlation.csv", index=False)
    print(own.groupby("explainer")[["conc", "conc_true", "conc_excess"]].mean().round(3))
    print(own.groupby(["explainer", "n_train"])[["spearman", "gini_mean"]].mean().unstack().round(3))


if __name__ == "__main__":
    main()
