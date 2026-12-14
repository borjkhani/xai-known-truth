"""Summarise a grid run into one table per research question.

Usage: python scripts/03_summarise.py results/raw/pilot_results.csv
Writes results/summary_<tag>/*.csv and prints the headline numbers.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

f = Path(sys.argv[1] if len(sys.argv) > 1 else "results/raw/pilot_results.csv")
df = pd.read_csv(f)
out = f.parent.parent / f"summary_{f.stem.replace('_results', '')}"
out.mkdir(parents=True, exist_ok=True)
fitted = df[df.model != "Oracle"]

# RQ0 accuracy -----------------------------------------------------------------
acc = (df[(df.explainer == "shap_interventional") & (df.truth == "interventional")]
       .groupby(["scenario", "model"])[["auc", "rga", "brier"]].mean().round(4))
acc.to_csv(out / "accuracy.csv")

# RQ1/RQ2 recovery of the true (interventional) drivers --------------------------
key = fitted[(fitted.truth == "interventional")]
rec = (key.groupby(["explainer", "model", "rho"])
       [["spearman", "recall_at_k", "null_mass", "local_rel_error", "reason_codes", "sign_agreement"]]
       .mean().round(3))
rec.to_csv(out / "recovery_interventional.csv")
rec_s = (key[key.explainer == "shap_interventional"].groupby(["scenario", "model"])
         [["spearman", "null_mass", "local_rel_error", "reason_codes"]].mean().round(3))
rec_s.to_csv(out / "recovery_by_scenario.csv")
rec_n = (key[key.explainer == "shap_interventional"].groupby(["n_train", "model"])
         [["spearman", "null_mass", "local_rel_error", "reason_codes"]].mean().round(3))
rec_n.to_csv(out / "recovery_by_n.csv")

# conditional key: proxies legitimately share credit
cond = (fitted[(fitted.truth == "conditional") & (fitted.explainer == "shap_conditional_gaussian")]
        .groupby(["model", "rho"])[["spearman", "null_mass", "local_rel_error"]].mean().round(3))
cond.to_csv(out / "recovery_conditional.csv")

# RQ3 explainer error: the oracle explained by the practitioner's conditional estimator
orc = (df[(df.model == "Oracle") & (df.explainer == "shap_conditional_gaussian") & (df.truth == "conditional")]
       .groupby("rho")[["spearman", "null_mass", "local_rel_error"]].mean().round(3))
orc.to_csv(out / "explainer_error_oracle.csv")

# RQ4 can truth-free measures pick the best-explained model? --------------------
cells = ["scenario", "rho", "n_train", "default_rate", "rep"]
s = key[key.explainer == "shap_interventional"][cells + ["model", "auc", "brier", "stability", "local_rel_error"]]
rows = []
for _, g in s.groupby(cells):
    best_true = g.loc[g.local_rel_error.idxmin(), "model"]
    rows.append(dict(by_auc=g.loc[g.auc.idxmax(), "model"] == best_true,
                     by_brier=g.loc[g.brier.idxmin(), "model"] == best_true,
                     by_stability=g.loc[g.stability.idxmax(), "model"] == best_true,
                     best_true=best_true))
pick = pd.DataFrame(rows)
pick_rate = pick[["by_auc", "by_brier", "by_stability"]].mean().round(3)
pick_rate.to_csv(out / "right_pick_rate.csv")
pick.best_true.value_counts().to_csv(out / "best_explained_model.csv")

# RGE vs truth: rank agreement of RGE importance with true importance
rge = (key[key.explainer == "rge_refit"].groupby(["model", "rho"])[["spearman", "null_mass"]].mean().round(3))
rge.to_csv(out / "rge_vs_truth.csv")

pd.set_option("display.width", 160)
print("== accuracy\n", acc.unstack("model")["auc"])
print("\n== interventional SHAP vs true drivers, by rho\n", rec.loc["shap_interventional"])
print("\n== by scenario\n", rec_s)
print("\n== conditional Gaussian SHAP vs conditional truth\n", cond)
print("\n== oracle through conditional Gaussian explainer (pure explainer error)\n", orc)
print("\n== right-pick rate for the best-explained model\n", pick_rate)
print(pick.best_true.value_counts())
print("\n== RGE vs truth\n", rge)
print("\nwrote", out)
