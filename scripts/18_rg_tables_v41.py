"""v4.1 tables: AURGA (from v4.0), explanation-based AURGE and AURGR with noise on continuous variables only.

Simple idea
-----------
Same tables and frontier as scripts/13_rg_tables.py, with the two scores that changed in v4.1 (Prof. Giudici, 22 Dec):
  * AURGE now compares explanations: RGE_k = 1 - RGA(full explanation, explanation without the method's first k
    variables);
  * AURGR uses noise of 0.2-1.0 SD on the continuous variables only.
Fidelity (AURGA) is reused from the v4.0 run; the v4.0 prediction-based AURGE is kept as a column (AURGE_pred) for the
check in the paper. The v4.0 tables are kept with the suffix _v40.

Inputs: results/raw/rg_metrics_results.csv (v4.0), results/raw/rg_v41_results.csv (lab PC),
results/real_taiwan/rg_taiwan_v41.csv. Outputs in results/summary_grid_v2/: T30_rg_cases.csv, T30_rg_scores.csv,
T30b_rg_by_model.csv, T31_frontier.csv, T31b_frontier_summary.csv, T31c_frontier_two_scores.csv, T32_taiwan_rg.csv,
T32b_taiwan_frontier.csv, T32c_taiwan_rg_by_model.csv.
"""
import importlib.util
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from xaitruth.rg_explain import aurge, aurgr, rga_explanation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "summary_grid_v2"
_s = importlib.util.spec_from_file_location("s13", ROOT / "scripts" / "13_rg_tables.py")
s13 = importlib.util.module_from_spec(_s); _s.loader.exec_module(s13)
PORT, EXPL, SCORES = s13.PORT, s13.EXPL, s13.SCORES
NAMES = ["T30_rg_cases.csv", "T30_rg_scores.csv", "T30b_rg_by_model.csv", "T31_frontier.csv", "T31b_frontier_summary.csv",
         "T31c_frontier_two_scores.csv", "T32_taiwan_rg.csv", "T32b_taiwan_frontier.csv", "T32c_taiwan_rg_by_model.csv"]


def cols(t, prefix):
    """All columns prefix_0, prefix_1, ... present in t (12 features in the simulation, 19 on the Taiwan data)."""
    c = [x for x in t.columns if re.fullmatch(prefix + r"_\d+", x)]
    return sorted(c, key=lambda x: int(x.rsplit("_", 1)[1]))


def new_scores(t, keys):
    """AURGE (explanation-based) and AURGR (continuous noise) per case from a v4.1 results table."""
    IMP, DEL = cols(t, "imp"), cols(t, "del")
    cl = t[t.kind == "clean"].set_index(keys + ["explainer"])[IMP]
    rows = []
    for key, g in t[t.kind == "noise"].groupby(keys + ["explainer"]):
        g = g.sort_values("alpha"); c = cl.loc[key].to_numpy(float)
        rgr = [rga_explanation(c, v) for v in g[IMP].to_numpy(float)]
        rows.append(dict(zip(keys + ["explainer"], key), AURGR=aurgr(list(g.alpha), rgr), **{f"RGR_{a}": v for a, v in zip(g.alpha, rgr)}))
    R = pd.DataFrame(rows)
    de = t[t.kind == "deletion_expl"].copy()
    de["AURGE"] = [aurge(c) for c in de[DEL].to_numpy(float)]
    K = len(DEL)
    for k in range(K):
        de[f"RGE_{k}"] = np.clip(2 * (1 - de[f"del_{k}"]), 0, 1)
    return R.merge(de[keys + ["explainer", "AURGE"] + [f"RGE_{k}" for k in range(K)]], on=keys + ["explainer"])


def main():
    for n in NAMES:                                           # keep the v4.0 tables once
        f, old = OUT / n, OUT / n.replace(".csv", "_v40.csv")
        if f.exists() and not old.exists():
            shutil.copy(f, old)
    d40 = pd.read_csv(ROOT / "results" / "raw" / "rg_metrics_results.csv")
    C40 = s13.simulated_cases(d40)
    A = C40[PORT + ["model", "explainer", "AURGA"] + [c for c in C40 if c.startswith("RGA_")]]
    P = C40[PORT + ["model", "explainer", "AURGE", "AURGE_truth_order"]].rename(columns={"AURGE": "AURGE_pred", "AURGE_truth_order": "AURGE_pred_truth_order"})
    d41 = pd.read_csv(ROOT / "results" / "raw" / "rg_v41_results.csv")
    keys = PORT + ["model"]
    N = new_scores(d41, keys)
    C = A.merge(N, on=keys + ["explainer"]).merge(P, on=keys + ["explainer"])
    assert C.groupby("explainer").size().eq(540).all(), C.groupby("explainer").size()
    C.to_csv(OUT / "T30_rg_cases.csv", index=False)
    T30 = C.groupby("explainer")[SCORES + ["AURGE_pred"]].agg(["mean", "std"]).round(3).loc[EXPL]
    T30.to_csv(OUT / "T30_rg_scores.csv")
    C.groupby(["model", "explainer"])[SCORES].mean().round(3).to_csv(OUT / "T30b_rg_by_model.csv")
    F3 = s13.frontier(C, SCORES, keys); F3.round(4).to_csv(OUT / "T31_frontier.csv", index=False)
    S3 = s13.summary(F3, SCORES); S3.to_csv(OUT / "T31b_frontier_summary.csv")
    F2 = s13.frontier(C, ["AURGE", "AURGR"], keys); F2.round(4).to_csv(OUT / "T31c_frontier_two_scores.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(T30, "\n")
    print("Spearman pooled:\n", C[SCORES].corr(method="spearman").round(2))
    print("Three scores:\n", S3[["efficient_share", "first_by_mean_share", "mean_rank"]], "\n")
    print("AURGE + AURGR:\n", s13.summary(F2, ["AURGE", "AURGR"])[["efficient_share", "first_by_mean_share", "mean_rank"]])

    tw = ROOT / "results" / "real_taiwan" / "rg_taiwan_v41.csv"
    if tw.exists():
        t = pd.read_csv(tw)
        T = new_scores(t, ["n_train", "rep", "model"])
        T.groupby(["n_train", "explainer"])[["AURGE", "AURGR"]].agg(["mean", "std"]).round(3).to_csv(OUT / "T32_taiwan_rg.csv")
        T.groupby(["n_train", "model", "explainer"])[["AURGE", "AURGR"]].mean().round(3).to_csv(OUT / "T32c_taiwan_rg_by_model.csv")
        Ft = pd.concat([s13.frontier(g, ["AURGE", "AURGR"], ["rep", "model"]).assign(n_train=n) for n, g in T.groupby("n_train")])
        Ft.round(4).to_csv(OUT / "T32b_taiwan_frontier.csv", index=False)
        print("\nTaiwan:\n", T.groupby(["n_train", "explainer"])[["AURGE", "AURGR"]].mean().round(3))
        for n, g in Ft.groupby("n_train"):
            print(f"\nTaiwan frontier, n = {n}:\n", s13.summary(g, ["AURGE", "AURGR"])[["efficient_share", "first_by_mean_share", "mean_rank"]])


if __name__ == "__main__":
    main()
