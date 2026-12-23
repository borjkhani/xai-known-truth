"""v4.2 tables: robustness (AURGR) with noise of 1-5 SD on the continuous variables; AURGA (v4.0) and AURGE (v4.1) kept.

Simple idea
-----------
Prof. Giudici (23 Dec) asked for stronger noise, in multiples of the standard deviation, until the explanation methods
differ. scripts/19_rg_noise.py (simulation, lab PC) and scripts/20_real_rg_noise.py (Taiwan) recomputed the clean and
noisy explanations at 1, 2, 3, 4 and 5 SD. This script replaces AURGR and the RGR_alpha columns in the v4.1 tables and
recomputes the frontier. The v4.1 tables are kept once with the suffix _v41.

Inputs: results/summary_grid_v2/T30_rg_cases.csv (v4.1; or its _v41 copy), results/raw/rg_v42_results.csv,
results/real_taiwan/rg_taiwan_v41.csv (AURGE) and rg_taiwan_v42.csv (AURGR).
"""
import importlib.util
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "summary_grid_v2"
_s = importlib.util.spec_from_file_location("s18", ROOT / "scripts" / "18_rg_tables_v41.py")
s18 = importlib.util.module_from_spec(_s); _s.loader.exec_module(s18)
s13 = s18.s13
PORT, EXPL, SCORES, NAMES = s13.PORT, s13.EXPL, s13.SCORES, s18.NAMES


def robustness(t, keys):
    """AURGR and RGR_alpha per case from a table of clean and noisy explanations."""
    IMP = s18.cols(t, "imp")
    cl = t[t.kind == "clean"].set_index(keys + ["explainer"])[IMP]
    rows = []
    for key, g in t[t.kind == "noise"].groupby(keys + ["explainer"]):
        g = g.sort_values("alpha"); c = cl.loc[key].to_numpy(float)
        rgr = [s18.rga_explanation(c, v) for v in g[IMP].to_numpy(float)]
        rows.append(dict(zip(keys + ["explainer"], key), AURGR=s18.aurgr(list(g.alpha), rgr),
                         **{f"RGR_{a:g}": v for a, v in zip(g.alpha, rgr)}))
    return pd.DataFrame(rows)


def main():
    for n in NAMES:
        f, old = OUT / n, OUT / n.replace(".csv", "_v41.csv")
        if f.exists() and not old.exists():
            shutil.copy(f, old)
    keys = PORT + ["model"]
    C41 = pd.read_csv(OUT / "T30_rg_cases_v41.csv")
    C41 = C41.drop(columns=["AURGR"] + [c for c in C41 if c.startswith("RGR_")])
    Rn = robustness(pd.read_csv(ROOT / "results" / "raw" / "rg_v42_results.csv"), keys)
    C = C41.merge(Rn, on=keys + ["explainer"])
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
    print("RGR by alpha:\n", C.groupby("explainer")[[f"RGR_{a}" for a in [1, 2, 3, 4, 5]]].mean().round(3).loc[EXPL])
    print("RGR by model:\n", C.groupby("model")[[f"RGR_{a}" for a in [1, 2, 3, 4, 5]]].mean().round(3))
    print("Spearman pooled:\n", C[SCORES].corr(method="spearman").round(2))
    W = C.copy(); W[SCORES] = W.groupby(keys)[SCORES].rank()
    print("Spearman within case (ranks):\n", W[SCORES].corr(method="spearman").round(2))
    print("Three scores:\n", S3[["efficient_share", "first_by_mean_share", "mean_rank"]], "\n")
    print("AURGE + AURGR:\n", s13.summary(F2, ["AURGE", "AURGR"])[["efficient_share", "first_by_mean_share", "mean_rank"]])

    tk = ["n_train", "rep", "model"]
    E = s18.new_scores(pd.read_csv(ROOT / "results" / "real_taiwan" / "rg_taiwan_v41.csv"), tk)
    E = E.drop(columns=["AURGR"] + [c for c in E if c.startswith("RGR_")])
    T = E.merge(robustness(pd.read_csv(ROOT / "results" / "real_taiwan" / "rg_taiwan_v42.csv"), tk), on=tk + ["explainer"])
    assert len(T) == len(E), (len(T), len(E))
    T.groupby(["n_train", "explainer"])[["AURGE", "AURGR"]].agg(["mean", "std"]).round(3).to_csv(OUT / "T32_taiwan_rg.csv")
    T.groupby(["n_train", "model", "explainer"])[["AURGE", "AURGR"]].mean().round(3).to_csv(OUT / "T32c_taiwan_rg_by_model.csv")
    Ft = pd.concat([s13.frontier(g, ["AURGE", "AURGR"], ["rep", "model"]).assign(n_train=n) for n, g in T.groupby("n_train")])
    Ft.round(4).to_csv(OUT / "T32b_taiwan_frontier.csv", index=False)
    print("\nTaiwan:\n", T.groupby(["n_train", "explainer"])[["AURGE", "AURGR"]].mean().round(3))
    for n, g in Ft.groupby("n_train"):
        print(f"\nTaiwan frontier, n = {n}:\n", s13.summary(g, ["AURGE", "AURGR"])[["efficient_share", "first_by_mean_share", "mean_rank"]])


if __name__ == "__main__":
    main()
