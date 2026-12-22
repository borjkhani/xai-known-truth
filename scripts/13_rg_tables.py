"""v4.0 tables: rank-graduation scores of the seven explainers and the mean-SD (Markowitz) frontier of their combination.

Simple idea
-----------
Each explainer gets three scores per model and portfolio: fidelity to the truth as training data shrink (AURGA),
how much the predictions move when its top variables are removed (AURGE) and how stable its explanation is under
input noise (AURGR). A weighting of the three gives one combined score per case. Over the 540 cases (90 portfolios x
6 models), its mean is the "return" and its standard deviation the "risk", as in Markowitz's portfolio theory. A method
is efficient for a weighting when no other method has both a higher mean and a lower SD.

Scientific version
------------------
* AURGA: RGA(Y = true global importance, Y-hat = estimated) at n = 100k, 50k, 20k, 10k, 5k; area over the share of
  data removed (0 to 0.95), normalised by its range. Truth: conditional SHAP for conditional SHAP; interventional SHAP on
  the same 100 borrowers for KernelSHAP and LIME; interventional SHAP on 300 borrowers for the others (as in v3).
* AURGE: area under 2(1 - RGA(y-hat_full, y-hat_masked k)), k = 0..12, at n = 20k; the true interventional order gives
  the reference value per case.
* AURGR: RGR(alpha) = RGA(clean importance, importance on noisy inputs), alpha = 0, 0.1..0.5 SD, area normalised.
* Weights on the simplex with step 0.05 (231 weightings, 21 for two scores).

Outputs (results/summary_grid_v2/): T30_rg_scores.csv (mean, SD per explainer), T30b_rg_by_model.csv,
T30_rg_cases.csv (every case), T31_frontier.csv (per weighting and explainer: mean, SD, efficient, rank),
T31b_frontier_summary.csv, T31c_frontier_two_scores.csv (AURGE + AURGR, simulated), T32_taiwan_rg.csv,
T32b_taiwan_frontier.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from xaitruth.rg_explain import aurga, aurge, aurgr, rga_explanation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "summary_grid_v2"
IMP = [f"imp_{j}" for j in range(12)]
DEL = [f"del_{k}" for k in range(13)]
PORT = ["scenario", "rho", "default_rate", "rep"]
EXPL = ["shap_interventional", "shap_conditional_gaussian", "kernel_shap", "lime", "shapley_lorenz",
        "permutation_importance", "rge_refit"]
ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5]
SCORES = ["AURGA", "AURGE", "AURGR"]


def truth_key(ex):
    return "conditional" if ex == "shap_conditional_gaussian" else "interventional_sub" if ex in ("kernel_shap", "lime") else "interventional"


def simulated_cases(d):
    truth = d[d.model == "truth"].set_index(PORT + ["n_train", "explainer"])[IMP]
    clean = d[(d.model != "truth") & (d.kind == "clean")]
    rows = []
    for key, g in clean.groupby(PORT + ["model", "explainer"]):
        p = dict(zip(PORT, key[:4]))
        ex = key[5]
        sizes, vals = [], []
        for _, r in g.iterrows():
            t = truth.loc[tuple(p[c] for c in PORT) + (r.n_train, truth_key(ex))].to_numpy()
            sizes.append(r.n_train); vals.append(rga_explanation(t, r[IMP].to_numpy(float)))
        rows.append(dict(p, model=key[4], explainer=ex, AURGA=aurga(sizes, vals, n_max=100000),
                         **{f"RGA_{int(s)}": v for s, v in zip(sizes, vals)}))
    A = pd.DataFrame(rows)
    ref = d[d.n_train == 20000]
    cl = ref[ref.kind == "clean"].set_index(PORT + ["model", "explainer"])[IMP]
    nz = ref[ref.kind == "noise"]
    rows = []
    for key, g in nz.groupby(PORT + ["model", "explainer"]):
        c = cl.loc[key].to_numpy(float)
        g = g.sort_values("alpha")
        rgr = [rga_explanation(c, v) for v in g[IMP].to_numpy(float)]
        rows.append(dict(zip(PORT + ["model", "explainer"], key), AURGR=aurgr(list(g.alpha), rgr),
                         **{f"RGR_{a}": v for a, v in zip(g.alpha, rgr)}))
    R = pd.DataFrame(rows)
    de = ref[ref.kind == "deletion"].copy()
    de["AURGE"] = [aurge(c) for c in de[DEL].to_numpy(float)]
    E = de[PORT + ["model", "explainer", "AURGE"]]
    Et = E[E.explainer == "truth_interventional"].drop(columns="explainer").rename(columns={"AURGE": "AURGE_truth_order"})
    E = E[E.explainer != "truth_interventional"]
    C = A.merge(E, on=PORT + ["model", "explainer"]).merge(R, on=PORT + ["model", "explainer"]).merge(Et, on=PORT + ["model"])
    return C


def simplex(k, step=0.05):
    m = int(round(1 / step))
    if k == 2:
        return [(i / m, 1 - i / m) for i in range(m + 1)]
    return [(i / m, j / m, (m - i - j) / m) for i in range(m + 1) for j in range(m + 1 - i)]


def frontier(C, cols, case_keys):
    """Mean and SD of the combined score over cases for every weighting and explainer, and which are efficient."""
    rows = []
    M = {ex: g.sort_values(case_keys)[cols].to_numpy(float) for ex, g in C.groupby("explainer")}
    for w in simplex(len(cols)):
        w_ = np.array(w)
        stats = {ex: (float((M[ex] @ w_).mean()), float((M[ex] @ w_).std(ddof=1))) for ex in M}
        for ex, (mu, sd) in stats.items():
            dominated = any((m2 >= mu and s2 <= sd) and (m2 > mu or s2 < sd) for e2, (m2, s2) in stats.items() if e2 != ex)
            rows.append(dict(**{f"w_{c}": wi for c, wi in zip(cols, w)}, explainer=ex, mean=mu, sd=sd, efficient=not dominated))
    F = pd.DataFrame(rows)
    wc = [f"w_{c}" for c in cols]
    F["rank_mean"] = F.groupby(wc)["mean"].rank(ascending=False, method="min").astype(int)
    return F


def summary(F, cols):
    wc = [f"w_{c}" for c in cols]
    n_w = F[wc].drop_duplicates().shape[0]
    S = F.groupby("explainer").agg(efficient_share=("efficient", "mean"), first_by_mean_share=("rank_mean", lambda r: (r == 1).mean()),
                                   mean_rank=("rank_mean", "mean"), mean_min=("mean", "min"), mean_max=("mean", "max"),
                                   sd_min=("sd", "min"), sd_max=("sd", "max")).round(3)
    S["n_weightings"] = n_w
    return S.sort_values("mean_rank")


def main():
    d = pd.read_csv(ROOT / "results" / "raw" / "rg_metrics_results.csv")
    C = simulated_cases(d)
    keys = PORT + ["model"]
    assert C.groupby("explainer").size().eq(540).all(), C.groupby("explainer").size()
    C.to_csv(OUT / "T30_rg_cases.csv", index=False)
    C["AURGE_rel"] = C.AURGE / C.AURGE_truth_order
    T30 = C.groupby("explainer")[SCORES + ["AURGE_rel"]].agg(["mean", "std"]).round(3).loc[EXPL]
    T30.to_csv(OUT / "T30_rg_scores.csv")
    C.groupby(["model", "explainer"])[SCORES].mean().round(3).to_csv(OUT / "T30b_rg_by_model.csv")
    F3 = frontier(C, SCORES, keys)
    F3.round(4).to_csv(OUT / "T31_frontier.csv", index=False)
    S3 = summary(F3, SCORES); S3.to_csv(OUT / "T31b_frontier_summary.csv")
    F2 = frontier(C, ["AURGE", "AURGR"], keys)
    F2.round(4).to_csv(OUT / "T31c_frontier_two_scores.csv", index=False)
    print(T30, "\n"); print(C.groupby("model")[["AURGE_truth_order"]].mean().round(3).T, "\n")
    print("Criteria correlations (pooled):\n", C[SCORES].corr(method="spearman").round(2), "\n")
    print("Three scores:\n", S3, "\n"); print("AURGE + AURGR (simulated):\n", summary(F2, ["AURGE", "AURGR"]), "\n")
    eq = F3[(F3.w_AURGA.round(2) == 0.35) & (F3.w_AURGE.round(2) == 0.35)]       # nearest to equal weights on the grid
    print("Near-equal weights (0.35, 0.35, 0.30):\n", eq.sort_values("rank_mean")[["explainer", "mean", "sd", "efficient"]].round(3))

    tw = ROOT / "results" / "real_taiwan" / "rg_taiwan.csv"
    if tw.exists():
        t = pd.read_csv(tw)
        IMPt = sorted([c for c in t.columns if c.startswith("imp_")], key=lambda x: int(x[4:]))     # 19 features
        DELt = sorted([c for c in t.columns if c.startswith("del_")], key=lambda x: int(x[4:]))
        cl = t[t.kind == "clean"].set_index(["n_train", "rep", "model", "explainer"])[IMPt]
        rows = []
        for key, g in t[t.kind == "noise"].groupby(["n_train", "rep", "model", "explainer"]):
            g = g.sort_values("alpha")
            c = cl.loc[key].to_numpy(float)
            rows.append(dict(zip(["n_train", "rep", "model", "explainer"], key),
                             AURGR=aurgr(list(g.alpha), [rga_explanation(c, v) for v in g[IMPt].to_numpy(float)])))
        R = pd.DataFrame(rows)
        de = t[t.kind == "deletion"].copy(); de["AURGE"] = [aurge(c) for c in de[DELt].to_numpy(float)]
        T = R.merge(de[["n_train", "rep", "model", "explainer", "AURGE"]], on=["n_train", "rep", "model", "explainer"])
        T32 = T.groupby(["n_train", "explainer"])[["AURGE", "AURGR"]].agg(["mean", "std"]).round(3)
        T32.to_csv(OUT / "T32_taiwan_rg.csv")
        T.groupby(["n_train", "model", "explainer"])[["AURGE", "AURGR"]].mean().round(3).to_csv(OUT / "T32c_taiwan_rg_by_model.csv")
        Ft = pd.concat([frontier(g, ["AURGE", "AURGR"], ["rep", "model"]).assign(n_train=n) for n, g in T.groupby("n_train")])
        Ft.round(4).to_csv(OUT / "T32b_taiwan_frontier.csv", index=False)
        print("\nTaiwan:\n", T32)
        for n, g in Ft.groupby("n_train"):
            print(f"\nTaiwan frontier, n = {n}:\n", summary(g, ["AURGE", "AURGR"]))


if __name__ == "__main__":
    main()
