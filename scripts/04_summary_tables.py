"""Every summary table and number quoted in the manuscript, from the merged grid results.

Simple idea
-----------
One script turns the raw results (one row per portfolio, model, explainer and
answer key) into the small tables the paper quotes, so anyone can check a number.

Scientific description
----------------------
Input : results/raw/grid_v2_results.csv (revision run, 6 models; default) or grid_results.csv (first run)
Output: results/summary_grid/T*.csv
  T1/T2   accuracy by scenario / training size (mean and t 95% CI half-width)
  T3-T5   recovery by training size / scenario / default rate (interventional SHAP)
  T6      proxy share of importance (interventional SHAP), T7 deserved proxy share (conditional key)
  T8      conditional explainer error: true model vs fitted models
  T9      right-pick rates of AUC, Brier, stability and the always-GBM rule, for four fidelity definitions
  T10     Spearman of truth-free measures with fidelity: across, within portfolio, design held fixed
  T11     global methods vs interventional truth
  T12     explanation error by number of training defaults
  T13     stratified (n x default rate) correlations, all models and scorecard + GBM only
  T14     variance of explanation error explained by design vs truth-free measures (OLS R^2)

Usage: python scripts/04_summary_tables.py [results/raw/grid_results.csv]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "raw" / "grid_v2_results.csv"
out = ROOT / "results" / ("summary_grid_v2" if "v2" in src.name else "summary_grid")
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(src)
CELLS = ["scenario", "rho", "n_train", "default_rate", "rep"]
DESIGN = ["scenario", "rho", "n_train", "default_rate"]
PROXY = [8, 9, 10]
imp = [f"imp_{j}" for j in range(12)]
tim = [f"true_imp_{j}" for j in range(12)]

fit = df[df.model != "Oracle"]
orc = df[df.model == "Oracle"]
A = df[(df.explainer == "shap_interventional") & (df.truth == "interventional")]
K = fit[fit.truth == "interventional"]
S = K[K.explainer == "shap_interventional"].copy()


def half_ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def tab(d, by, cols):
    g = d.groupby(by)
    res = {}
    for c in cols:
        res[c] = g[c].mean()
        res[c + "_ci95"] = g[c].apply(half_ci)
    return pd.DataFrame(res).round(4)


def pshare(d, cols):
    return d[[cols[j] for j in PROXY]].sum(axis=1) / d[cols].sum(axis=1)


tab(A, ["scenario", "model"], ["auc", "brier"]).to_csv(out / "T1_accuracy_by_scenario.csv")
tab(A, ["n_train", "model"], ["auc", "brier"]).to_csv(out / "T2_accuracy_by_n.csv")
rec = ["spearman", "recall_at_k", "null_mass", "local_rel_error", "reason_codes", "sign_agreement"]
tab(S, ["n_train", "model"], rec).to_csv(out / "T3_recovery_by_n.csv")
tab(S, ["scenario", "model"], ["spearman", "local_rel_error", "reason_codes"]).to_csv(out / "T4_recovery_by_scenario.csv")
tab(S, ["default_rate", "model"], ["spearman", "local_rel_error", "reason_codes"]).to_csv(out / "T5_recovery_by_default_rate.csv")
S["proxy_share"] = pshare(S, imp)
S["noise_share"] = S["imp_11"] / S[imp].sum(axis=1)
S["spearman_drivers"] = [spearmanr(a, b).statistic for a, b in zip(S[imp[:8]].values, S[tim[:8]].values)]
tab(S, ["n_train", "rho", "model"], ["proxy_share", "noise_share", "spearman_drivers"]).to_csv(out / "T6_proxy_share_interventional.csv")
tc = orc[(orc.truth == "conditional") & (orc.explainer == "shap_interventional")]
tab(tc.assign(true_cond_proxy_share=pshare(tc, tim)), ["rho"], ["true_cond_proxy_share"]).to_csv(out / "T7_true_conditional_proxy_share.csv")
oc = orc[(orc.truth == "conditional") & (orc.explainer == "shap_conditional_gaussian")]
fc = fit[(fit.truth == "conditional") & (fit.explainer == "shap_conditional_gaussian")]
tab(pd.concat([oc.assign(model="True model"), fc]), ["rho", "model"],
    ["local_rel_error", "spearman", "reason_codes"]).to_csv(out / "T8_conditional_model_vs_explainer.csv")

# T9 right-pick rates for several fidelity definitions
fids = {"local_error": -S.local_rel_error, "rank_12": S.spearman, "rank_8_drivers": S.spearman_drivers,
        "reason_codes": S.reason_codes}
rows = []
for name, f in fids.items():
    T = S.assign(fid=f.values)
    picks = []
    for _, g in T.groupby(CELLS):
        best = g.loc[g.fid.idxmax(), "model"]
        picks.append(dict(auc=g.loc[g.auc.idxmax(), "model"] == best, brier=g.loc[g.brier.idxmin(), "model"] == best,
                          stability=g.loc[g.stability.idxmax(), "model"] == best, always_gbm=best == "GBM"))
    rows.append(dict(fidelity=name, **pd.DataFrame(picks).mean().round(3).to_dict()))
pd.DataFrame(rows).to_csv(out / "T9_right_pick_rates.csv", index=False)

# T10 correlations: across, within portfolio, design held fixed
S["err"] = S.local_rel_error
meas = [("auc", 1), ("brier", -1), ("stability", 1)]
Wp, Wd = S.copy(), S.copy()
for c in ["auc", "brier", "stability", "err"]:
    Wp[c] = Wp[c] - Wp.groupby(CELLS)[c].transform("mean")
    Wd[c] = Wd[c] - Wd.groupby(DESIGN + ["model"])[c].transform("mean")
pd.DataFrame([dict(measure=c, across=sg * spearmanr(S[c], -S.err).statistic,
                   within_portfolio=sg * spearmanr(Wp[c], -Wp.err).statistic,
                   design_fixed=sg * spearmanr(Wd[c], -Wd.err).statistic) for c, sg in meas]).round(3).to_csv(
    out / "T10_truthfree_vs_fidelity.csv", index=False)
tab(K, ["n_train", "explainer", "model"], ["spearman", "null_mass"]).to_csv(out / "T11_methods_global.csv")

# T12 error by number of training defaults
S["defaults"] = (S.n_train * S.default_rate).round().astype(int)
tab(S, ["defaults", "model"], ["err"]).to_csv(out / "T12_error_by_defaults.csv")


# T13 stratified correlations
def strat(d):
    res = []
    for (n, dr), g in d.groupby(["n_train", "default_rate"]):
        res.append(dict(n_train=n, default_rate=dr, **{c: sg * spearmanr(g[c], -g.err).statistic for c, sg in meas}))
    return pd.DataFrame(res).round(3)


pd.concat([strat(S).assign(models="all"), strat(S[S.model != "NeuralNet"]).assign(models="all but NN")]).to_csv(
    out / "T13_stratified_correlations.csv", index=False)

# T14 variance explained (OLS with dummies, numpy only)
S["log_defaults"] = np.log10(S.defaults)


def r2(X, y):
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return 1 - resid.var() / y.var()


D = pd.get_dummies(S[["model", "scenario"]], drop_first=True).astype(float)
inter = D.filter(like="model_").mul(S.log_defaults, axis=0).add_suffix("_x_logdef")
Xd = pd.concat([D, inter, S[["log_defaults", "rho"]]], axis=1).values
y = S.err.values
pd.DataFrame([dict(design_only=r2(Xd, y), design_plus_auc_stability=r2(np.column_stack([Xd, S.auc, S.stability]), y),
                   truthfree_only=r2(S[["auc", "stability", "brier"]].values, y))]).round(3).to_csv(
    out / "T14_variance_explained.csv", index=False)

# T16 reasons for decline, declined applicants only (revision run)
if "rc_declined_top3" in S.columns:
    rc = ["reason_codes", "rc_declined_top3", "rc_declined_top4", "rc_declined_first"]
    tab(S, ["model"], rc).to_csv(out / "T16_declined_reasons_by_model.csv")
    tab(S, ["n_train", "model"], rc).to_csv(out / "T16b_declined_reasons_by_n.csv")
    tab(S, ["default_rate", "model"], rc).to_csv(out / "T16c_declined_reasons_by_default_rate.csv")
# T17 head-to-head: share of portfolios where the higher-AUC (more stable) of two models is better explained
pairs = []
ms = sorted(S.model.unique())
for i, m1 in enumerate(ms):
    for m2 in ms[i + 1:]:
        P2 = S[S.model.isin([m1, m2])].pivot_table(index=CELLS, columns="model", values=["auc", "err", "stability"])
        d_auc = P2["auc"][m1] - P2["auc"][m2]; d_err = P2["err"][m1] - P2["err"][m2]; d_st = P2["stability"][m1] - P2["stability"][m2]
        pairs.append(dict(model_a=m1, model_b=m2, auc_agrees=float((np.sign(d_auc) == -np.sign(d_err)).mean()),
                          stability_agrees=float((np.sign(d_st) == -np.sign(d_err)).mean()),
                          a_better_explained=float((d_err < 0).mean())))
pd.DataFrame(pairs).round(3).to_csv(out / "T17_head_to_head.csv", index=False)
tab(S, ["model"], ["auc", "brier", "err", "spearman", "reason_codes", "stability", "sign_agreement", "recall_at_k"]).to_csv(
    out / "T18_overall_by_model.csv")
print("wrote", sorted(p.name for p in out.glob("T*.csv")))
