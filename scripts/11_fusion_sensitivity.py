"""Sensitivity of the combined score to the fusion rule (T29), its significance (T29c), and the validator R^2
recomputed without the three-refit robustness check (T21b).

Simple idea: the combined score is a plain mean of three criteria. Does the ranking change if we fuse the criteria
another way (geometric mean, minimum, z-scores, leaving one criterion out, any weights), and are neighbouring
explainers really different? And because the old three-refit robustness check had leaky refits for boosting and the
network, how much of the explanation error do the remaining truth-free measures (AUC, Brier score) explain?
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "summary_grid_v2"
C = pd.read_csv(ROOT / "results" / "raw" / "combined_per_portfolio.csv")
G = ["scenario", "rho", "default_rate", "rep", "model"]
crit = ["fidelity", "robustness", "concentration"]


def by_ex(s):
    return s.groupby(C.explainer).mean()


rules = {"mean (main)": C.combined,
         "geometric mean": np.exp(np.log(C[crit].clip(1e-6)).mean(axis=1)),
         "minimum": C[crit].min(axis=1)}
Z = C.copy()
for c in crit:
    Z[c] = (C[c] - C.groupby(G)[c].transform("mean")) / C.groupby(G)[c].transform("std").replace(0, np.nan)
rules["within-cell z-score mean"] = Z[crit].mean(axis=1)
rules["global z-score mean"] = C[crit].apply(lambda x: (x - x.mean()) / x.std()).mean(axis=1)
for c in crit:
    rules[f"mean without {c}"] = C[[x for x in crit if x != c]].mean(axis=1)
rules["mean rank of the criteria (negated)"] = -C.mean_rank
T = pd.DataFrame({k: by_ex(v) for k, v in rules.items()})
R = T.rank(ascending=False).astype(int)
pd.concat({"value": T.round(3), "rank": R}, axis=1).to_csv(OUT / "T29_fusion_sensitivity.csv")

agg = C.groupby("explainer")[crit].mean()
W = [w for w in itertools.product(np.arange(0, 1.0001, 0.05), repeat=3) if abs(sum(w) - 1) < 1e-9]
cnt = pd.DataFrame(0.0, index=agg.index, columns=["first", "top3", "last"])
for w in W:
    o = agg.index[np.argsort(-(agg.values @ np.array(w)))]
    cnt.loc[o[0], "first"] += 1; cnt.loc[o[-1], "last"] += 1; cnt.loc[o[:3], "top3"] += 1
(cnt / len(W)).round(3).assign(n_weightings=len(W)).to_csv(OUT / "T29b_weight_sweep.csv")

P = C.pivot_table(index=G, columns="explainer", values="combined")
fr = stats.friedmanchisquare(*[P[e] for e in P.columns])
k, N = P.shape[1], P.shape[0]
cd = 2.949 * np.sqrt(k * (k + 1) / (6 * N))           # Nemenyi critical difference, alpha 0.05, k = 7 (Demsar 2006)
ranks = P.rank(axis=1, ascending=False).mean().sort_values()
rows = [dict(explainer=e, mean_rank_of_combined=round(r, 3)) for e, r in ranks.items()]
order = by_ex(C.combined).sort_values(ascending=False).index
pairs = []
for a, b in zip(order[:-1], order[1:]):
    d = P[a] - P[b]; h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    pairs.append(dict(pair=f"{a} - {b}", mean_diff=round(d.mean(), 4), ci95_half=round(h, 4),
                      rank_diff=round(ranks[b] - ranks[a], 3), significant_nemenyi=bool(ranks[b] - ranks[a] > cd)))
pd.DataFrame(rows).assign(friedman_chi2=round(fr.statistic, 1), friedman_p=fr.pvalue, nemenyi_cd=round(cd, 3),
                          n_cells=N).to_csv(OUT / "T29c_friedman_nemenyi.csv", index=False)
pd.DataFrame(pairs).to_csv(OUT / "T29d_neighbour_differences.csv", index=False)
wc = C.groupby(G).apply(lambda g: g[crit].corr(method="spearman")).groupby(level=-1).mean()
pd.concat({"pooled": C[crit].corr(method="spearman"), "within model-portfolio": wc}, axis=1).round(2).to_csv(
    OUT / "T29e_criteria_correlations.csv")

# validator R^2 without the three-refit robustness check (its boosting and network refits were leaky)
df = pd.read_csv(ROOT / "results" / "raw" / "grid_v2_results.csv.gz")
S = df[(df.model != "Oracle") & (df.truth == "interventional") & (df.explainer == "shap_interventional")].copy()
S["logdef"] = np.log10((S.n_train * S.default_rate).round()); y = S.local_rel_error.values


def r2(X):
    X = np.column_stack([np.ones(len(y)), X]); b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return 1 - (y - X @ b).var() / y.var()


M = pd.get_dummies(S.model, drop_first=True).astype(float)
base = np.column_stack([M, S.logdef, M.mul(S.logdef, axis=0)])
full = np.column_stack([base, pd.get_dummies(S.scenario, drop_first=True).astype(float),
                        pd.get_dummies(S.rho.astype(str), drop_first=True).astype(float)])
pd.DataFrame([("AUC and Brier score only", r2(S[["auc", "brier"]].values)),
              ("model x log10 defaults", r2(base)),
              ("model x log10 defaults + AUC, Brier", r2(np.column_stack([base, S.auc, S.brier]))),
              ("full design (+ scenario, rho)", r2(full)),
              ("full design + AUC, Brier", r2(np.column_stack([full, S.auc, S.brier]))),
              ("for comparison, v2.0: AUC, Brier, three-refit check", r2(S[["auc", "brier", "stability"]].values))],
             columns=["model", "r2"]).round(3).to_csv(OUT / "T21b_validator_r2_auc_brier.csv", index=False)
print(R.to_string()); print(cnt / len(W)); print(pd.DataFrame(pairs)); print("Friedman", fr, "CD", cd)
