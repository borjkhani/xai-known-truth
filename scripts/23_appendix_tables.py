"""LaTeX for the appendix tables of the paper (v5): frontier shares, sensitivity to the noise level, Taiwan scores.

Reads results/summary_grid_v2/T31_frontier.csv, T31c_frontier_two_scores.csv, T32_taiwan_rg.csv, T32b_taiwan_frontier.csv
and T33_frontier_noise_sensitivity.csv; writes manuscript/appendix_tables.tex. Percentages are rounded from exact counts.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "results" / "summary_grid_v2"
EX = ["shap_interventional", "kernel_shap", "shapley_lorenz", "permutation_importance", "rge_refit",
      "shap_conditional_gaussian", "lime"]
NAME = {"shap_interventional": "Interventional SHAP", "kernel_shap": "KernelSHAP", "shapley_lorenz": "Shapley--Lorenz values",
        "permutation_importance": "Permutation importance", "rge_refit": "RGE", "shap_conditional_gaussian": "Conditional SHAP",
        "lime": "LIME"}
pc = lambda x: f"{100 * x:.0f}"


def shares(F, keys=()):
    g = F.groupby(list(keys) + ["explainer"])
    return pd.DataFrame({"eff": g.efficient.mean(), "first": g.rank_mean.apply(lambda r: (r == 1).mean())})


def main():
    A = shares(pd.read_csv(O / "T31_frontier.csv"))
    B = shares(pd.read_csv(O / "T31c_frontier_two_scores.csv"))
    T = shares(pd.read_csv(O / "T32b_taiwan_frontier.csv"), ["n_train"])
    out = [r"\begin{table}[!htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
           r"\caption{Efficient frontier: share of weightings (\%) at which each method is efficient (eff.) and has the highest"
           r" mean combined score (first). Simulated data: 540 model--portfolio cases; Taiwan data: 30 fits (three models, ten"
           r" training samples).}\label{tab:frontier}",
           r"\begin{tabular}{lcccccccc}\toprule",
           r" & \multicolumn{2}{c}{Simulated} & \multicolumn{2}{c}{Simulated} & \multicolumn{2}{c}{Taiwan, 12,000} & \multicolumn{2}{c}{Taiwan, 2,000}\\",
           r" & \multicolumn{2}{c}{3 scores} & \multicolumn{2}{c}{2 scores} & \multicolumn{2}{c}{2 scores} & \multicolumn{2}{c}{2 scores}\\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
           r"Method & eff. & first & eff. & first & eff. & first & eff. & first\\\midrule"]
    for e in EX:
        v = [A.loc[e], B.loc[e], T.loc[(12000, e)], T.loc[(2000, e)]]
        out.append(NAME[e] + " & " + " & ".join(f"{pc(x.eff)} & {pc(x['first'])}" for x in v) + r"\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip\footnotesize 3 scores: AURGA, AURGE and AURGR, 231 weightings;"
            r" 2 scores: AURGE and AURGR, 21 weightings.", r"\end{table}", ""]
    S = pd.read_csv(O / "T33_frontier_noise_sensitivity.csv")
    order = ["0.2-1 SD (v4.1)", "1 SD", "1-2 SD", "1-3 SD", "1-4 SD", "1-5 SD"]
    lab = {"0.2-1 SD (v4.1)": "0.2--1", "1 SD": "0--1", "1-2 SD": "0--2", "1-3 SD": "0--3", "1-4 SD": "0--4", "1-5 SD": "0--5"}
    out += [r"\begin{table}[!htbp]\centering\footnotesize\setlength{\tabcolsep}{2.2pt}",
            r"\caption{Sensitivity of the frontier to the noise level used for robustness: share of weightings (\%) at which each"
            r" method is efficient, by the range of the noise (in standard deviations) over which AURGR is computed. The last"
            r" row gives the spread of the methods' mean AURGR (maximum minus minimum). 0.2--1: noise of 0.2, 0.4, \dots, 1"
            r" standard deviation; 0--$k$: noise of 1, \dots, $k$ standard deviations; the main analysis uses 0--5.}\label{tab:noise}",
            r"\begin{tabular}{l" + "c" * 6 + "c" * 6 + r"}\toprule",
            r" & \multicolumn{6}{c}{Simulated, 3 scores} & \multicolumn{6}{c}{Taiwan, 12,000 clients, 2 scores}\\",
            r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
            "Noise range & " + " & ".join(lab[o] for o in order) + " & " + " & ".join(lab[o] for o in order) + r"\\\midrule"]
    s3 = S[(S.data == "simulated") & (S.scores == "AURGA+AURGE+AURGR")].set_index("noise").loc[order]
    tw = S[(S.data == "Taiwan 12000")].set_index("noise").loc[order]
    for e in EX:
        out.append(NAME[e] + " & " + " & ".join(pc(x) for x in s3[e]) + " & " + " & ".join(pc(x) for x in tw[e]) + r"\\")
    out.append(r"\midrule Spread of mean AURGR & " + " & ".join(f"{x:.3f}" for x in s3.AURGR_spread) + " & "
               + " & ".join(f"{x:.3f}" for x in tw.AURGR_spread) + r"\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    R = pd.read_csv(O / "T32_taiwan_rg.csv", header=[0, 1], index_col=[0, 1])
    out += [r"\begin{table}[!htbp]\centering\small",
            r"\caption{Explainability and robustness on the Taiwan credit-card data: mean (standard deviation) over 30 fits"
            r" (scorecard, GAM and gradient boosting; ten training samples).}\label{tab:taiwan}",
            r"\begin{tabular}{lcccc}\toprule",
            r" & \multicolumn{2}{c}{2,000 clients} & \multicolumn{2}{c}{12,000 clients}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            r"Method & AURGE & AURGR & AURGE & AURGR\\\midrule"]
    for e in EX:
        c = []
        for n in (2000, 12000):
            r = R.loc[(n, e)]
            c += [f"{r[('AURGE', 'mean')]:.3f} ({r[('AURGE', 'std')]:.3f})", f"{r[('AURGR', 'mean')]:.3f} ({r[('AURGR', 'std')]:.3f})"]
        out.append(NAME[e] + " & " + " & ".join(c) + r"\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (ROOT / "manuscript" / "appendix_tables.tex").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
