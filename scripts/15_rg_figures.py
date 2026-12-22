"""v4.0 figures: rank graduation curves (fig_rg_curves.png) and the mean-SD frontier (fig_frontier.png).

Reads results/raw/rg_metrics_results.csv and the tables written by scripts/13_rg_tables.py; writes both figures to
figures/. Points are means over the 540 model-portfolio cases with t 95% confidence intervals.
Usage: python scripts/15_rg_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"; O = R / "summary_grid_v2"; FIG = ROOT / "figures"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "pdf.fonttype": 42})
GREY = "#6B6B6B"
EX = ["shap_conditional_gaussian", "shap_interventional", "kernel_shap", "lime", "shapley_lorenz", "permutation_importance", "rge_refit"]
EL = {"shap_interventional": "Interventional SHAP", "shap_conditional_gaussian": "Conditional SHAP", "kernel_shap": "KernelSHAP", "lime": "LIME",
      "permutation_importance": "Permutation imp.", "shapley_lorenz": "Shapley–Lorenz", "rge_refit": "RGE"}
EC = {"shap_interventional": "#3F345B", "shap_conditional_gaussian": "#B59BC8", "kernel_shap": "#6A5A8F", "lime": "#8FB79B",
      "permutation_importance": "#7FA4C8", "shapley_lorenz": "#D08AB6", "rge_refit": "#4E7A5C"}
EM = {"shap_interventional": "o", "shap_conditional_gaussian": "D", "kernel_shap": "P", "lime": "X", "permutation_importance": "s", "shapley_lorenz": "^", "rge_refit": "v"}


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def letter(ax, l, x=-0.2):
    ax.set_title(l, loc="left", fontsize=9, fontweight="bold", x=x, pad=3)


def legend(fig):
    fig.legend(handles=[Line2D([], [], color=EC[e], marker=EM[e], ms=4.5, lw=1.0, label=EL[e]) for e in EX],
               loc="outside upper center", ncol=4, frameon=False, fontsize=7, columnspacing=1.0, handlelength=1.6)


def rg_curves():
    C = pd.read_csv(O / "T30_rg_cases.csv")
    d = pd.read_csv(R / "raw" / "rg_metrics_results.csv")
    de = d[d.kind == "deletion"].copy()
    G = np.clip(2 * (1 - de[[f"del_{k}" for k in range(13)]].to_numpy(float)), 0, 1)
    for k in range(13):
        de[f"g_{k}"] = G[:, k]
    SZ = [100000, 50000, 20000, 10000, 5000]; AL = [0.1, 0.2, 0.3, 0.4, 0.5]; kk = np.arange(13)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), layout="constrained")
    a = ax[0]
    for k, ex in enumerate(EX):
        mm = [ci(C[C.explainer == ex][f"RGA_{s}"]) for s in SZ]
        a.errorbar(np.arange(5) + (k - 3) * 0.05, [m[0] for m in mm], yerr=[m[1] for m in mm], color=EC[ex], marker=EM[ex], ms=3.6, lw=1.0, capsize=1.2)
    a.set_xticks(range(5), ["100k", "50k", "20k", "10k", "5k"]); a.set_xlabel("Training borrowers (data removed →)"); a.set_ylabel("RGA with the truth"); letter(a, "a")
    b = ax[1]
    for ex in EX:
        b.plot(kk, de[de.explainer == ex][[f"g_{k}" for k in kk]].mean().to_numpy(), color=EC[ex], marker=EM[ex], ms=3.0, lw=1.0)
    b.plot(kk, de[de.explainer == "truth_interventional"][[f"g_{k}" for k in kk]].mean().to_numpy(), color="black", lw=1.0, ls="--")
    b.set_xlabel("Variables removed (k)"); b.set_ylabel("Prediction change, RGE$_k$"); b.set_xticks([0, 3, 6, 9, 12])
    b.text(0.97, 0.04, "dashed: true order", transform=b.transAxes, ha="right", fontsize=7, color=GREY); letter(b, "b")
    c = ax[2]
    for k, ex in enumerate(EX):
        mm = [(1.0, 0.0)] + [ci(C[C.explainer == ex][f"RGR_{al}"]) for al in AL]
        c.errorbar(np.array([0] + AL) + (k - 3) * 0.006, [m[0] for m in mm], yerr=[m[1] for m in mm], color=EC[ex], marker=EM[ex], ms=3.6, lw=1.0, capsize=1.2)
    c.set_xlabel("Noise (× variable SD)"); c.set_ylabel("RGA clean vs noisy, RGR")
    c.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5], ["0", ".1", ".2", ".3", ".4", ".5"]); letter(c, "c")
    legend(fig); fig.savefig(FIG / "fig_rg_curves.png"); plt.close(fig)


def pareto(g):
    g = g.sort_values(["sd", "mean"], ascending=[True, False]); keep, best = [], -np.inf
    for _, r in g.iterrows():
        if r["mean"] > best:
            keep.append(r); best = r["mean"]
    return pd.DataFrame(keep)


def frontier():
    F3 = pd.read_csv(O / "T31_frontier.csv"); F2 = pd.read_csv(O / "T31c_frontier_two_scores.csv")
    FT = pd.read_csv(O / "T32b_taiwan_frontier.csv"); FT12 = FT[FT.n_train == 12000]
    SETS = [("Simulated, 3 scores", F3), ("Simulated, AURGE + AURGR", F2), ("Taiwan 12k, AURGE + AURGR", FT12)]
    eff = pd.DataFrame({lab: f.groupby("explainer").efficient.mean() for lab, f in SETS}).loc[EX]
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.9), layout="constrained")
    a = ax[0, 0]
    for ex in EX:
        p = pareto(F3[F3.explainer == ex]); a.plot(p.sd, p["mean"], color=EC[ex], lw=1.1, marker=EM[ex], ms=2.6, markevery=max(1, len(p) // 6))
    a.set_xlabel("Risk: SD of combined score"); a.set_ylabel("Return: mean combined score")
    a.set_title("Simulated, AURGA + AURGE + AURGR\nefficient weightings per explainer", fontsize=7, loc="left", x=0.0); letter(a, "a", x=-0.18)
    for axx, (lab, f) in zip([ax[0, 1], ax[1, 0]], SETS[1:]):
        for ex in EX:
            g = f[f.explainer == ex].sort_values("w_AURGE")
            axx.plot(g.sd, g["mean"], color=EC[ex], lw=1.0)
            axx.plot(g.sd.iloc[-1], g["mean"].iloc[-1], marker=EM[ex], color=EC[ex], ms=4.5, ls="none")
            axx.plot(g.sd.iloc[0], g["mean"].iloc[0], marker=EM[ex], mfc="white", mec=EC[ex], ms=4.5, ls="none")
        axx.set_xlabel("Risk: SD of combined score"); axx.set_ylabel("Return: mean combined score")
        axx.set_title(lab + "\nopen end: AURGR only; filled end: AURGE only", fontsize=7, loc="left", x=0.0)
    letter(ax[0, 1], "b", x=-0.18); letter(ax[1, 0], "c", x=-0.18)
    d = ax[1, 1]; y = np.arange(len(EX)); hw = 0.26
    hatch = [None, "////", ".."]; fc = ["#3F345B", "#B59BC8", "#8FB79B"]
    for i, (lab, _) in enumerate(SETS):
        v = eff[lab].values
        d.barh(y + (i - 1) * hw, np.where(v == 0, 0.006, v), height=hw, color=fc[i], hatch=hatch[i], edgecolor="white", lw=0.3, label=lab)
    for yy, ex in zip(y, EX):
        if (eff.loc[ex] == 0).all():
            d.text(0.03, yy, "0 in all three", va="center", fontsize=7, color=GREY)
    d.set_yticks(y, [EL[e] for e in EX]); d.set_ylim(len(EX) - 0.4, -0.6); d.set_xlim(0, 1)
    d.set_xlabel("Share of weightings where efficient"); d.legend(loc="lower right", frameon=False, fontsize=7, handlelength=1.2); letter(d, "d", x=-0.5)
    legend(fig); fig.savefig(FIG / "fig_frontier.png"); plt.close(fig)


if __name__ == "__main__":
    rg_curves(); frontier(); print("figures written to", FIG)
