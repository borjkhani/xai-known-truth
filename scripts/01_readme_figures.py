"""Figures 1-2 of the README: concept flowchart and the answer key.

Run from the repo root:  python scripts/01_readme_figures.py
Writes docs/figures/pipeline.png and docs/figures/true_dgp.png (about 2 minutes,
mostly the conditional Shapley values).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

from xaitruth import TrueModel, correlation_matrix, conditional_shap, global_importance, interventional_shap
from xaitruth.dgp import _marginals

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
PAL = dict(bg="#DDE6F3", steel="#7FA4C8", lav="#B59BC8", pink="#D08AB6", sage="#8FB79B",
           purple="#6A5A8F", indigo="#3F345B")
SHORT = ["income", "DTI", "util.", "delinq.", "cr. age", "LTV", "inq.", "tenure",
         "savings*", "n acc.*", "card bal.*", "noise*"]
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})


def letter(ax, s, dx=-0.18, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.set_xlim(-0.015, 1.015); ax.set_ylim(0, 1); ax.axis("off")
    W = H = 0.215
    X = [0.0, 0.262, 0.524, 0.785]
    boxes = {
        "rule": (X[0], 0.76, "1  True default rule\n(we write it)", PAL["purple"], "white"),
        "key": (X[2], 0.76, "Exact answer key:\nShapley values\nof the true rule", PAL["purple"], "white"),
        "data": (X[0], 0.41, "2  Simulated\nportfolio\n12 features", PAL["bg"], PAL["indigo"]),
        "model": (X[1], 0.41, "3  Models\nscorecard\nboosting · neural net", PAL["bg"], PAL["indigo"]),
        "expl": (X[2], 0.41, "4  Explanations\nSHAP\nShapley–Lorenz", PAL["bg"], PAL["indigo"]),
        "grade": (X[3], 0.585, "5  Grade\nright drivers?\nproxies blamed?", PAL["pink"], PAL["indigo"]),
        "safe": (X[2], 0.04, "Validator's scores\nAUC / RGA\nRGE · stability", "#E3EFE6", PAL["indigo"]),
        "agree": (X[3], 0.04, "Do the scores\nagree with\nthe grade?", PAL["sage"], PAL["indigo"]),
    }
    for x, y, t, fc, tc in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.006,rounding_size=0.02",
                                    fc=fc, ec=PAL["indigo"], lw=0.8))
        ax.text(x + W / 2, y + H / 2, t, ha="center", va="center", fontsize=8, color=tc, linespacing=1.3)

    def pt(k, side):
        x, y = boxes[k][0], boxes[k][1]
        return {"bottom": (x + W / 2, y), "top": (x + W / 2, y + H),
                "right": (x + W, y + H / 2), "left": (x, y + H / 2)}[side]

    for a, b, sa, sb, rad in [("rule", "data", "bottom", "top", 0), ("rule", "key", "right", "left", 0),
                              ("data", "model", "right", "left", 0), ("model", "expl", "right", "left", 0),
                              ("expl", "grade", "right", "left", 0), ("key", "grade", "right", "left", 0),
                              ("model", "safe", "bottom", "left", 0.25), ("safe", "agree", "right", "left", 0),
                              ("grade", "agree", "bottom", "top", 0)]:
        ax.annotate("", xy=pt(b, sb), xytext=pt(a, sa),
                    arrowprops=dict(arrowstyle="-|>", color=PAL["indigo"], lw=1.0, shrinkA=2, shrinkB=2,
                                    connectionstyle=f"arc3,rad={rad}"))
    ax.text(0.25, 0.92, "only the simulation knows", fontsize=7, color="#6B6B6B")
    ax.text(0.0, 0.33, "what a bank sees", fontsize=7, color="#6B6B6B")
    fig.savefig(OUT / "pipeline.png"); plt.close(fig)


def answer_key(rho=0.8):
    tm = TrueModel(scenario="interaction", rho=rho, default_rate=0.08)
    lin, non = TrueModel(scenario="linear", rho=rho), TrueModel(scenario="nonlinear", rho=rho)
    Z = tm.sample_latent(150, np.random.default_rng(1)); Xc = _marginals(Z)
    B = tm.sample_X(3000, np.random.default_rng(2))
    I_int = global_importance(interventional_shap(tm, Xc, B))
    I_cond = global_importance(conditional_shap(tm, Z, n_perm=32, n_mc=128, seed=3))

    fig = plt.figure(figsize=(7.2, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[1, 1.3], hspace=0.6, wspace=0.55)
    cmap = LinearSegmentedColormap.from_list("bwp", [PAL["steel"], "white", PAL["pink"]])
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(correlation_matrix(rho), cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(12)); ax.set_xticklabels(SHORT, rotation=90)
    ax.set_yticks(range(12)); ax.set_yticklabels(SHORT)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, ticks=[-1, 0, 1])
    cb.set_label("latent correlation", labelpad=-2)
    ax.set_title("Proxies (*) shadow true drivers"); letter(ax, "a", dx=-0.45)

    sub = gs[0, 1].subgridspec(2, 2, hspace=0.8, wspace=0.5)
    first = None
    for k, (j, lab) in enumerate([(0, "income (kEUR)"), (1, "debt-to-income"), (2, "utilisation"),
                                  (4, "credit age (yr)")]):
        a = fig.add_subplot(sub[k // 2, k % 2]); first = first or a
        x = np.linspace(*np.quantile(B[:, j], [0.01, 0.99]), 200)
        for m, c, ls in ((lin, PAL["steel"], "--"), (non, PAL["indigo"], "-")):
            g = m.main_effect(j, x); a.plot(x, g - g.mean(), color=c, ls=ls, lw=1.4)
        a.set_xlabel(lab); a.margins(0.04)
        if k % 2 == 0:
            a.set_ylabel("log-odds")
    first.set_title("True effect shapes", loc="left", x=-0.35, pad=16)
    first.legend([Line2D([], [], color=PAL["steel"], ls="--", lw=1.4), Line2D([], [], color=PAL["indigo"], lw=1.4)],
                 ["linear", "nonlinear"], loc="lower left", bbox_to_anchor=(0.75, 1.02), ncol=2,
                 fontsize=7, handlelength=1.8)
    letter(first, "b", dx=-0.62, dy=1.2)

    ax = fig.add_subplot(gs[1, :])
    xx = np.arange(12); w = 0.38
    ax.bar(xx - w / 2, I_int, w, color=PAL["steel"], label="interventional key (true to the model)")
    ax.bar(xx + w / 2, I_cond, w, color=PAL["pink"], hatch="///", edgecolor="white",
           label="conditional key (true to the data)")
    ax.axvspan(7.5, 11.5, color=PAL["bg"], zorder=0, lw=0); ax.set_ylim(0, 0.5)
    ax.text(9.5, 0.47, "no effect on default", ha="center", fontsize=7, color="#6B6B6B")
    ax.set_xticks(xx); ax.set_xticklabels(SHORT)
    ax.set_ylabel("mean |Shapley value|\n(log-odds)")
    ax.set_title("Two answer keys disagree on correlated look-alikes")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=7); ax.margins(x=0.02)
    letter(ax, "c", dx=-0.08)
    fig.savefig(OUT / "true_dgp.png"); plt.close(fig)


if __name__ == "__main__":
    pipeline()
    answer_key()
    print("wrote", OUT)
