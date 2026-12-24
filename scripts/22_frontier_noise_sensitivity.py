"""Sensitivity of the efficient frontier to the noise levels used for robustness (Prof. Giudici, 23 Dec).

Simple idea
-----------
AURGR is recomputed with the noise range cut at 1, 2, 3, 4 or 5 SD (area of RGR from 0 to the top level, with the
levels of the v4.2 run), and also from the v4.1 run (0.2-1.0 SD in steps of 0.2). For each version the three-score and
the two-score (AURGE + AURGR) frontiers are recomputed, simulated and Taiwan (12,000 and 2,000 clients). Output: the share
of weightings at which each method is efficient, per noise range: results/summary_grid_v2/T33_frontier_noise_sensitivity.csv.
"""
import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "summary_grid_v2"
_s = importlib.util.spec_from_file_location("s21", ROOT / "scripts" / "21_rg_tables_v42.py")
s21 = importlib.util.module_from_spec(_s); _s.loader.exec_module(s21)
s13, s18, aurgr = s21.s13, s21.s18, s21.s18.aurgr
PORT, SCORES = s13.PORT, s13.SCORES


def cut(T, top):
    T = T.copy()
    T["AURGR"] = [aurgr(list(range(1, top + 1)), [r[f"RGR_{a}"] for a in range(1, top + 1)]) for _, r in T.iterrows()]
    return T


def shares(T, cols, keys, label, data):
    F = s13.frontier(T, cols, keys)
    S = F.groupby("explainer").efficient.mean().rename(label).to_frame().T
    S.insert(0, "data", data); S.insert(1, "scores", "+".join(cols)); S.insert(2, "noise", label)
    S["AURGR_spread"] = T.groupby("explainer").AURGR.mean().pipe(lambda m: m.max() - m.min())
    return S


def main():
    keys = PORT + ["model"]; tk = ["rep", "model"]
    C42 = pd.read_csv(OUT / "T30_rg_cases.csv"); C41 = pd.read_csv(OUT / "T30_rg_cases_v41.csv")
    E = s18.new_scores(pd.read_csv(ROOT / "results" / "real_taiwan" / "rg_taiwan_v41.csv"), ["n_train"] + tk)
    T41 = E.copy()
    E = E.drop(columns=["AURGR"] + [c for c in E if c.startswith("RGR_")])
    T42 = E.merge(s21.robustness(pd.read_csv(ROOT / "results" / "real_taiwan" / "rg_taiwan_v42.csv"), ["n_train"] + tk), on=["n_train"] + tk + ["explainer"])
    rows = []
    versions = [("0.2-1 SD (v4.1)", C41, T41)] + [(f"1-{k} SD" if k > 1 else "1 SD", cut(C42, k), cut(T42, k)) for k in range(1, 6)]
    for lab, C, T in versions:
        rows.append(shares(C, SCORES, keys, lab, "simulated"))
        rows.append(shares(C, ["AURGE", "AURGR"], keys, lab, "simulated"))
        for n in (12000, 2000):
            rows.append(shares(T[T.n_train == n], ["AURGE", "AURGR"], tk, lab, f"Taiwan {n}"))
    R = pd.concat(rows).round(6).reset_index(drop=True)
    R.to_csv(OUT / "T33_frontier_noise_sensitivity.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(R.to_string())


if __name__ == "__main__":
    main()
