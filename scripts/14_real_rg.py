"""Rank-graduation explainability and robustness (AURGE, AURGR) of seven explainers on the Taiwan credit-card data.

Simple idea
-----------
The true drivers are unknown on real data, so fidelity (AURGA) cannot be measured. As Prof. Giudici suggested, we
measure only explainability (do the predictions change most when the variables an explainer ranks first are removed?)
and robustness (does the explanation stay the same when the borrowers' inputs are slightly perturbed?).

Scientific version
------------------
Same test split, explanation set and training pool as scripts/09_real_explainers.py. Training sizes 2,000 and 12,000, as in
script 09, 10 repetitions each on training samples (the first half of each pair in 09), models Scorecard,
GAM and GBM, all seven explainers. Robustness: Gaussian noise N(0, (alpha * SD)^2) with alpha = 0.1-0.5 added to the
test and explanation inputs; RGR = RGA(clean importance, noisy importance); AURGR = area under RGR over alpha.
Explainability: deletion curve on 1,000 test clients (5 background draws per masking), AURGE = area under
2(1 - RGA(full, masked)). Output: results/real_taiwan/rg_taiwan.csv (one row per fit, explainer and kind).

Usage: python scripts/14_real_rg.py taiwan.csv [--jobs 2]
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from xaitruth.models import make_model
from xaitruth.rg_explain import RGERefits, add_noise, deletion_curve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "real_taiwan"
_spec = importlib.util.spec_from_file_location("s12", ROOT / "scripts" / "12_rg_metrics.py")
s12 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(s12)

FEAT = ["LIMIT_BAL"] + [f"PAY_{k}" for k in (0, 2, 3, 4, 5, 6)] + [f"BILL_AMT{k}" for k in range(1, 7)] + [f"PAY_AMT{k}" for k in range(1, 7)]
MODS = ["Scorecard", "GAM", "GBM"]
SIZES = [2000, 12000]
REPS = 10
CFG = dict(n_explain=300, n_explain_new=100, kernel_n_bg=50, kernel_nsamples=500, lime_samples=1000,
           noise_levels=[0.1, 0.2, 0.3, 0.4, 0.5], n_deletion=1000, deletion_draws=5)


def one(N, r, Xp, yp, Xe, Xt, yt):
    idx = np.random.default_rng(1000 * N + r).permutation(len(yp))[:N]      # the first half of pair r in script 09
    X, y = Xp[idx], yp[idx]
    rows = []
    for name in MODS:
        seed = 1000 * N + 10 * r
        m = make_model(name, seed=seed).fit(X, y)
        B = X[np.random.default_rng(seed).choice(N, 200, replace=False)]
        cache = RGERefits(lambda s=seed + 7, name=name: make_model(name, s), X, y)
        Xc = Xe[:50]
        base = dict(n_train=N, rep=r, model=name)
        imps, secs = s12.explain(m, X, Xt, yt, Xe, Xc, B, CFG, seed + 1, cache)
        for ex, v in imps.items():
            rows.append(dict(base, explainer=ex, kind="clean", alpha=0.0, seconds=secs[ex], **{f"imp_{j}": float(v[j]) for j in range(len(v))}))
        sd = X.std(axis=0)
        for a in CFG["noise_levels"]:
            ns = seed + 300 + int(round(1000 * a))
            Xt_n = add_noise(Xt, sd, a, ns); Xe_n = add_noise(Xe, sd, a, ns + 1)
            imps_n, secs_n = s12.explain(m, X, Xt_n, yt, Xe_n, Xe_n[:50], B, CFG, seed + 1, cache)
            for ex, v in imps_n.items():
                rows.append(dict(base, explainer=ex, kind="noise", alpha=a, seconds=secs_n[ex], **{f"imp_{j}": float(v[j]) for j in range(len(v))}))
        for ex, v in imps.items():
            c = deletion_curve(m, Xt[: CFG["n_deletion"]], B, np.argsort(-v, kind="stable"), n_draws=CFG["deletion_draws"], seed=seed + 7)
            rows.append(dict(base, explainer=ex, kind="deletion", alpha=0.0, seconds=0.0, **{f"del_{k}": float(c[k]) for k in range(len(c))}))
    return rows


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 2
    df = pd.read_csv(args[0])
    X_all = df[FEAT].to_numpy(float); y_all = df["default payment next month"].to_numpy(int)
    rng = np.random.default_rng(20261217)                     # the same test split as the real-data section
    te = np.concatenate([rng.choice(np.where(y_all == c)[0], int(round(6000 * (y_all == c).mean())), replace=False) for c in (0, 1)])
    pool = np.setdiff1d(np.arange(len(y_all)), te)
    Xt, yt = X_all[te], y_all[te]; Xe = Xt[rng.choice(len(te), 1000, replace=False)][: CFG["n_explain"]]   # first 300 of 09's set
    Xp, yp = X_all[pool], y_all[pool]
    t0 = time.time()
    rows = Parallel(n_jobs=jobs, verbose=10)(delayed(one)(n, r, Xp, yp, Xe, Xt, yt) for n in SIZES[::-1] for r in range(REPS))
    R = pd.DataFrame([x for rr in rows for x in rr])
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "rg_taiwan.csv", index=False)
    print("done.", len(R), "rows in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
