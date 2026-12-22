"""v4.1 on the Taiwan credit-card data: explanation-based AURGE and AURGR with noise on continuous variables only.

Same samples, fits and explainers as scripts/14_real_rg.py (2,000 and 12,000 clients, 10 training samples each;
Scorecard, GAM, GBM; seven explainers). Explainability: the variables are removed in each method's own order (held at
their training means inside the model, in the explained clients and in the background), the method explains the model
again, and RGE_k = 1 - RGA(full explanation, explanation without the first k variables). Robustness: Gaussian noise of
0.2-1.0 training SDs on the 13 continuous characteristics only (credit limit, six bill amounts, six payment amounts);
the six repayment-status codes are left unchanged.
Each fit is saved to results/real_taiwan/rg_v41_cells/; re-running resumes.

Usage: python scripts/17_real_rg_v41.py taiwan.csv [--jobs 2]
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from xaitruth.models import make_model
from xaitruth.rg_explain import MaskedModel, RGERefits, add_noise, mask_columns, rge_explanation_curve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "real_taiwan"
_s = importlib.util.spec_from_file_location("s16", ROOT / "scripts" / "16_rg_v41.py")
s16 = importlib.util.module_from_spec(_s); _s.loader.exec_module(s16)
_t = importlib.util.spec_from_file_location("s14", ROOT / "scripts" / "14_real_rg.py")
s14 = importlib.util.module_from_spec(_t); _t.loader.exec_module(s14)

FEAT, MODS, SIZES, REPS = s14.FEAT, s14.MODS, s14.SIZES, s14.REPS
CONT = [0] + list(range(7, 19))                     # LIMIT_BAL, BILL_AMT1-6, PAY_AMT1-6
CFG = dict(s14.CFG, noise_levels=[0.2, 0.4, 0.6, 0.8, 1.0])
CELLS = OUT / "rg_v41_cells"


def one(N, r, Xp, yp, Xe, Xt, yt):
    f = CELLS / f"n{N}_rep{r}.csv"
    if f.exists():
        return
    idx = np.random.default_rng(1000 * N + r).permutation(len(yp))[:N]      # as scripts 09 and 14
    X, y = Xp[idx], yp[idx]
    mu, sd = X.mean(0), X.std(0)
    rows = []
    for name in MODS:
        seed = 1000 * N + 10 * r
        m = make_model(name, seed=seed).fit(X, y)
        B = X[np.random.default_rng(seed).choice(N, 200, replace=False)]
        cache = RGERefits(lambda s=seed + 7, name=name: make_model(name, s), X, y)
        base = dict(n_train=N, rep=r, model=name)
        clean = {}
        for ex in s16.EXPL:
            t0 = time.time()
            v = np.asarray(s16.explain_one(ex, m, X, Xt, yt, Xe, Xe[:50], B, CFG, seed + 1, cache), float); clean[ex] = v
            rows.append(dict(base, explainer=ex, kind="clean", alpha=0.0, seconds=time.time() - t0, **{f"imp_{j}": float(v[j]) for j in range(len(v))}))
        for a in CFG["noise_levels"]:
            ns = seed + 300 + int(round(1000 * a))
            Xt_n = add_noise(Xt, sd, a, ns, cols=CONT); Xe_n = add_noise(Xe, sd, a, ns + 1, cols=CONT)
            for ex in s16.EXPL:
                t0 = time.time()
                v = np.asarray(s16.explain_one(ex, m, X, Xt_n, yt, Xe_n, Xe_n[:50], B, CFG, seed + 1, cache), float)
                rows.append(dict(base, explainer=ex, kind="noise", alpha=a, seconds=time.time() - t0, **{f"imp_{j}": float(v[j]) for j in range(len(v))}))
        for ex in s16.EXPL:
            order = np.argsort(-clean[ex], kind="stable"); t0 = time.time()

            def imp_fn(cols, ex=ex):
                if len(cols) == len(mu):
                    return np.zeros(len(mu))
                return s16.explain_one(ex, MaskedModel(m, cols, mu), X, mask_columns(Xt, cols, mu), yt, mask_columns(Xe, cols, mu),
                                       mask_columns(Xe[:50], cols, mu), mask_columns(B, cols, mu), CFG, seed + 1, cache)

            c = rge_explanation_curve(imp_fn, clean[ex], order, mu)
            rows.append(dict(base, explainer=ex, kind="deletion_expl", alpha=0.0, seconds=time.time() - t0, **{f"del_{k}": float(c[k]) for k in range(len(c))}))
    tmp = f.with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); tmp.replace(f)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 2
    df = pd.read_csv(args[0])
    X_all = df[FEAT].to_numpy(float); y_all = df["default payment next month"].to_numpy(int)
    rng = np.random.default_rng(20261217)                     # the same test split as scripts 09 and 14
    te = np.concatenate([rng.choice(np.where(y_all == c)[0], int(round(6000 * (y_all == c).mean())), replace=False) for c in (0, 1)])
    pool = np.setdiff1d(np.arange(len(y_all)), te)
    Xt, yt = X_all[te], y_all[te]; Xe = Xt[rng.choice(len(te), 1000, replace=False)][: CFG["n_explain"]]
    Xp, yp = X_all[pool], y_all[pool]
    CELLS.mkdir(parents=True, exist_ok=True)
    todo = [(n, r) for n in SIZES[::-1] for r in range(REPS)]
    print(len(todo), "fits;", sum((CELLS / f"n{n}_rep{r}.csv").exists() for n, r in todo), "already done", flush=True)
    Parallel(n_jobs=jobs, verbose=10)(delayed(one)(n, r, Xp, yp, Xe, Xt, yt) for n, r in todo)
    if all((CELLS / f"n{n}_rep{r}.csv").exists() for n, r in todo):
        R = pd.concat([pd.read_csv(CELLS / f"n{n}_rep{r}.csv") for n, r in todo], ignore_index=True)
        R.to_csv(OUT / "rg_taiwan_v41.csv", index=False); print("done.", len(R), "rows")


if __name__ == "__main__":
    main()
