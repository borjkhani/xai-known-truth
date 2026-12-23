"""v4.2 on the Taiwan data: AURGR with noise of 1-5 training SDs on the 13 continuous characteristics.

Same samples, fits and explainers as scripts/17_real_rg_v41.py; only the clean and noisy explanations are computed.
Each fit is saved to results/real_taiwan/rg_v42_cells/; re-running resumes.
Usage: python scripts/20_real_rg_noise.py taiwan.csv [--jobs 2]
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from xaitruth.models import make_model
from xaitruth.rg_explain import RGERefits, add_noise

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "real_taiwan"
_s = importlib.util.spec_from_file_location("s17", ROOT / "scripts" / "17_real_rg_v41.py")
s17 = importlib.util.module_from_spec(_s); _s.loader.exec_module(s17)
s16 = s17.s16
LEVELS = [1, 2, 3, 4, 5]
CELLS = OUT / "rg_v42_cells"


def one(N, r, Xp, yp, Xe, Xt, yt):
    f = CELLS / f"n{N}_rep{r}.csv"
    if f.exists():
        return
    idx = np.random.default_rng(1000 * N + r).permutation(len(yp))[:N]
    X, y = Xp[idx], yp[idx]; sd = X.std(0); rows = []
    for name in s17.MODS:
        seed = 1000 * N + 10 * r
        m = make_model(name, seed=seed).fit(X, y)
        B = X[np.random.default_rng(seed).choice(N, 200, replace=False)]
        cache = RGERefits(lambda s=seed + 7, name=name: make_model(name, s), X, y)
        for a in [0] + LEVELS:
            if a == 0:
                Xt_n, Xe_n = Xt, Xe
            else:
                ns = seed + 300 + int(round(1000 * a))
                Xt_n = add_noise(Xt, sd, a, ns, cols=s17.CONT); Xe_n = add_noise(Xe, sd, a, ns + 1, cols=s17.CONT)
            for ex in s16.EXPL:
                t0 = time.time()
                v = np.asarray(s16.explain_one(ex, m, X, Xt_n, yt, Xe_n, Xe_n[:50], B, s17.CFG, seed + 1, cache), float)
                rows.append(dict(n_train=N, rep=r, model=name, explainer=ex, kind="clean" if a == 0 else "noise", alpha=float(a),
                                 seconds=time.time() - t0, **{f"imp_{j}": float(v[j]) for j in range(len(v))}))
    tmp = f.with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); tmp.replace(f)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 2
    df = pd.read_csv(args[0])
    X_all = df[s17.FEAT].to_numpy(float); y_all = df["default payment next month"].to_numpy(int)
    rng = np.random.default_rng(20261217)
    te = np.concatenate([rng.choice(np.where(y_all == c)[0], int(round(6000 * (y_all == c).mean())), replace=False) for c in (0, 1)])
    pool = np.setdiff1d(np.arange(len(y_all)), te)
    Xt, yt = X_all[te], y_all[te]; Xe = Xt[rng.choice(len(te), 1000, replace=False)][: s17.CFG["n_explain"]]
    Xp, yp = X_all[pool], y_all[pool]
    CELLS.mkdir(parents=True, exist_ok=True)
    todo = [(n, r) for n in s17.SIZES[::-1] for r in range(s17.REPS)]
    Parallel(n_jobs=jobs, verbose=10)(delayed(one)(n, r, Xp, yp, Xe, Xt, yt) for n, r in todo)
    if all((CELLS / f"n{n}_rep{r}.csv").exists() for n, r in todo):
        R = pd.concat([pd.read_csv(CELLS / f"n{n}_rep{r}.csv") for n, r in todo], ignore_index=True)
        R.to_csv(OUT / "rg_taiwan_v42.csv", index=False); print("done.", len(R), "rows")


if __name__ == "__main__":
    main()
