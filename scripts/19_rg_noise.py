"""v4.2: robustness (AURGR) with stronger noise on the continuous variables (multiples of the standard deviation).

Prof. Giudici (23 Dec 2026): noise of 0.2-1.0 SD barely separates the explanation methods; increase it by a
multiplicative factor until it does. This script recomputes only the clean explanations and the explanations on noisy
inputs (no deletion curves), with the same seeds, fits and explainers as scripts/16_rg_v41.py.

Usage: python scripts/19_rg_noise.py --config configs/rg_v42.yaml --jobs 6
       python scripts/19_rg_noise.py --config configs/rg_v42.yaml --pilot   (two portfolios, for choosing the levels)
Each portfolio is saved to results/raw/<config>_cells/; re-running resumes.
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from xaitruth import TrueModel
from xaitruth.models import MODELS, make_model
from xaitruth.rg_explain import RGERefits, add_noise

ROOT = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location("s16", ROOT / "scripts" / "16_rg_v41.py")
s16 = importlib.util.module_from_spec(_s); _s.loader.exec_module(s16)


def run_portfolio(scenario, rho, n, dr, rep, cfg):
    seed = cfg["seed"] + 7919 * rep + zlib.crc32(f"{scenario}|{rho}|{n}|{dr}".encode()) % 100_000
    rng = np.random.default_rng(seed)
    tm = TrueModel(scenario=scenario, rho=rho, default_rate=dr)
    X, y, _ = tm.sample(n, seed=seed)
    Xt, yt, _ = tm.sample(cfg["n_test"], seed=seed + 1)
    Zc = tm.sample_latent(cfg["n_explain_conditional"], np.random.default_rng(seed + 2))
    from xaitruth.dgp import _marginals
    Xc = _marginals(Zc)
    Xe = Xt[: cfg["n_explain"]]
    B = X[rng.choice(n, size=min(cfg["n_background"], n), replace=False)]
    base = dict(scenario=scenario, rho=rho, n_train=n, default_rate=dr, rep=rep)
    sd = X.std(0); cont = cfg["continuous_cols"]
    sub = np.random.default_rng(seed + 5).choice(len(y), size=min(len(y), cfg["rge_subsample"]), replace=False)
    rows = []
    for name in cfg["models"]:
        mdl = make_model(name, seed); mdl.fit(X, y)
        fac = (lambda s=seed + 1999, mdl=mdl, name=name:
               MODELS[name](seed=s, hidden=mdl.hidden_, alpha=mdl.alpha_) if name == "NeuralNet" else make_model(name, s))
        cache = RGERefits(fac, X[sub], y[sub])
        for a in [0.0] + list(cfg["noise_levels"]):
            if a == 0:
                Xt_n, Xc_n = Xt, Xc
            else:
                ns = seed + 300 + int(round(1000 * a))
                Xt_n = add_noise(Xt, sd, a, ns, cols=cont); Xc_n = add_noise(Xc, sd, a, ns + 1, cols=cont)
            for ex in s16.EXPL:
                t = time.time()
                v = np.asarray(s16.explain_one(ex, mdl, X, Xt_n, yt, Xt_n[: cfg["n_explain"]], Xc_n, B, cfg, seed + 1, cache), float)
                rows.append(dict(base, model=name, explainer=ex, kind="clean" if a == 0 else "noise", alpha=a,
                                 seconds=time.time() - t, **{f"imp_{j}": float(v[j]) for j in range(len(v))}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "rg_v42.yaml"))
    ap.add_argument("--jobs", type=int, default=-2)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    cells = list(itertools.product(cfg["scenarios"], cfg["rho"], [cfg["reference_n"]], cfg["default_rate"], range(cfg["replications"])))
    if a.pilot:
        cfg["noise_levels"] = cfg["pilot_noise_levels"]
        cells = [("interaction", 0.8, cfg["reference_n"], 0.08, 0), ("linear", 0.0, cfg["reference_n"], 0.02, 0)]
    tag = Path(a.config).stem + ("_pilot" if a.pilot else "")
    part = ROOT / "results" / "raw" / f"{tag}_cells"; part.mkdir(parents=True, exist_ok=True)
    cell_file = lambda c: part / f"{c[0]}_rho{c[1]}_n{c[2]}_dr{c[3]}_rep{c[4]}.csv"

    def run_and_save(c):
        rows = run_portfolio(*c, cfg)
        tmp = cell_file(c).with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); tmp.replace(cell_file(c))

    todo = [c for c in cells if not cell_file(c).exists()]
    print(f"{len(cells)} portfolios, {len(cells) - len(todo)} already done, {len(todo)} to run", flush=True)
    from joblib import Parallel, delayed
    Parallel(n_jobs=a.jobs, verbose=10)(delayed(run_and_save)(c) for c in todo)
    df = pd.concat([pd.read_csv(cell_file(c)) for c in cells], ignore_index=True)
    out = ROOT / "results" / "raw" / f"{tag}_results.csv"
    df.to_csv(out, index=False)
    print("done.", len(df), "rows ->", out)


if __name__ == "__main__":
    main()
