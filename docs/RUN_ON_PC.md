# Running the full experiment on the PC (Windows)

**Simple version.** The full study simulates 1,620 loan portfolios, and each takes one to three minutes. On one core that would be days, but the PC has many cores, so it runs them side by side overnight. If anything stops it (Windows update, power cut), run the same command again: finished portfolios are saved one by one and are skipped.

**Scientific version.** `scripts/02_run_grid.py` runs every cell of `configs/grid.yaml` (54 cells × 30 replications) with joblib, one process per core minus one (`--jobs -2`). Each cell is written atomically to `results/raw/grid_cells/` (written to a `.tmp` file, then renamed), so re-running resumes. At the end, all cells are merged into `results/raw/grid_results.csv`. Runtime measured on the cloud machine: about 1.6 min for the largest cell (n = 100,000) and about 0.5 min on average in the pilot. The full grid uses 3× more explained borrowers, so expect about 1,620 × 1.5 min ≈ 40 core-hours, which is roughly 3–5 hours on a 12–16-core PC.

## One-time setup (PowerShell)

```powershell
cd C:\Users\PICO_003\Documents\GitHub
git clone https://github.com/borjkhani/xai-known-truth.git
cd xai-known-truth
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python -m pytest
```

All 16 tests should pass (about 1–2 minutes).

## Run

```powershell
cd C:\Users\PICO_003\Documents\GitHub\xai-known-truth
.venv\Scripts\Activate.ps1
python scripts\02_run_grid.py --config configs\grid.yaml --jobs -2
```

Quiet version (cooler PC, usable while it runs): 6 workers, one thread each, low priority.

```bat
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
start "xai-run" /low python scripts\02_run_grid.py --config configs\grid.yaml --jobs 6
```

Leave the window open. To stop, press Ctrl+C; to continue later, run the same command.

## After it finishes

```powershell
python scripts\03_summarise.py results\raw\grid_results.csv
git add results\raw\grid_results.csv
git commit -m "Full grid results"
git push
```

Only the merged CSV is pushed (`results/raw/` is otherwise ignored; add it with `git add -f` if git refuses). Tell me when it is pushed, and I will make the paper figures and write the results.

## Revision run (referee round 1, configs/grid_v2.yaml)

**Simple version.** Same experiment again, with a fixed neural network, three extra
models (plain logistic regression, a GAM and a screened scorecard) and reasons for
decline checked only for declined applicants. The first run's results stay where they are;
this run writes to its own folder.

**Scientific version.** `--config configs/grid_v2.yaml` runs all 1,620
portfolios with six models. The seeds are process-independent, so Scorecard and GBM
reproduce the first run exactly (a built-in consistency check). Output:
`results/raw/grid_v2_cells/` and `results/raw/grid_v2_results.csv`.

```bat
cd %USERPROFILE%\Documents\GitHub\xai-known-truth
conda activate xai
git pull
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
start "xai-run-v2" cmd /c "for /l %i in (1,1,20) do python scripts\02_run_grid.py --config configs\grid_v2.yaml --jobs 16"
```

## Robustness run (after Prof. Giudici's comments, configs/robustness.yaml)

**Simple version.** For 90 of the simulated portfolios, each model is refitted 20 times on resampled data and every
explainer is computed again, to see how much each explanation changes when the data change a little.

**Scientific version.** `scripts/07_robustness.py` uses the grid's own portfolios (same seeds) at n = 20,000:
3 scenarios × 3 ρ × 2 default rates × 5 replications, 6 models, the original fit plus 20 bootstrap refits, and all
five explainers. Each portfolio is saved to `results/raw/robustness_cells/`; re-running resumes. Expected: one night
on 16 workers (about 1.5 core-hours per portfolio, mostly Shapley–Lorenz, RGE and the neural network).

```bat
cd %USERPROFILE%\Documents\GitHub\xai-known-truth
conda activate xai
git pull
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
start "xai-robustness" cmd /c "for /l %i in (1,1,20) do python scripts\07_robustness.py --config configs\robustness.yaml --jobs 16"
```

Afterwards: `python scripts\08_robustness_tables.py`, then
`git add -f results\raw\robustness_results.csv` and push.

## v3.0 run: KernelSHAP and LIME, and the boosting and network refits redone

**Simple version.** Two jobs, one after the other. (1) Boosting and the neural network are refitted again on the 90
robustness portfolios, now with a correct early-stopping split, and all five original explainers are recomputed for
them. (2) All six models are explained with two more methods, KernelSHAP and LIME.

**Why (1).** On a bootstrap sample, the 20% early-stopping validation set contained copies of training rows, so
boosting and the network never stopped early (about 2,000 trees instead of 172) and the refits were overfitted. The
models now keep copies of a row on the same side of the split (`group_duplicates`, `src/xaitruth/models.py`). Original
fits, models without early stopping and the Taiwan runs are unchanged.

**Scientific version.** `configs/robustness_fix.yaml`: GBM and NeuralNet, n = 20,000, original fit + 20 refits, the five
original explainers. `configs/robustness_new_explainers.yaml`: all six models, KernelSHAP and LIME; n = 20,000 with
20 refits, n = 5,000 and 100,000 original fit only; 100 borrowers explained per fit; KernelSHAP with a 50-centroid
k-means background and 500 coalitions, LIME with 1,000 samples. Same seeds as `configs/robustness.yaml`. Each portfolio
is saved under `results/raw/<config>_cells/`; re-running resumes. Expected (rough, from a cloud pilot): about one
night at full power, about one and a half days in quiet mode.

Quiet mode (default: low priority, 6 workers), in the Anaconda Prompt:

```bat
cd %USERPROFILE%\Documents\GitHub\xai-known-truth
conda activate xai
git stash
git pull
pip install lime
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
start "xai-v3" /low cmd /c "for /l %i in (1,1,20) do (python scripts\07_robustness.py --config configs\robustness_fix.yaml --jobs 6 & python scripts\07_robustness.py --config configs\robustness_new_explainers.yaml --jobs 6)"
```

Full power (overnight): the same last line with `--jobs 16` (both places) and without `/low`.

Afterwards: `python scripts\08_robustness_tables.py`, then
`git add -f results\raw\robustness_fix_results.csv results\raw\robustness_new_explainers_results.csv` and push.

## v4.0: rank-graduation scores (AURGA, AURGE, AURGR)

**Simple version.** For the same 90 portfolios, each of the six models is fitted at five training sizes (5k to 100k)
and explained by all seven methods. At 20,000 borrowers we also (a) add Gaussian noise to the test borrowers at five
levels and explain again, and (b) remove variables one by one in each method's order and watch the predictions change.
These three curves give AURGA (fidelity), AURGR (robustness) and AURGE (explainability), as in Giudici & Kolesnikov.

**Scientific version.** `scripts/12_rg_metrics.py` with `configs/rg_metrics.yaml`: original fits only, same seeds as
the main grid; noise N(0, (α·SD)²) with α = 0.1–0.5 on the test, explanation and conditional sets; deletion curves on
1,000 test borrowers with 5 background draws per masking, plus the true interventional order as a reference. RGE
refits are fitted once per model and reused. Each portfolio is saved under `results/raw/rg_metrics_cells/`; re-running
resumes. Expected (rough, from a cloud pilot of one 20k portfolio, 414 s): about 5–7 hours in quiet mode, about
2.5–3.5 hours at almost full power.

Quiet mode (default), in the Anaconda Prompt:

```bat
cd %USERPROFILE%\Documents\GitHub\xai-known-truth
conda activate xai
git stash
git pull
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
start "xai-v4" /low cmd /c "for /l %i in (1,1,5) do python scripts\12_rg_metrics.py --config configs\rg_metrics.yaml --jobs 6"
```

Almost full power: the same last line with `--jobs 14` and without `/low`.

Afterwards: `git add -f results\raw\rg_metrics_results.csv` and push.

## v4.1: explanation-based AURGE, noise on continuous variables only

**Simple version.** Prof. Giudici asked that explainability compare explanations (not predictions), and that noise be
added only to the continuous characteristics, more strongly. This run redoes only the 20,000-borrower part: 90
portfolios, six models, seven explainers, each explainer re-run after removing 1 to 11 of its top variables and on
inputs with noise of 0.2–1.0 SD. Fidelity (AURGA) is reused from v4.0.

**Scientific version.** `scripts/16_rg_v41.py` with `configs/rg_v41.yaml`; same seeds and original fits as v4.0.
Removed variables are held at their training means inside the model (`MaskedModel`), in the explained borrowers and in
the background, and get importance zero. Saves per portfolio to `results/raw/rg_v41_cells/` and resumes. Cloud pilot:
578 s for one portfolio. Expected on the lab PC: about 3 hours in quiet mode, about 1.5 hours at full power.

Quiet mode (default), in the Anaconda Prompt:

```bat
cd %USERPROFILE%\Documents\GitHub\xai-known-truth
conda activate xai
git stash
git pull
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
start "xai-v41" /low cmd /c "for /l %i in (1,1,5) do python scripts\16_rg_v41.py --config configs\rg_v41.yaml --jobs 6"
```

Full power: the same last line with `--jobs 16` and without `/low`.

Afterwards: `git add -f results\raw\rg_v41_results.csv`, commit and push.

## v4.2: robustness with stronger noise (1–5 SD on continuous variables)

**Simple version.** Prof. Giudici asked for stronger noise, until the methods differ. A cloud pilot (2 portfolios,
0.5–10 SD) showed the spread between methods growing from 0.007 at 0.5 SD to 0.07 at 3 SD and 0.19 at 5 SD; above 5 SD
some curves stop decreasing. This run uses 1, 2, 3, 4 and 5 SD, only for robustness (no deletion curves).

**Scientific version.** `scripts/19_rg_noise.py` with `configs/rg_v42.yaml`; same seeds and fits as v4.0/v4.1.
Saves per portfolio to `results/raw/rg_v42_cells/`. Expected: about 2–3 hours in quiet mode, 1–1.5 hours at full power.

```bat
cd %USERPROFILE%\Documents\GitHub\xai-known-truth
conda activate xai
git stash
git pull
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
start "xai-v42" /low cmd /c "for /l %i in (1,1,5) do python scripts\19_rg_noise.py --config configs\rg_v42.yaml --jobs 6"
```

Full power: `--jobs 16` and without `/low`. Afterwards: `git pull --no-edit`, `git add -f results\raw\rg_v42_results.csv`, commit, push.
