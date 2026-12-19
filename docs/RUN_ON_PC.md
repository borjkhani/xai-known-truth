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

## KernelSHAP and LIME run (v3.0, configs/robustness_new_explainers.yaml)

**Simple version.** The same 90 portfolios and the same resampled data as the robustness run, now explained with
two more methods, KernelSHAP and LIME. At 5,000 and 100,000 borrowers only the original fit is explained.

**Scientific version.** `scripts/07_robustness.py` with `explainers: [kernel_shap, lime]`: n = 20,000 with the original
fit plus 20 bootstrap refits (the same seeds, hence the same refits, as `configs/robustness.yaml`), and n = 5,000 and
100,000 with the original fit only. 100 borrowers explained per fit; KernelSHAP with a 50-centroid k-means background
and 500 coalitions, LIME with 1,000 samples. Output: `results/raw/robustness_new_explainers_cells/`; re-running resumes.
Expected (from a cloud pilot, rough): about 11–21 h in quiet mode on 6 workers, or one night at full power.

Quiet mode (default, low priority, 6 workers), in the Anaconda Prompt:

```bat
cd %USERPROFILE%\Documents\GitHub\xai-known-truth
conda activate xai
git stash
git pull
pip install lime
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
start "xai-new-explainers" /low cmd /c "for /l %i in (1,1,20) do python scripts\07_robustness.py --config configs\robustness_new_explainers.yaml --jobs 6"
```

Full power (overnight): the same, but the last line with `--jobs 16` and without `/low`.

Afterwards: `python scripts\08_robustness_tables.py`, then
`git add -f results\raw\robustness_new_explainers_results.csv` and push.
