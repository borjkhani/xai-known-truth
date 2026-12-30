# Reproducing the paper

The scripts in `scripts/` are numbered in the order they were run. Each simulation script
saves every finished portfolio on its own, so an interrupted run resumes where it stopped
when you run the same command again. Raw per-portfolio outputs are written to `results/raw/`,
which is not tracked. The summary tables are tracked in `results/`.

## Setup

```bash
pip install -e ".[dev]"
python -m pytest
```

## 1. Main simulation grid: accuracy, recovery of the true drivers, look-alike features

```bash
python scripts/02_run_grid.py --config configs/grid_v2.yaml --jobs -2
python scripts/04_summary_tables.py
python scripts/05_conditional_noise_check.py
python scripts/06_concentration_gini.py
```

## 2. Robustness and combined scores

```bash
python scripts/07_robustness.py --config configs/robustness_new_explainers.yaml --jobs -2
python scripts/08_robustness_tables.py
python scripts/10_combined_score.py
python scripts/11_fusion_sensitivity.py
```

## 3. Rank-graduation criteria (AURGA, AURGE, AURGR) and the efficient frontier

```bash
python scripts/12_rg_metrics.py --jobs -2        # configs/rg_metrics.yaml
python scripts/13_rg_tables.py
python scripts/16_rg_v41.py --jobs -2            # configs/rg_v41.yaml
python scripts/18_rg_tables_v41.py
python scripts/19_rg_noise.py --jobs -2          # configs/rg_v42.yaml: the final design of the paper
python scripts/21_rg_tables_v42.py
python scripts/22_frontier_noise_sensitivity.py
python scripts/23_appendix_tables.py
```

## 4. Credit-card data (Yeh and Lien, 2009)

```bash
python scripts/09_real_explainers.py
python scripts/14_real_rg.py
python scripts/17_real_rg_v41.py
python scripts/20_real_rg_noise.py
```

## 5. Figures and paper

- Paper figures: `notebooks/paper_figures.ipynb` and `scripts/15_rg_figures.py`.
- Design schematics: `scripts/01_readme_figures.py`.
- PDF: `bash scripts/build_paper.sh`. This needs a LaTeX installation and writes `paper/main.pdf`.

## Running time

The largest grids take a few hours on a 12–16-core machine. To keep a desktop usable while a
run is going, use fewer workers, one thread each and low priority. On Windows:

```bat
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
start "xai-run" /low python scripts\19_rg_noise.py --jobs 6
```

On Linux or macOS:

```bash
OMP_NUM_THREADS=1 nice -n 19 python scripts/19_rg_noise.py --jobs 6
```
