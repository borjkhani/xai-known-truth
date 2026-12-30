<div align="center">

# Evaluation of post hoc explanations

### Fusing fidelity, concentration and robustness

**Mehdi Borjkhani** · **Hadi Borjkhani** · **Paolo Giudici**

[![arXiv](https://img.shields.io/badge/arXiv-2612.46405-b31b1b.svg)](https://arxiv.org/abs/2612.46405)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)

</div>

---

Code, configurations and summary tables for the paper. Everything in the paper can be
reproduced from this repository.

## In one minute

When a bank's model refuses a loan, the customer and the regulator ask **why**. Tools such as
SHAP and LIME answer by splitting the decision into reasons, one per borrower characteristic.
On real data, however, nobody knows the true reasons, so nobody can check those answers.

We solve this the way a teacher writes the exam **and** the answer key:

1. **We write the rule of default ourselves**, so the true reasons are known exactly.
2. **We simulate thousands of realistic loan portfolios** from that rule. They include
   correlated characteristics, look-alike characteristics with no effect, curved effects and
   interactions.
3. **We train six credit models**, from classic scorecards to gradient boosting and a neural
   network, and explain each one with **seven explanation methods**.
4. **We grade every explanation on three criteria**, all on the same 0–1 scale:

| Criterion | Question it answers | Score |
|---|---|---|
| **Fidelity** | Does the explanation agree with the true reasons? | AURGA |
| **Concentration** | Does it point to a few variables that really drive the model? | AURGE |
| **Robustness** | Does it stay the same when the data are slightly perturbed? | AURGR |

The best method depends on how much weight each criterion gets. So instead of fixing one
weighting, we compare all of them at once with an **efficient frontier**, as in Markowitz
portfolio theory.

<p align="center">
  <img src="figures/pipeline.png" width="88%" alt="Study design"><br>
  <em>The study design: a known true model generates the data; explanations of the fitted models are graded against the truth.</em>
</p>

## Main findings

- **The three criteria measure different things.** Their rank correlations lie between
  −0.13 and 0.05. The best method on one criterion is also best on their equal-weight
  combination in only 19–50% of cases.
- **Interventional SHAP is the most faithful method** (AURGA 0.982). It is efficient whenever
  fidelity carries most of the weight.
- **Concentration rewards methods that place importance on a few variables.** Their
  explanations are more concentrated than the true ones.
- **LIME is the most robust method.** It is efficient for 75% of the 231 weightings.
  **KernelSHAP is never efficient.**
- **The conclusions hold for input noise from 0.2 to 5 standard deviations.**
- **Real data.** On public credit-card data, where only concentration and robustness can be
  measured, LIME and Shapley–Lorenz values lead the frontier.

<p align="center">
  <img src="figures/fig_frontier.png" width="92%" alt="Efficient frontier"><br>
  <em>Mean–variance efficient frontier of the explanation methods over all weightings of the three criteria.</em>
</p>

## Method in brief

**Data-generating process.** Twelve borrower characteristics are drawn from a Gaussian copula
with realistic marginals (lognormal, beta, Poisson, gamma), at correlation levels
ρ ∈ {0, 0.4, 0.8}. Eight are true drivers and four have no effect, three of them correlated
look-alikes of real drivers. The true log-odds of default,

$$\eta(x) = b_0 + \sum_j g_j(x_j) + \sum_{(j,k)} h_{jk}(x_j, x_k),$$

is linear, nonlinear (thresholds and saturation) or nonlinear with interactions. The intercept
$b_0$ is calibrated to a target default rate.

**Exact truth.** Because η is a sum of terms in at most two variables, its interventional
Shapley values have a closed form. Conditional Shapley values use the exact Gaussian
conditional law on the latent scale.

**Models.** Weight-of-evidence scorecard (with and without information-value selection),
logistic regression on raw characteristics, GAM, gradient boosting (XGBoost) and a neural
network (MLP).

**Explanation methods.** Interventional SHAP, conditional SHAP, KernelSHAP, LIME, permutation
importance, Shapley–Lorenz values and Rank Graduation Explainability (RGE).

**Criteria.** Each criterion is the area under a rank graduation curve:
- fidelity as training data are removed (AURGA);
- concentration as variables are masked in order of their estimated importance (AURGE);
- robustness as Gaussian noise of growing size is added to the continuous inputs (AURGR).

## Quick start

```bash
git clone https://github.com/borjkhani/xai-known-truth.git
cd xai-known-truth
pip install -e ".[dev]"
python -m pytest                           # checks the exact truth and the pipeline
python scripts/02_run_grid.py --quick      # a small end-to-end run, about one minute
```

The full experiments take several hours on a multi-core machine. See
[`docs/REPRODUCE.md`](docs/REPRODUCE.md) for the order of the scripts and the configuration
behind each table and figure.

## Repository layout

```
src/xaitruth/          the Python package
  dgp.py               data-generating process with a known true model
  truth.py             exact interventional and conditional Shapley values
  models.py            scorecards, GAM, gradient boosting, neural network
  explain.py           the seven explanation methods
  rg_explain.py        AURGA, AURGE and AURGR
  safe_metrics.py      RGA, RGE, Lorenz Zonoid
  metrics.py           agreement with the truth
configs/               experiment configurations (YAML)
scripts/               numbered scripts, in the order they are run
results/               summary tables behind every number in the paper
figures/               the figures of the paper
notebooks/             notebook that draws the paper figures
paper/                 LaTeX source of the paper
tests/                 unit tests
```

## Citation

If you use this code, please cite:

```bibtex
@misc{borjkhani2026evaluation,
  title         = {Evaluation of post hoc explanations: fusing fidelity, concentration and robustness},
  author        = {Borjkhani, Mehdi and Borjkhani, Hadi and Giudici, Paolo},
  year          = {2026},
  eprint        = {2612.46405},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.46405}
}
```

## Authors

- **Mehdi Borjkhani**, International Centre for Translational Eye Research (ICTER), Institute of
  Physical Chemistry, Polish Academy of Sciences, Warsaw, Poland ·
  [ORCID 0000-0003-0469-0902](https://orcid.org/0000-0003-0469-0902) · borjkhani@gmail.com
- **Hadi Borjkhani**, HTW Berlin – University of Applied Sciences, Berlin, Germany
- **Paolo Giudici**, Department of Economics and Management, University of Pavia, Italy ·
  [ORCID 0000-0002-4198-0127](https://orcid.org/0000-0002-4198-0127)

## License

The code is released under the [MIT License](LICENSE). The credit-card data of Yeh and Lien
(2009) are available from the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).
