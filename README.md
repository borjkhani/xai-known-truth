# xai-known-truth

**Do explanations of credit-risk models recover the true drivers of default?**
A known-truth simulation study of SHAP and SAFE AI measures for logistic scorecards, gradient boosting and neural networks.

Mehdi Borjkhani, PhD (Independent Researcher, Warsaw, Poland) · Hadi Borjkhani (Independent Researcher, Berlin, Germany)

Private repository. The paper plan is in [`docs/PAPER_PLAN.md`](docs/PAPER_PLAN.md).

---

## Part 1: The simple version

### The problem

A bank's model looks at a borrower and gives a risk score. When the bank refuses a loan, the customer and the regulator ask **"why?"**. The popular way to answer is **SHAP**: it splits the score into pieces, one per characteristic. For example, "+0.8 because your debt is high, −0.3 because your income is good".

But here is the catch: **on real data nobody knows the true reasons**, so nobody can check whether SHAP's pieces are right. A model can rank borrowers very well and still give the wrong reasons.

### Our trick: write the answer key first

Think of a teacher who writes the exam *and* the answer key. We do the same:

1. **We invent the rule of default ourselves.** For example: high debt-to-income raises risk, and it gets much worse above 40 %; high utilisation is risky above 70 %; high debt together with a high loan-to-value is extra dangerous.
2. **We create thousands of fake but realistic borrowers** and let them default according to that rule.
3. **We train the three models banks use**: a classic scorecard, gradient boosting and a neural network.
4. **We ask SHAP (and similar tools) to explain each model.**
5. **We grade the explanations against our answer key.**

![How the study works](docs/figures/pipeline.png)

*Figure 1. The study in one picture. The left path is what we know (the truth); the right path is what a bank sees. We grade explanations against the truth and check whether the usual validation numbers can tell good explanations from bad ones.*

### The look-alike trap

We add three **look-alike** characteristics that have **no effect at all** on default but move together with real drivers. "Savings ratio", for example, rises and falls with income. A good explanation should not blame them. Panel (c) below shows a subtle point: there are **two fair answer keys**.

- **True to the model** (blue): only the characteristics the rule actually uses count. Look-alikes get zero.
- **True to the data** (pink, hatched): a look-alike *tells you something* about risk because it travels with a real driver, so it gets some credit.

Banks usually want the first one, because a customer's "reason for decline" should be something that really changes the decision. We grade against both.

![The answer key](docs/figures/true_dgp.png)

*Figure 2. The answer key. (a) How strongly the twelve characteristics move together; the starred ones have no effect on default. (b) The true shapes of four effects, as straight lines (dashed) or as curves with thresholds (solid). (c) True importance of each characteristic under the two answer keys, for 150 simulated borrowers; the grey band marks characteristics with no effect.*

### What we ask

1. Do explanations name the **right** characteristics, in the **right order**, pushing in the **right direction**?
2. What makes them fail: look-alikes, curves, combined effects, small samples, rare defaults?
3. When they fail, is it the **model's** fault or the **explainer's** fault?
4. Can a validator without the answer key tell? Do accuracy and explainability scores agree with the truth?
5. Are the **top three "reasons for decline"** given to each customer the true ones?

---

## Part 2: The scientific version

### Data-generating process (`src/xaitruth/dgp.py`)

Features come from a Gaussian copula: Z ~ N(0, Σ(ρ)) with Σ(ρ) = I + ρA, where A is a fixed sign/weight pattern (proxy links 0.9; economic links ±0.3–0.5). The features are then X_j = F_j⁻¹(Φ(Z_j)), with lognormal, beta, Poisson and gamma marginals. The true log-odds is

η(x) = b₀ + Σ_j g_j(x_j) + Σ_(j,k) h_jk(x_j, x_k),

in three scenarios: *linear*; *nonlinear* (convex DTI, a logistic threshold in utilisation, concave delinquencies, saturating credit age); and *interaction* (nonlinear plus DTI×LTV and utilisation×delinquencies). Y ~ Bernoulli(σ(η)), and b₀ is calibrated by bisection to the target default rate.

### Exact ground truth (`src/xaitruth/truth.py`)

Shapley values are linear in the game, and η is a sum of terms in at most two features. So **interventional** Shapley values (v(S) = E_{X_S̄}[η(x_S, X_S̄)]) have a closed form:

- a main effect g_j gives φ_j = g_j(x_j) − E g_j(X_j);
- a pair term h_jk gives φ_j = ½[E_{X_k} h(x_j, X_k) − E h] + ½[h(x_j, x_k) − E_{X_j} h(X_j, x_k)].

The **conditional** values (v(S) = E[η(X) | Z_S = z_S]) use the exact Gaussian conditional law on the latent scale, estimated by antithetic permutation sampling with common random numbers. One caveat: conditioning is on the latent z, which for the Poisson count features is slightly finer than conditioning on x.

### Models (`src/xaitruth/models.py`)

| Model | Specification | SHAP computation |
|---|---|---|
| Logistic scorecard | 10 quantile bins → WoE → L2 logistic | exact (additive in WoE terms) |
| Gradient boosting | XGBoost hist, depth 4, lr 0.03, early stopping | interventional TreeSHAP |
| Neural network | standardised → MLP(64, 32), early stopping | permutation explainer |
| Oracle | the true η | the same explainers, which isolates explainer error |

### Explanations (`src/xaitruth/explain.py`) and SAFE measures (`src/xaitruth/safe_metrics.py`)

- Interventional SHAP.
- Conditional SHAP with the Gaussian approach (Aas, Jullum & Løland, 2021).
- Permutation importance.
- Shapley–Lorenz (Giudici & Raffinetti, 2021).
- RGA (Giudici & Raffinetti, 2025) and RGE (Babaei, Giudici & Raffinetti, 2025).
- Bootstrap stability of importance rankings.

### Metrics against the truth (`src/xaitruth/metrics.py`)

- **Global:** Spearman/Kendall rank agreement, driver recall@k, **null mass** (the share of importance given to no-effect features), sign agreement.
- **Local:** median relative error, median per-borrower correlation, **reason-code agreement** (Jaccard of top-3 risk-increasing features).
- **Shape:** normalised L2 error of effect curves.

### Experiment grid (`configs/grid.yaml`)

3 scenarios × ρ ∈ {0, 0.4, 0.8} × n ∈ {5k, 20k, 100k} × default rate ∈ {2 %, 8 %}, with 30 replications per cell.

---

## How to run

```bash
pip install -r requirements.txt
pip install -e .
python -m pytest                              # checks the answer key itself (16 tests)
python scripts/01_readme_figures.py           # Figures 1 and 2 above
python scripts/02_run_grid.py --quick         # tiny pilot, about 1 minute
python scripts/02_run_grid.py --jobs 8        # full grid (hours; use the PC)
```

## Repository layout

```
configs/grid.yaml          simulation grid
src/xaitruth/
  dgp.py                   known true default process
  truth.py                 exact interventional + conditional Shapley truth
  models.py                scorecard, GBM, neural network
  explain.py               SHAP (interventional, conditional), permutation importance, Shapley-Lorenz
  safe_metrics.py          RGA, RGE, Lorenz Zonoid (SAFE AI)
  metrics.py               comparison with the truth
scripts/
  01_readme_figures.py     Figures 1-2
  02_run_grid.py           main experiment -> results/raw/*.csv
tests/                     correctness of the truth and a smoke test of the pipeline
docs/PAPER_PLAN.md         research questions, design, figures, journals
docs/figures/              README figures
manuscript/                LaTeX manuscript
```

## Status (14 Dec 2026)

- Exact truth, models, explainers and metrics are implemented, and all tests pass.
- The quick pilot runs end to end. **First observation:** for a binary default outcome, RGA equals AUC exactly.
- Next: the full grid, Figures 3–10, then the manuscript draft for Prof. Paolo Giudici (University of Pavia), who has offered to read it and advise on the journal.

## License

The code is released under the MIT License (see `LICENSE`).
