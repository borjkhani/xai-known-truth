# Paper plan: do credit-risk explanations recover the true drivers of default?

**Working title.** *Right score, wrong reasons? A known-truth test of whether Shapley explanations of credit-risk models recover the drivers of default*

**Authors.** Mehdi Borjkhani, PhD (Independent Researcher, Warsaw, Poland); Hadi Borjkhani (Independent Researcher, Berlin, Germany).
**Advice (not authorship).** Prof. Paolo Giudici (University of Pavia) has offered to read the draft and advise on where to submit.
**AI statement.** "AI tools were used in preparing the manuscript."

---

## 1. The idea in plain words

Banks now use machine-learning models to decide who gets a loan. Regulators and customers ask *why* a model said no, and the usual answer comes from SHAP (Shapley values). SHAP gives each characteristic, such as income or debt, a share of the blame. But on real data nobody knows the true reasons for default, so nobody can check whether those shares are right.

We fix that by building loan portfolios where **we write the true rule ourselves**. Then we train the usual bank models, ask SHAP and similar tools to explain them, and grade the explanations against the answer key. We also check whether the numbers validators use day to day (accuracy, and Giudici's SAFE AI explainability measures) point to the model whose explanations are actually right.

## 2. The idea scientifically

We run a Monte Carlo study with a known data-generating process (DGP): a Gaussian-copula feature vector with realistic credit marginals, and a true log-odds made of linear or nonlinear main effects plus pairwise interactions. Because the true log-odds is additive in at most pairwise terms, its interventional Shapley values have a closed form, so the ground truth is exact rather than estimated. Its conditional (observational) Shapley values come from the exact copula conditional law. Explanations of fitted scorecard, gradient-boosting and neural-network models are scored against both keys. Following Chen et al. (2020), the two keys answer different questions: *true to the model* versus *true to the data*. We also separate **model error** (the fitted model learned the wrong function) from **explainer error** (the estimator mis-attributes a correct function) by explaining an oracle that equals the true model.

## 3. Research questions

- **RQ1, recovery.** Do SHAP explanations of each model recover the true drivers: the set, the ranking, the direction, the shape and each borrower's attributions?
- **RQ2, what breaks it.** How do feature correlation, nonlinearity, interactions, sample size and default rate degrade recovery? When do correlated look-alike ("proxy") features take the blame?
- **RQ3, whose fault.** Is the error in the model or in the explainer? We compare explaining the fitted model with explaining the true model through the same explainer.
- **RQ4, can a validator tell.** Do truth-free measures (AUC/RGA and Brier for accuracy; RGE, Shapley–Lorenz and bootstrap stability for explainability) rank models in the same order as true explanation fidelity? If the most accurate model is not the best-explained one, an accuracy-only validation can choose wrong explanations.
- **RQ5, the customer.** Do adverse-action reason codes (each borrower's top-3 risk-increasing features) match the true top-3 reasons?

## 4. Simulation design

**Features (12).** Eight true drivers: income, debt-to-income, revolving utilisation, past delinquencies, credit age, loan-to-value, inquiries, employment tenure. Four null features with **no** effect on default: three proxies (savings ratio, number of accounts, card balance), each correlated with one driver, and one independent noise variable.

**Dependence.** Gaussian copula with Σ(ρ) = I + ρA, where A is a fixed sign/weight pattern (proxy links 0.9; economic links ±0.3–0.5). Marginals: lognormal income, beta ratios, Poisson counts, gamma durations.

**True default process (3 scenarios).**
- *Linear*: logit additive and linear in every driver.
- *Nonlinear*: convex DTI above 0.40, a utilisation threshold at 0.70, concave delinquencies and saturating credit age.
- *Interaction*: the nonlinear terms plus DTI × LTV and utilisation × delinquencies.
The intercept is calibrated by bisection to hit the target default rate exactly.

**Grid.** Scenario {linear, nonlinear, interaction} × ρ {0, 0.4, 0.8} × n_train {5k, 20k, 100k} × default rate {2 %, 8 %} = 54 cells, with 30 replications each (1,620 portfolios). Each replication has a fresh 20k test portfolio; local metrics use 1,000 borrowers (interventional) and 200 borrowers (conditional).

**Already verified (tests/).** Σ is positive definite up to ρ = 0.8. The default rate is calibrated to within ±0.4 pp. True interventional SHAP is exactly additive and exactly zero on null features. Conditional SHAP is efficient and gives proxies non-zero credit when correlated. Scorecard SHAP is exactly additive.

## 5. Models

| Model | Specification | How its SHAP is computed |
|---|---|---|
| Logistic scorecard | 10 quantile bins → Weight of Evidence → L2 logistic regression | exact (the model is additive) |
| Gradient boosting | XGBoost (hist), depth 4, lr 0.03, early stopping | TreeSHAP, interventional (exact for trees) |
| Neural network | standardised inputs → MLP (64, 32), ReLU, Adam, early stopping | permutation explainer (estimated) |
| Oracle | the true model itself | the same explainers, which isolates explainer error |

All explanations are on the **log-odds** scale, the scale of the truth.

## 6. Explanation methods

1. **Interventional SHAP**, the standard practice (marginal masker).
2. **Conditional SHAP, Gaussian approach** (Aas, Jullum & Løland, 2021). The validator does not know the copula and fits a normal. This approach can sample impossible borrowers, such as negative income, which the code clips and which the paper will report.
3. **Permutation feature importance**: the increase in log loss when a column is shuffled.
4. **Shapley–Lorenz** (Giudici & Raffinetti, 2021): a Shapley decomposition of the Lorenz Zonoid of predicted PDs.
5. **RGE**, Rank Graduation Explainability (Babaei, Giudici & Raffinetti, 2025): 1 − RGA(ŷ, ŷ₋ₖ), using refit and mask variants.

## 7. Ground-truth metrics

- **Global:** Spearman and Kendall rank agreement with true importance; driver recall@5; **null mass**, the share of importance given to no-effect features (the "blame the proxy" measure); sign agreement.
- **Local:** median relative error ‖φ − φ*‖/‖φ*‖; median per-borrower correlation; **reason-code agreement**, the Jaccard overlap of the top-3 risk-increasing features.
- **Shape:** normalised L2 distance between estimated and true effect curves (from SHAP dependence and ALE).
- **Decomposition:** total error = error(explainer on fitted model) vs error(explainer on oracle).
- **Accuracy (truth-free):** AUC, RGA, Brier, log loss, and calibration against the true PD.
- **Explainability (truth-free):** RGE, Shapley–Lorenz, and bootstrap stability (Kendall τ of importance across refits).
- **Agreement test (RQ4):** within each cell, rank correlation between each truth-free measure and true fidelity across models and replications, plus the "wrong-pick rate": how often the model with the best accuracy (or RGE) is not the one with the best true fidelity.

**Pilot note (14 Dec 2026).** With a binary default outcome, RGA equals AUC exactly in our runs. This matches RGA being a generalisation of AUROC, so RGA adds nothing for binary PD ranking and its value shows up in RGE and in continuous targets (LGD, EAD). The paper should say this explicitly and ask Prof. Giudici how he would like it framed.

## 8. Figures (main text)

1. **Concept flowchart:** known truth → simulated portfolio → three models → explanations → grade against truth, with a truth-free branch to the SAFE measures. *(done: docs/figures/pipeline.png)*
2. **The answer key:** the correlation matrix, the true effect shapes, and true importance under the two keys. *(done: docs/figures/true_dgp.png)*
3. **Accuracy:** grouped bars of AUC/RGA and Brier by model × scenario, with the oracle as a hatched reference.
4. **Global recovery:** true vs estimated importance per model at ρ = 0 and ρ = 0.8, with proxies highlighted.
5. **Fidelity map:** a heatmap of rank agreement across ρ × scenario × model × n.
6. **Blame the proxy:** null mass vs ρ for each model and explainer.
7. **Model vs explainer error:** stacked bars of the decomposition.
8. **Can a validator tell?** Scatter of truth-free measures against true fidelity, with the wrong-pick rate.
9. **Reason codes:** per-borrower top-3 agreement, with an example applicant's waterfall against the truth.
10. **Shapes:** estimated vs true curves for DTI and utilisation (threshold recovery).

## 9. Target journals (no APC: subscription/hybrid route)

1. **Computational Economics** (Springer, hybrid). It published Bussmann, Giudici, Marinelli & Papenbrock (2021) on Shapley explanations in credit risk management, so the fit is direct.
2. **Expert Systems with Applications** (Elsevier, hybrid). It is home to Shapley–Lorenz XAI (Giudici & Raffinetti, 2021) and the Rank Graduation Box (Babaei, Giudici & Raffinetti, 2025). It has a high profile, but desk rejection is common.
3. **Advances in Data Analysis and Classification** (Springer, hybrid). It published the RGA paper (Giudici & Raffinetti, 2025) and suits the stronger-methods version.

Not *The Journal of Credit Risk*: on 14 Dec 2026 it desk-rejected our PD-validation paper (MS-5881) as a benchmark on public data that says little about what drives default. This paper answers exactly that question, but a simulation study suits the journals above better.
To ask Prof. Giudici: which of 1–3, and whether RGE should be computed by refitting or masking.

## 10. Key references (verified)

- Lundberg, S. M. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 30*.
- Chen, H., Janizek, J. D., Lundberg, S. & Lee, S.-I. (2020). True to the model or true to the data? arXiv:2006.16234.
- Aas, K., Jullum, M. & Løland, A. (2021). Explaining individual predictions when features are dependent. *Artificial Intelligence* 298, 103502.
- Bussmann, N., Giudici, P., Marinelli, D. & Papenbrock, J. (2021). Explainable machine learning in credit risk management. *Computational Economics* 57(1), 203–216.
- Giudici, P. & Raffinetti, E. (2021). Shapley-Lorenz eXplainable Artificial Intelligence. *Expert Systems with Applications* 167, 114104.
- Giudici, P. & Raffinetti, E. (2025). RGA: a unified measure of predictive accuracy. *Advances in Data Analysis and Classification* 19. doi:10.1007/s11634-023-00574-2
- Babaei, G., Giudici, P. & Raffinetti, E. (2025). A rank graduation box for SAFE AI. *Expert Systems with Applications* 259, 125239.
- Giudici, P. & Kolesnikov, V. (2026). SAFE AI metrics: an integrated approach. *Machine Learning with Applications* 23, 100821.

(Lundberg & Lee and Aas et al. are given from memory and will be checked again before submission.)

## 11. Work plan

| Step | What | Where |
|---|---|---|
| 1 | Plan, repo, exact truth, tests | done (14 Dec) |
| 2 | Pilot grid (1 rep per cell), then tuning of runtime | `scripts/02_run_grid.py --quick` |
| 3 | Full grid, 1,620 portfolios | PC (GPU workstation) or overnight on the laptop |
| 4 | Figures 3–10 | `scripts/03_make_figures.py` |
| 5 | Manuscript draft | `manuscript/main.tex` |
| 6 | Send draft to Prof. Giudici; choose a journal | email |
