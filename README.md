# Bias Audit of a Hiring / Loan Decision Algorithm (UCI Adult Income)

A fairness audit of a binary decision classifier using **IBM AI Fairness 360 (AIF360)** and **SHAP**. The project measures demographic disparities, applies two bias-mitigation techniques, and explains individual decisions in plain terms.

## Overview

Automated hiring and lending models can produce unequal outcomes even when the protected attribute is removed from the inputs. This project audits a logistic regression classifier trained on real census data and walks through a complete audit pipeline:

1. Measure bias with **demographic parity** and **equalized odds** metrics.
2. Reduce bias with **Reweighing** (pre-processing).
3. Reduce bias with **Equalized Odds post-processing**.
4. Explain individual decisions with **SHAP**.

## Dataset

**UCI Adult Income (1994 Census)** — 45,222 records after removing rows with missing values.

| Role | Column | Description |
|---|---|---|
| Protected attribute | `sex_binary` | 1 = Male (privileged), 0 = Female (unprivileged) |
| Label | `income_high` | 1 = income > $50K (favorable outcome) |
| Features | `age`, `education_num`, `hours_per_week`, `capital_gain`, `capital_loss` | Numeric predictors |
| Suspected proxy | `married` | 1 = married-civilian-spouse |

`sex` is **excluded** from the model's inputs ("fairness through unawareness"), so the audit tests whether that is enough.

> **Note:** Adult Income is a standard benchmark, not a real hiring or lending log. The label (income > $50K) stands in for a favorable decision such as "shortlisted" or "approved".

## Pipeline

| Step | What it does |
|---|---|
| 1. Load data | Downloads the dataset (UCI server, with GitHub mirrors as fallback), cleans it, builds the label, protected attribute, and proxy feature |
| 2. Baseline model | Stratified 70/30 split, standard scaling, logistic regression without the protected attribute |
| 3. Bias metrics | Statistical Parity Difference, Disparate Impact, Equal Opportunity Difference, Average Odds Difference, False Positive Rate Difference |
| 4. Reweighing | Computes sample weights that make the label independent of sex in the training data, then retrains |
| 5. Equalized Odds post-processing | Fits on one half of the test set, evaluates on the other half |
| 6. SHAP explanations | Global importance (bar and beeswarm plots) and a waterfall plot for one individual decision |
| 7. Proxy and summary | Compares the proxy feature across groups and tabulates all model variants |

## Results

Historical favorable-outcome rates: **31.3% for men vs 11.4% for women**.

| Model | Accuracy | Stat. Parity Diff | Disparate Impact | Equal Opp. Diff | Avg. Odds Diff |
|---|---|---|---|---|---|
| Baseline (full test set) | 0.838 | -0.197 | 0.245 | -0.147 | -0.121 |
| + Reweighing (full test set) | 0.839 | -0.186 | 0.258 | -0.135 | -0.110 |
| Baseline (evaluation half) | 0.837 | -0.193 | 0.252 | -0.146 | -0.119 |
| + Equalized Odds (evaluation half) | 0.800 | -0.074 | 0.652 | 0.003 | 0.003 |

Equalized Odds rows are measured on a held-out half of the test set, so compare them with the "evaluation half" baseline, not the full-test-set rows.

### Key findings

- **Removing `sex` did not make the model fair.** The baseline model is more biased than the historical labels on disparate impact (0.245 vs 0.364), because it rarely predicts the favorable outcome for the lower-base-rate group.
- **`married` acts as a strong proxy for sex** and is one of the most influential features in the SHAP analysis.
- **Reweighing barely improved the model.** It makes the training data independent of sex, but the model can still separate the groups through proxy features.
- **Equalized Odds post-processing worked best** for error-rate parity, at a cost of about 3.7 points of accuracy.
- **Disparate impact remains below 0.8** (the four-fifths rule threshold) even after post-processing. The two groups have different base rates, so demographic parity and equalized odds cannot both be fully satisfied. Choosing which to prioritize is a policy decision, not only a modeling one.

## How to Run

### Google Colab or Jupyter

1. Open `Adult_Income_Fairness_Audit_Code_Only.ipynb`.
2. Run the cells from top to bottom. The first cell installs the dependencies and the notebook downloads the dataset automatically (internet access required).
3. If you get a `ModuleNotFoundError` after the install cell, restart the session and run all cells again.

### Requirements

```
aif360
shap
scikit-learn
pandas
matplotlib
```

Install manually with:

```bash
pip install aif360 shap scikit-learn pandas matplotlib
```

AIF360 may print warnings about optional packages (TensorFlow, fairlearn). They are not used by this pipeline and can be ignored.

## Repository Contents

```
├── Adult_Income_Fairness_Audit_Code_Only.ipynb   # Full audit pipeline
└── README.md
```

## Limitations

- Adult Income is a 1994 census sample, and income > $50K is a proxy outcome rather than an actual hiring or lending decision.
- Only a binary sex attribute is audited. The same code can be extended to `race` or to intersectional groups.
- Results use a single train/test split. Repeated splits or bootstrap confidence intervals would give firmer conclusions.
- Reweighing and Equalized Odds are evaluated as separate mitigation branches, not combined.

## References

- Kamiran, F., & Calders, T. (2012). *Data preprocessing techniques for classification without discrimination.*
- Hardt, M., Price, E., & Srebro, N. (2016). *Equality of opportunity in supervised learning.*
- Bellamy, R. et al. (2018). *AI Fairness 360: An extensible toolkit for detecting, understanding, and mitigating unwanted algorithmic bias.*
- Lundberg, S., & Lee, S.-I. (2017). *A unified approach to interpreting model predictions* (SHAP).
