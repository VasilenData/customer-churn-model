# Full evidence

The README is the short version. This page keeps the previous README in full, with links adjusted for this folder.

# Customer Churn Predictive Model

[![ci](https://github.com/VasilenData/customer-churn-model/actions/workflows/ci.yml/badge.svg)](https://github.com/VasilenData/customer-churn-model/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](../LICENSE) ![Python 3.11](https://img.shields.io/badge/python-3.11-3670A0.svg)

Random Forest classifier with feature engineering that predicts which telecom subscribers will cancel. Built on the public IBM Telco Customer Churn dataset (7,043 customers, 26.5% churn).

**Stack:** Python · Pandas · Scikit-Learn · Matplotlib

**Latest verified evaluation (11 November 2026):** [Corrected nested logistic evidence](../outputs/nested-logistic-20261111/report.json) records ROC-AUC **0.8446** and Brier **0.1363** on 1,409 held-out IBM sample customers. This reuses the previously inspected random split; it is not a new blind or temporal test. The forest results below are historical and predate the corrected nested procedure; the corrected multi-family comparison has not been rerun.

**Historical forest headline:** ROC-AUC 0.84 and 78% recall on churners. A simple logistic regression scores a similar AUC to the tuned forest (0.847 vs 0.848 in cross-validation), so the extra complexity buys little; the real lever is the decision threshold (see below).

## The problem
A retention team cannot call every customer. The model ranks customers by churn risk so the team can focus on the ones most likely to leave.

## Architecture

```mermaid
flowchart LR
    A[telco_churn.csv<br/>7,043 customers] --> B[Cleaning<br/>TotalCharges fix, target encoding]
    B --> C[Feature engineering<br/>6 new features]
    C --> D[Stratified 80/20 split]
    D --> E[Pipeline: OneHotEncoder + RandomForest<br/>GridSearchCV, 5-fold, scored on ROC-AUC]
    E --> F[Held-out test set evaluation]
```

## Results (held-out test set, 1,409 customers)

| Metric | Tuned model (class-weighted) | Always predict "stay" |
|---|---|---|
| Accuracy | **76.3%** | 73.5% |
| Recall on churners | **77.8%** | 0% |
| Precision on churners | 53.7% | n/a |
| F1 (churn class) | 0.635 | n/a |
| ROC-AUC | **0.844** | 0.5 |

- Cross-validated ROC-AUC on the training set: 0.848, reported alongside the held-out score; one split does not establish robustness across populations or time.
- **Why 76% accuracy, not higher:** the model is class-weighted to catch more churners. Without weighting, accuracy rises to about 80.2% but recall on churners falls to 51.9% (same AUC of about 0.84). For retention, missing churners is the costly error, so I chose recall. The accuracy-only baseline of 73.5% shows why accuracy alone is a weak yardstick on imbalanced data.
![ROC curve](../outputs/roc_curve.png) ![Feature importance](../outputs/feature_importance.png)

- Top drivers (see `outputs/feature_importance.png`): contract type, tenure, and monthly vs. total charges.

## Model comparison, calibration and decision threshold
`python src/compare.py` compares three models on the same split, calibrates the chosen one and picks a threshold from a cost model. All numbers below are from `outputs/model_comparison.json`.

| Model | CV ROC-AUC (train, 5-fold) | Test ROC-AUC | Test recall | Test precision | Brier score |
|---|---|---|---|---|---|
| Logistic regression | 0.847 | 0.845 | 80.8% | 50.9% | 0.166 |
| Random forest (tuned) | **0.848** | 0.844 | 77.8% | 53.7% | 0.156 |
| Gradient boosting | 0.844 | 0.841 | 78.3% | 52.3% | 0.162 |

- **The three observed CV means are close** (fold standard deviation is about 0.01); no paired significance test is reported. I kept the random forest because it had the best cross-validated score, chosen on the training data and not on the test set.
- **Calibration:** isotonic calibration lowers the Brier score from 0.156 to 0.136, an improvement on this test split; it does not guarantee probability calibration under deployment shift (left chart below).
- **Permutation importance on held-out data** (drop in AUC when a feature is shuffled): `Contract` 0.022, `tenure` 0.015, `InternetService` 0.012, `is_month_to_month` 0.011.

![Calibration and threshold](../outputs/calibration_and_threshold.png)

**Choosing the threshold with a cost model.** Business assumptions are illustrative and set at the top of `src/compare.py`: an offer costs 60, keeps 25% of the churners it reaches, and a saved customer is worth 12 months of their monthly charge. With those numbers, the threshold chosen on training data (0.32) gives a test-set net value of about 32,300, versus about 28,200 at the default 0.5 and about -2,900 when contacting everyone. Recall at 0.32 is 73% with 56% precision. Change the assumptions to your own business before using the threshold.

## Feature engineering
| Feature | Idea |
|---|---|
| `n_services` | count of services a customer has (stickiness) |
| `charge_per_tenure_month` | average amount actually paid per month |
| `charge_gap` | current monthly charge minus historical average (price increases) |
| `tenure_bucket` | non-linear tenure effect (0-6, 7-12, 13-24, 25-48, 49+ months) |
| `is_month_to_month` | no-commitment contract flag |
| `auto_pay` | automatic payment method flag |

## Run it
```bash
git clone https://github.com/VasilenData/customer-churn-model.git
cd customer-churn-model
pip install -r requirements.txt
pytest -q                 # data, feature and cost-function tests
python src/train.py       # trains, prints metrics, writes outputs/metrics.json and charts (~30 s)
python src/compare.py     # corrected nested comparison; runtime depends on tuning
```

## Notes and limits
- Metrics come from one fixed split (`random_state=42`) plus 5-fold CV for tuning. Other splits may give different results; the committed report does not quantify sensitivity across seeds.
- Dataset: [IBM telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d), a sample dataset, not real production data.
- The cost model uses assumed, not measured, offer costs and success rates.
- Next steps: SHAP explanations per customer, a time-based split if dates were available, and an A/B test of the retention offer.

---
Built by [Vasilen Kanchev](https://vasilendata.github.io) · [LinkedIn](https://www.linkedin.com/in/vasilenkanchev/)

## Decision-policy checks
Threshold selection uses training out-of-fold predictions and evaluates every distinct contact set at observed probability breakpoints, plus contacting nobody. Sorting and cumulative utility replace a coarse grid that could miss the best policy (for example, between scores of 0.951 and 0.957). Customers with equal scores enter together; utility ties prefer the higher threshold and fewer contacts. A seeded exhaustive contact-mask oracle checks the optimizer and row-order invariance.

When every offer policy loses value under the illustrative assumptions, it can choose no outreach (represented by a threshold just above 1). Inputs must be aligned, finite and valid; malformed labels and invalid nonzero-tenure charges fail rather than silently changing the target/data. The policy remains a single global threshold under the stated cost assumptions, not an uplift model or an estimate of individual treatment effects.

The stored comparison numbers predate these edge-case regressions; they have not been regenerated here. Random-forest hyperparameters were selected using the training data before the comparison CV, so that CV estimate is not a fully nested model-selection estimate. Test labels are not used to select the decision threshold. The monetary values remain hypothetical, not realized savings.

## Corrected nested policy evaluation

The historical model-comparison table above predates the corrected nested procedure: it reused globally selected forest hyperparameters inside cross-validation and chose the model family outside the threshold's OOF loop. Those CV/policy-fit estimates are not an unbiased estimate of the complete selection procedure. Historical figures remain labelled here and have not been silently regenerated.

Future `src/compare.py` runs tune the forest inside each fitting partition. `src/nested.py` cross-fits **model selection and isotonic calibration together**: each outer held-out customer is excluded from all selection, tuning and calibration for their probability. Customer IDs are preserved as indices and duplicate IDs fail before splitting. Fold memberships and per-fold selections are recorded. Tests mutate held-out labels under fixed folds and verify that their own predicted probabilities do not change.

A bounded real-data run, `python src/nested_demo.py --out outputs/my-new-nested-run`, evaluates three logistic regularization settings on all 7,043 IBM sample rows. The saved [new evidence](../outputs/nested-logistic-20261111/report.json) has 5,634 training and 1,409 held-out customers: **test ROC-AUC 0.8446; Brier 0.1363**. The training OOF policy picks threshold 0.2946, contacting 547 test customers under the stated assumptions. Files retain every held-out prediction, training OOF scores, customer/fold identities, source/code/runtime hashes and an artifact manifest.

This is the previously inspected fixed random split, not a new blind or temporal assessment. OOF utility is used to fit the threshold and is not an unbiased policy estimate. Monetary utility remains illustrative, not measured savings or a treatment effect. This demonstration reruns logistic candidates only; the expensive corrected multi-family forest comparison has not been rerun. New outputs use separate names/directories to preserve the historical artifacts.
