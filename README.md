# Customer Churn Predictive Model

[![ci](https://github.com/VasilenData/customer-churn-model/actions/workflows/ci.yml/badge.svg)](https://github.com/VasilenData/customer-churn-model/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE) ![Python 3.11](https://img.shields.io/badge/python-3.11-3670A0.svg)

**A churn-risk model that ranks telecom subscribers so a retention team can focus outreach on customers most likely to leave.**

[Corrected evaluation](outputs/nested-logistic-20261111/report.json) · [IBM sample dataset](https://github.com/IBM/telco-customer-churn-on-icp4d) · [Full evidence](docs/DETAILS.md)

## Result

- The corrected nested logistic run reports test ROC-AUC **0.8446** and Brier **0.1363** on **1,409** held-out sample customers, with **5,634** training customers. It uses a previously inspected random split, not a new blind or temporal test.
- Training out-of-fold predictions select threshold **0.2946**, contacting **547** held-out customers under the stated assumptions. This OOF utility is not an unbiased policy estimate.
- The historical class-weighted forest reported **77.8%** recall on churners. This result predates the corrected nested procedure; the corrected multi-family comparison has not been rerun.

## Run it

```bash
git clone https://github.com/VasilenData/customer-churn-model.git
cd customer-churn-model
pip install -r requirements.txt
pytest -q
python src/nested_demo.py --out outputs/my-new-nested-run
```

## Decisions

1. **Prioritize churn recall.** Class weighting favors catching more churners over maximizing accuracy, because missing churners is the costlier error in the stated retention scenario.
2. **Fit the decision threshold on training out-of-fold predictions.** This keeps test labels out of threshold selection, but the policy still depends on illustrative business assumptions.
3. **Cross-fit model selection and calibration.** Each held-out customer's probability is produced without that customer in its selection, tuning, or calibration. The corrected demonstration evaluates logistic candidates only, so the corrected multi-family comparison remains incomplete.

## Limits

- The model uses a public IBM sample dataset, not real production data.
- Metrics use one previously inspected fixed random split. This is not a new blind or temporal assessment, and the committed report does not quantify sensitivity across seeds.
- Historical forest and model-comparison results predate the corrected nested procedure. The corrected multi-family forest comparison has not been rerun.
- Offer costs and success rates are assumed, not measured. Monetary utility is illustrative, not realized savings or a treatment effect; OOF utility is not an unbiased policy estimate.

More: [Full evidence](docs/DETAILS.md) · [Nested evaluation report](outputs/nested-logistic-20261111/report.json) · [ROC curve](outputs/roc_curve.png) · [Feature importance](outputs/feature_importance.png)

**Stack:** Python · Pandas · Scikit-Learn · Matplotlib

Built by [Vasilen Kanchev](https://vasilendata.github.io) · [LinkedIn](https://www.linkedin.com/in/vasilenkanchev/) · [MIT License](LICENSE)
