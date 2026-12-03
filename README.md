# 📉 Customer Churn Prediction + Risk Scoring App

[![tests](https://github.com/Gbllgh/customer-churn-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/Gbllgh/customer-churn-prediction/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

> Classification model that flags telecom customers likely to cancel, with a threshold tuned for the business, explainable drivers, and a **live Streamlit app** for single or batch scoring.

▶️ **Run the app locally:** `streamlit run app/app.py` (see [How to Run](#️-how-to-run)).

![app](images/app_screenshot.png)

## 📌 Business Problem
Keeping a customer is cheaper than winning a new one. The retention team can only contact a limited number of customers each month, so they need a ranked list of who is most likely to leave, and why.

## 📊 Data
[IBM Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers of a fictional telecom company, 21 columns (demographics, services, contract, billing). Target `Churn` is imbalanced (~26% churn).

Data issue handled: `TotalCharges` is stored as text and has 11 blanks. These are customers with tenure 0 who were never billed, so they are set to 0 rather than dropped.

## 🔍 Approach
1. **Cleaning and EDA**: churn by contract, tenure, payment method, services
2. **scikit-learn Pipeline**: scaling + one-hot encoding inside the pipeline (no leakage, deployable as one object)
3. **Models compared** with stratified 5-fold CV (ROC-AUC): Logistic Regression, Random Forest, Gradient Boosting
4. **Class imbalance**: `class_weight="balanced"`
5. **Business threshold**: the highest threshold that still catches ≥ 75% of churners, chosen on out-of-fold training predictions (never on the test set)
6. **Explainability**: permutation importance on the test set
7. **Deployment**: Streamlit app (single customer form + CSV batch scoring)

## ✅ Results
| Model | CV ROC-AUC | Test ROC-AUC | Recall @0.5 | Precision @0.5 |
|---|---|---|---|---|
| **Logistic Regression** | **0.846 ± 0.012** | **0.842** | 0.78 | 0.50 |
| Random Forest | 0.845 ± 0.009 | 0.841 | 0.77 | 0.53 |
| Gradient Boosting | 0.834 ± 0.007 | 0.833 | 0.74 | 0.54 |

Selected: **Logistic Regression** at threshold **0.56**, which catches **75% of churners with 53% precision**: roughly one in two customers contacted would really have left.

The simplest model won. The three are within ~0.01 AUC, so the more interpretable and faster model is the right choice for a retention team.

![ROC](images/roc_curve.png) ![drivers](images/feature_importance.png)
![confusion matrix](images/confusion_matrix.png)

**Insights**
| Segment | Churn rate |
|---|---|
| Month-to-month contract | **42.7%** |
| One-year contract | 11.3% |
| Two-year contract | 2.8% |
| Tenure 0–12 months | **47.4%** |
| Tenure 49–72 months | 9.5% |
| Fiber optic internet | 41.9% (vs 19.0% DSL) |
| Electronic check payment | 45.3% (vs ~15–17% automatic payments) |

- **Tenure is by far the strongest driver**: almost half of new customers leave within the first year
- Fiber customers churn twice as much as DSL. This is worth investigating as a price or service-quality problem.

**Recommendations:** (1) an onboarding programme for the first 12 months; (2) incentives to move month-to-month customers to annual contracts; (3) push automatic payment, because electronic-check customers churn ~3× more.

## 🧪 Tests & Reproducibility
- `pytest` runs 7 tests on a synthetic Telco-shaped dataset: cleaning of blank `TotalCharges`, target encoding, unseen categories at prediction time, threshold selection, loading the saved model, and a smoke test of the Streamlit app (`streamlit.testing.AppTest`).
- GitHub Actions runs them on every push ([workflow](.github/workflows/tests.yml)).
- Retraining from a clean environment with the real data reproduces `reports/metrics.json` exactly (same model, threshold 0.56, recall 0.746).
- `scikit-learn` is pinned because `models/churn_model.joblib` is a pickled pipeline: loading it with another version is not guaranteed to work. If you change the version, retrain with `python -m src.train`.

```bash
pip install -r requirements-dev.txt
pytest -q
```

## 📁 Project Structure
```
├── app/app.py          # Streamlit app
├── src/train.py        # training, comparison, plots, model export
├── models/             # saved pipeline (.joblib)
├── reports/metrics.json
├── images/
└── data/raw/           # Kaggle CSV (not versioned)
```

## ▶️ How to Run
```bash
git clone https://github.com/Gbllgh/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put WA_Fn-UseC_-Telco-Customer-Churn.csv in data/raw/
python -m src.train
streamlit run app/app.py
```

## 🚀 Next Steps
- SHAP values per customer inside the app
- Expected-profit curve to choose the threshold from retention cost vs. customer value
- Monitor model drift with new data

## 📜 Data License
[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), a fictional dataset published by IBM as a sample. It is **not redistributed** here; download it from Kaggle. Code is MIT-licensed.

## 👤 Author
**Gustavo Ballogh**: [LinkedIn](https://www.linkedin.com/in/gustavo-ballogh/) · gustavoballogh@gmail.com
