from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.train import NUMERIC, TARGET, best_threshold, categorical_columns, load_clean, make_pipeline

ROOT = Path(__file__).resolve().parents[1]
CATS = {
    "gender": ["Male", "Female"], "Partner": ["Yes", "No"], "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"], "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"], "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"], "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"], "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"], "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
}


@pytest.fixture
def telco_csv(tmp_path):
    """Synthetic file with the exact schema (and the blank TotalCharges quirk) of the Kaggle dataset."""
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({c: rng.choice(v, n) for c, v in CATS.items()})
    df.insert(0, "customerID", [f"C{i:04d}" for i in range(n)])
    df["SeniorCitizen"] = rng.integers(0, 2, n)
    df["tenure"] = rng.integers(0, 73, n)
    df["MonthlyCharges"] = rng.uniform(18, 120, n).round(2)
    df["TotalCharges"] = np.where(df.tenure == 0, " ", (df.MonthlyCharges * df.tenure).round(2).astype(str))
    risk = (df.Contract == "Month-to-month") * 1.5 - df.tenure * 0.03
    df["Churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-risk)), "Yes", "No")
    path = tmp_path / "telco.csv"
    df.to_csv(path, index=False)
    return path


def test_blank_total_charges_become_zero(telco_csv):
    df = load_clean(telco_csv)
    raw = pd.read_csv(telco_csv)
    blanks = raw["TotalCharges"].astype(str).str.strip() == ""
    assert blanks.any()
    assert (df.loc[blanks.values, "TotalCharges"] == 0).all()
    assert df["TotalCharges"].dtype.kind == "f"


def test_target_is_binary_and_id_dropped(telco_csv):
    df = load_clean(telco_csv)
    assert set(df[TARGET]) <= {0, 1}
    assert "customerID" not in df.columns
    assert set(df["SeniorCitizen"]) <= {"Yes", "No"}


def test_pipeline_handles_unseen_categories(telco_csv):
    df = load_clean(telco_csv)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    pipe = make_pipeline(LogisticRegression(max_iter=1000), categorical_columns(df)).fit(X, y)
    new = X.head(3).copy()
    new["PaymentMethod"] = "Pix"  # category never seen in training
    proba = pipe.predict_proba(new)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_numeric_columns_are_not_one_hot_encoded(telco_csv):
    df = load_clean(telco_csv)
    assert not set(NUMERIC) & set(categorical_columns(df))


def test_best_threshold_reaches_target_recall():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.6, 0.3, 0.7, 0.2, 0.1, 0.05])
    t = best_threshold(y, p, min_recall=0.75)
    assert ((p >= t)[y == 1]).mean() >= 0.75
    assert t == 0.6  # highest threshold that still catches 3 of 4 churners


def test_saved_model_loads_and_scores():
    import joblib
    bundle = joblib.load(ROOT / "models" / "churn_model.joblib")
    assert {"pipeline", "threshold", "model_name"} <= set(bundle)
    row = pd.DataFrame([{**{c: v[0] for c, v in CATS.items()}, "SeniorCitizen": "No", "tenure": 2,
                         "MonthlyCharges": 90.0, "TotalCharges": 180.0}])
    p = bundle["pipeline"].predict_proba(row)[:, 1][0]
    assert 0 <= p <= 1


def test_streamlit_app_runs_without_errors():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.metric[0].label == "Churn probability"
