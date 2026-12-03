"""Train, compare and save churn classification models.

Usage:
    python -m src.train
Outputs:
    models/churn_model.joblib     best pipeline + chosen threshold
    reports/metrics.json          CV and test metrics for every model
    images/*.png                  ROC curve, confusion matrix, feature importance
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODELS, REPORTS, IMAGES = ROOT / "models", ROOT / "reports", ROOT / "images"

TARGET = "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
SEED = 42


def load_clean(path: Path = RAW) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download from "
                                "https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
    df = pd.read_csv(path)
    # TotalCharges comes as text; blanks are customers with tenure 0 (never billed)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce").fillna(0.0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df.drop(columns=["customerID"])


def categorical_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NUMERIC + [TARGET]]


def make_pipeline(model, cat_cols: list[str]) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    return Pipeline([("prep", pre), ("model", model)])


CANDIDATES = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                            class_weight="balanced", random_state=SEED, n_jobs=-1),
    "Gradient Boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                                        class_weight="balanced", random_state=SEED),
}


def best_threshold(y_true, proba, min_recall: float = 0.75) -> float:
    """Highest threshold that still catches `min_recall` of churners (business choice:
    missing a churner costs more than a wasted retention offer)."""
    for t in np.arange(0.9, 0.05, -0.01):
        if recall_score(y_true, proba >= t) >= min_recall:
            return round(float(t), 2)
    return 0.5


def main() -> None:
    for d in (MODELS, REPORTS, IMAGES):
        d.mkdir(exist_ok=True)

    df = load_clean()
    cat_cols = categorical_columns(df)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Rows: {len(df):,} | churn rate: {y.mean():.1%}")

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    metrics, fitted = {}, {}
    for name, model in CANDIDATES.items():
        pipe = make_pipeline(model, cat_cols)
        auc_cv = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = proba >= 0.5
        metrics[name] = {
            "cv_roc_auc_mean": round(auc_cv.mean(), 4), "cv_roc_auc_std": round(auc_cv.std(), 4),
            "test_roc_auc": round(roc_auc_score(y_te, proba), 4),
            "test_recall@0.5": round(recall_score(y_te, pred), 4),
            "test_precision@0.5": round(precision_score(y_te, pred), 4),
            "test_f1@0.5": round(f1_score(y_te, pred), 4),
        }
        fitted[name] = pipe
        print(f"{name:<20} CV AUC {auc_cv.mean():.3f} ± {auc_cv.std():.3f} | test AUC {metrics[name]['test_roc_auc']:.3f}")

    best_name = max(metrics, key=lambda n: metrics[n]["cv_roc_auc_mean"])
    best = fitted[best_name]
    # threshold chosen on out-of-fold training predictions (never on the test set)
    oof = cross_val_predict(make_pipeline(CANDIDATES[best_name], cat_cols), X_tr, y_tr, cv=cv,
                            method="predict_proba")[:, 1]
    thr = best_threshold(y_tr, oof)
    proba = best.predict_proba(X_te)[:, 1]
    pred = proba >= thr
    metrics["_selected"] = {"model": best_name, "threshold": thr,
                            "recall": round(recall_score(y_te, pred), 4),
                            "precision": round(precision_score(y_te, pred), 4)}
    print(f"\nSelected: {best_name} | threshold {thr} -> recall {metrics['_selected']['recall']:.2f}, "
          f"precision {metrics['_selected']['precision']:.2f}")

    # ---- plots
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, pipe in fitted.items():
        RocCurveDisplay.from_estimator(pipe, X_te, y_te, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC curve - test set")
    fig.tight_layout(); fig.savefig(IMAGES / "roc_curve.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=["Stay", "Churn"], ax=ax, colorbar=False)
    ax.set_title(f"{best_name} (threshold {thr})")
    fig.tight_layout(); fig.savefig(IMAGES / "confusion_matrix.png", dpi=120); plt.close(fig)

    imp = permutation_importance(best, X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=SEED)
    imp_s = pd.Series(imp.importances_mean, index=X_te.columns).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6, 4))
    imp_s.plot.barh(ax=ax); ax.set_title("Top 10 drivers (permutation importance, Δ AUC)")
    fig.tight_layout(); fig.savefig(IMAGES / "feature_importance.png", dpi=120); plt.close(fig)

    # ---- churn by contract (business insight)
    contract = df.groupby("Contract")[TARGET].mean().round(3).to_dict()
    metrics["_insights"] = {"churn_rate_overall": round(y.mean(), 3), "churn_rate_by_contract": contract,
                            "top_drivers": imp_s.sort_values(ascending=False).round(4).to_dict()}

    joblib.dump({"pipeline": best, "threshold": thr, "model_name": best_name}, MODELS / "churn_model.joblib")
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Model saved to {MODELS / 'churn_model.joblib'}")


if __name__ == "__main__":
    main()
