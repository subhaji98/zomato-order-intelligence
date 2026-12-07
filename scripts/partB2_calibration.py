
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

RANDOM_STATE = 42


def add_time_features(df):
    df = df.copy()
    ts = pd.to_datetime(df["order_ts"], errors="coerce")

    df["order_hour"] = ts.dt.hour
    df["order_dayofweek"] = ts.dt.dayofweek
    df["order_month"] = ts.dt.month
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(float)
    df["is_peak_hour"] = ts.dt.hour.isin([12, 13, 19, 20, 21]).astype(float)

    return df.drop(columns=["order_ts"], errors="ignore")


def make_pipeline(X):
    categorical = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numerical = X.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numerical),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )),
    ])


def main():
    started = time.time()

    train = add_time_features(pd.read_csv(DATA / "train.csv"))
    test = add_time_features(pd.read_csv(DATA / "test.csv"))

    excluded = [
        "cancelled", "refund_issued", "delivery_time_min",
        "order_id", "customer_id", "restaurant_id",
    ]

    X = train.drop(columns=excluded, errors="ignore")
    y = train["cancelled"].astype(int)

    X_test = test.drop(columns=excluded, errors="ignore")
    y_test = test["cancelled"].astype(int)

    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Calibrate using cross-validation inside the fitting partition.
    calibration_model = CalibratedClassifierCV(
        estimator=make_pipeline(X_fit),
        method="sigmoid",
        cv=5,
    )

    calibration_model.fit(X_fit, y_fit)

    val_prob = calibration_model.predict_proba(X_val)[:, 1]

    # Choose the threshold using validation data only.
    thresholds = np.arange(0.10, 0.81, 0.01)
    threshold_rows = []

    for threshold in thresholds:
        pred = (val_prob >= threshold).astype(int)
        threshold_rows.append({
            "threshold": float(threshold),
            "precision": precision_score(y_val, pred, zero_division=0),
            "recall": recall_score(y_val, pred, zero_division=0),
            "f1": f1_score(y_val, pred, zero_division=0),
        })

    threshold_df = pd.DataFrame(threshold_rows)
    threshold_df.to_csv(
        ROOT / "experiments" / "partB2_calibrated_thresholds.csv",
        index=False,
    )

    best_row = threshold_df.loc[threshold_df["f1"].idxmax()]
    best_threshold = float(best_row["threshold"])

    # Refit the calibrated model using all training rows.
    final_model = CalibratedClassifierCV(
        estimator=make_pipeline(X),
        method="sigmoid",
        cv=5,
    )
    final_model.fit(X, y)

    # Final test evaluation.
    test_prob = final_model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= best_threshold).astype(int)

    metrics = {
        "threshold": best_threshold,
        "precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_test, test_prob)),
        "roc_auc": float(roc_auc_score(y_test, test_prob)),
        "brier_score": float(brier_score_loss(y_test, test_prob)),
        "log_loss": float(log_loss(y_test, test_prob)),
    }

    # Reliability diagram.
    observed, predicted = calibration_curve(
        y_test, test_prob, n_bins=10, strategy="quantile"
    )

    plt.figure(figsize=(7, 6))
    plt.plot(predicted, observed, marker="o", label="Calibrated model")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.xlabel("Mean predicted cancellation probability")
    plt.ylabel("Observed cancellation frequency")
    plt.title("Cancellation Probability Calibration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORTS / "partB2_calibration_plot.png", dpi=150)
    plt.close()

    artifact = {
        "model": final_model,
        "threshold": best_threshold,
        "model_name": "Calibrated Logistic Regression",
        "features": X.columns.tolist(),
        "calibration_method": "sigmoid",
    }

    joblib.dump(artifact, MODELS / "cancellation_model_calibrated.joblib")

    report = {
        "model": "Calibrated Logistic Regression",
        "method": "sigmoid",
        "validation_threshold_metrics": best_row.to_dict(),
        "test_metrics": metrics,
        "test_rows": int(len(X_test)),
        "elapsed_seconds": round(time.time() - started, 2),
    }

    with open(REPORTS / "partB2_calibration_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\nCALIBRATED MODEL TEST METRICS")
    print(json.dumps(metrics, indent=2))
    print("\nSelected validation threshold:", best_threshold)
    print("Brier score: lower is better; 0 is perfect.")
    print("Log loss: lower is better.")
    print("Saved calibrated model:", MODELS / "cancellation_model_calibrated.joblib")
    print("Saved calibration plot:", REPORTS / "partB2_calibration_plot.png")
    print("Saved calibration report:", REPORTS / "partB2_calibration_report.json")


if __name__ == "__main__":
    main()
