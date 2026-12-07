
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
EXPERIMENTS = ROOT / "experiments"

for folder in [MODELS, REPORTS, EXPERIMENTS]:
    folder.mkdir(exist_ok=True)

RANDOM_STATE = 42
TARGET = "cancelled"


def add_time_features(df):
    df = df.copy()
    timestamp = pd.to_datetime(df["order_ts"], errors="coerce")

    df["order_hour"] = timestamp.dt.hour
    df["order_dayofweek"] = timestamp.dt.dayofweek
    df["order_month"] = timestamp.dt.month
    df["is_weekend"] = (timestamp.dt.dayofweek >= 5).astype(float)
    df["is_peak_hour"] = timestamp.dt.hour.isin([12, 13, 19, 20, 21]).astype(float)

    return df.drop(columns=["order_ts"], errors="ignore")


def build_preprocessor(X):
    categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical = X.select_dtypes(include=["number", "bool"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numerical),
        ("categorical", categorical_pipeline, categorical),
    ])

    return preprocessor, numerical, categorical


def evaluate(y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
    }


def main():
    started = time.time()

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    train = add_time_features(train)
    test = add_time_features(test)

    # Remove target-derived, post-outcome and identifier columns.
    excluded = [
        TARGET,
        "refund_issued",
        "delivery_time_min",
        "order_id",
        "customer_id",
        "restaurant_id",
    ]

    X = train.drop(columns=excluded, errors="ignore")
    y = train[TARGET].astype(int)

    X_test = test.drop(columns=excluded, errors="ignore")
    y_test = test[TARGET].astype(int)

    # Validation is drawn only from training data.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    preprocessor, numerical, categorical = build_preprocessor(X_fit)

    X_fit_processed = preprocessor.fit_transform(X_fit)
    X_val_processed = preprocessor.transform(X_val)

    negative = int((y_fit == 0).sum())
    positive = int((y_fit == 1).sum())
    scale_pos_weight = negative / positive

    print("Training rows:", len(X_fit))
    print("Validation rows:", len(X_val))
    print("Positive training rows:", positive)
    print("Negative training rows:", negative)
    print("Scale pos weight:", round(scale_pos_weight, 3))
    print("Numeric features:", numerical)
    print("Categorical features:", categorical)

    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    results = []
    fitted_models = {}

    for name, model in models.items():
        print(f"\nTraining: {name}")

        model.fit(X_fit_processed, y_fit)

        probabilities = model.predict_proba(X_val_processed)[:, 1]
        metrics = evaluate(y_val, probabilities)

        results.append({
            "model": name,
            **metrics,
        })
        fitted_models[name] = model

        print(json.dumps(metrics, indent=2))

    leaderboard = pd.DataFrame(results).sort_values(
        by="pr_auc",
        ascending=False,
    )

    leaderboard.to_csv(
        EXPERIMENTS / "partB2_cancellation_leaderboard.csv",
        index=False,
    )

    best_name = leaderboard.iloc[0]["model"]
    best_model = fitted_models[best_name]

    print("\nVALIDATION LEADERBOARD")
    print(leaderboard.to_string(index=False))
    print("\nBest model by PR-AUC:", best_name)

    # Tune threshold using validation probabilities only.
    val_probabilities = best_model.predict_proba(X_val_processed)[:, 1]

    threshold_results = []
    for threshold in np.arange(0.10, 0.81, 0.02):
        metrics = evaluate(y_val, val_probabilities, threshold)
        threshold_results.append(metrics)

    threshold_table = pd.DataFrame(threshold_results)
    threshold_table.to_csv(
        EXPERIMENTS / "partB2_threshold_tuning.csv",
        index=False,
    )

    # Select threshold with best validation F1.
    best_threshold_row = threshold_table.loc[
        threshold_table["f1"].idxmax()
    ]
    best_threshold = float(best_threshold_row["threshold"])

    print("\nSelected validation threshold:", round(best_threshold, 3))
    print("Validation threshold metrics:")
    print(best_threshold_row.to_dict())

    # Fit the selected model on all training data.
    final_preprocessor, _, _ = build_preprocessor(X)
    X_train_processed = final_preprocessor.fit_transform(X)
    X_test_processed = final_preprocessor.transform(X_test)

    # Refit with the same model configuration.
    if best_name == "Logistic Regression":
        final_model = LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
    elif best_name == "Random Forest":
        final_model = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    else:
        final_negative = int((y == 0).sum())
        final_positive = int((y == 1).sum())
        final_model = XGBClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=final_negative / final_positive,
            objective="binary:logistic",
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )

    final_model.fit(X_train_processed, y)

    # One final evaluation on the untouched test set.
    test_probabilities = final_model.predict_proba(X_test_processed)[:, 1]
    test_metrics = evaluate(
        y_test,
        test_probabilities,
        best_threshold,
    )

    test_predictions = (test_probabilities >= best_threshold).astype(int)

    print("\nFINAL TEST METRICS")
    print(json.dumps(test_metrics, indent=2))

    print("\nTEST CONFUSION MATRIX")
    print(confusion_matrix(y_test, test_predictions))

    print("\nTEST CLASSIFICATION REPORT")
    print(classification_report(y_test, test_predictions, zero_division=0))

    artifact = {
        "preprocessor": final_preprocessor,
        "model": final_model,
        "threshold": best_threshold,
        "model_name": best_name,
        "features": X.columns.tolist(),
    }

    model_path = MODELS / "cancellation_model.joblib"
    joblib.dump(artifact, model_path)

    report = {
        "model": best_name,
        "training_rows": int(len(X)),
        "validation_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "training_cancellation_rate": float(y.mean()),
        "selected_threshold": best_threshold,
        "validation_metrics": best_threshold_row.to_dict(),
        "test_metrics": test_metrics,
        "confusion_matrix": confusion_matrix(
            y_test,
            test_predictions,
        ).tolist(),
        "feature_count": int(X.shape[1]),
        "elapsed_seconds": round(time.time() - started, 2),
    }

    with open(REPORTS / "partB2_cancellation_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\nSaved model:", model_path)
    print("Model size MB:", round(model_path.stat().st_size / (1024 * 1024), 3))
    print("Saved leaderboard:", EXPERIMENTS / "partB2_cancellation_leaderboard.csv")
    print("Saved threshold results:", EXPERIMENTS / "partB2_threshold_tuning.csv")
    print("Saved report:", REPORTS / "partB2_cancellation_report.json")


if __name__ == "__main__":
    main()
