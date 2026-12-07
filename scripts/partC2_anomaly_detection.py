
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXPERIMENTS = ROOT / "experiments"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

for folder in (EXPERIMENTS, REPORTS, MODELS):
    folder.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "delivery_time_min",
]

RANDOM_STATE = 42


def evaluate(name, truth, predictions):
    """Calculate binary anomaly-detection metrics."""
    tn, fp, fn, tp = confusion_matrix(
        truth,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "method": name,
        "flagged_orders": int(np.sum(predictions)),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "precision": float(
            precision_score(truth, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(truth, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(truth, predictions, zero_division=0)
        ),
    }


def main():
    orders = pd.read_csv(DATA / "clean_orders.csv")
    truth_data = pd.read_csv(DATA / "anomaly_truth.csv")

    if orders["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs found in clean_orders.csv.")

    if truth_data["order_id"].duplicated().any():
        raise ValueError("Duplicate IDs found in anomaly_truth.csv.")

    matched_ids = set(orders["order_id"]) & set(truth_data["order_id"])

    if len(matched_ids) != len(truth_data):
        raise ValueError(
            "Not all ground-truth anomaly IDs match cleaned orders."
        )

    # Ground truth is used only for evaluation, never as a feature.
    y_true = orders["order_id"].isin(
        truth_data["order_id"]
    ).astype(int).to_numpy()

    X = orders[FEATURES].astype(float)

    if not np.isfinite(X.to_numpy()).all():
        # Missing values are handled below; infinities are not accepted.
        if np.isinf(X.to_numpy()).any():
            raise ValueError("Infinite values found in numeric features.")

    print("ORDERS:", orders.shape)
    print("KNOWN ANOMALIES:", int(y_true.sum()))
    print("NORMAL ORDERS:", int((y_true == 0).sum()))
    print("FEATURES:", FEATURES)
    print("MISSING FEATURE CELLS:", int(X.isna().sum().sum()))

    predictions = pd.DataFrame({
        "order_id": orders["order_id"],
        "is_known_anomaly": y_true,
    })

    results = []

    # ---------------------------------------------------------
    # 1. Z-score detection
    # ---------------------------------------------------------
    means = X.mean()
    stds = X.std(ddof=0).replace(0, np.nan)

    z_scores = ((X - means) / stds).abs()
    z_flags = z_scores.gt(3).any(axis=1).fillna(False).astype(int)

    predictions["zscore_flag"] = z_flags.to_numpy()
    results.append(evaluate("Z-score (threshold=3)", y_true, z_flags))

    # ---------------------------------------------------------
    # 2. IQR detection
    # ---------------------------------------------------------
    q1 = X.quantile(0.25)
    q3 = X.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    iqr_flags = (
        X.lt(lower) | X.gt(upper)
    ).any(axis=1).fillna(False).astype(int)

    predictions["iqr_flag"] = iqr_flags.to_numpy()
    results.append(evaluate("IQR (1.5 multiplier)", y_true, iqr_flags))

    # ---------------------------------------------------------
    # 3. Isolation Forest contamination sensitivity
    # ---------------------------------------------------------
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)

    if not np.isfinite(X_imputed).all():
        raise ValueError("Non-finite values remain after imputation.")

    contamination_values = [0.005, 0.01, 0.02]

    for contamination in contamination_values:
        model = IsolationForest(
            n_estimators=300,
            contamination=contamination,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        model.fit(X_imputed)

        # Isolation Forest returns -1 for anomalies and 1 for normal rows.
        flags = (model.predict(X_imputed) == -1).astype(int)

        column = f"isolation_forest_{contamination:.3f}"
        predictions[column] = flags

        results.append(
            evaluate(
                f"Isolation Forest ({contamination:.3f})",
                y_true,
                flags,
            )
        )

        print(
            f"Isolation Forest contamination={contamination:.3f} "
            f"| flagged={int(flags.sum())}"
        )

    # ---------------------------------------------------------
    # Save results
    # ---------------------------------------------------------
    metrics = pd.DataFrame(results)

    metrics.to_csv(
        EXPERIMENTS / "partC2_anomaly_metrics.csv",
        index=False,
    )

    predictions.to_csv(
        DATA / "partC2_anomaly_predictions.csv",
        index=False,
    )

    # Rank by F1 for comparison; retain every method's metrics.
    ranked = metrics.sort_values(
        ["f1_score", "recall", "precision"],
        ascending=False,
    )

    best = ranked.iloc[0]

    report = [
        "# Part C2 — Anomaly Detection",
        "",
        "## 1. Dataset",
        "",
        f"- Clean orders: {len(orders)}",
        f"- Known anomalies: {int(y_true.sum())}",
        f"- Normal orders: {int((y_true == 0).sum())}",
        f"- Matched ground-truth IDs: {len(matched_ids)}",
        f"- Numeric features: {', '.join(FEATURES)}",
        f"- Missing numeric feature cells: {int(X.isna().sum().sum())}",
        "",
        "Ground-truth IDs were used only for evaluation, not as input features.",
        "",
        "## 2. Methods",
        "",
        "- Z-score: flag if any feature has absolute Z-score greater than 3.",
        "- IQR: flag if any feature falls outside the 1.5 × IQR fences.",
        "- Isolation Forest: contamination values 0.005, 0.01 and 0.02.",
        "- Missing values for Isolation Forest were median-imputed.",
        "- Isolation Forest used 300 trees and random state 42.",
        "",
        "## 3. Evaluation results",
        "",
        metrics.to_markdown(index=False, floatfmt=".5f"),
        "",
        "## 4. F1-based comparison",
        "",
        ranked.to_markdown(index=False, floatfmt=".5f"),
        "",
        f"Best method by F1 in this experiment: **{best['method']}** "
        f"(F1={best['f1_score']:.5f}).",
        "",
        "This is an empirical ranking against the supplied synthetic "
        "ground truth, not proof that the method generalizes to real orders.",
        "",
        "## 5. Sensitivity analysis",
        "",
        "Compare Isolation Forest precision, recall, F1 and flagged-order "
        "counts across the three contamination settings. Higher "
        "contamination generally increases the number of flagged orders, "
        "but may also increase false positives.",
        "",
        "## 6. Output artifacts",
        "",
        "- `scripts/partC2_anomaly_detection.py`",
        "- `experiments/partC2_anomaly_metrics.csv`",
        "- `data/partC2_anomaly_predictions.csv`",
        "- `reports/partC2_anomaly_report.md`",
        "",
        "## 7. Limitations",
        "",
        "- Z-score and IQR use univariate feature thresholds combined with an OR rule.",
        "- Isolation Forest is unsupervised, but its contamination parameter "
        "controls the expected proportion of flagged observations.",
        "- Median imputation can affect anomaly scores for rows with missing features.",
        "- The supplied truth set represents injected synthetic anomalies, "
        "so real-world anomaly patterns may differ.",
    ]

    (REPORTS / "partC2_anomaly_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\nANOMALY DETECTION RESULTS")
    print(metrics.round(5).to_string(index=False))

    print("\nBEST METHOD BY F1:", best["method"])
    print("BEST F1:", round(float(best["f1_score"]), 5))

    print("\nSAVED:")
    print("experiments/partC2_anomaly_metrics.csv")
    print("data/partC2_anomaly_predictions.csv")
    print("reports/partC2_anomaly_report.md")

    print("\nPART C2 ANOMALY DETECTION COMPLETED.")


if __name__ == "__main__":
    main()
