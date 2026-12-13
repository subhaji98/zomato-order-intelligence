import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)

TARGET = "cancelled"
GROUP_COLUMN = "city"

EXCLUDED_COLUMNS = [
    TARGET,
    "refund_issued",
    "delivery_time_min",
    "order_id",
    "customer_id",
    "restaurant_id",
]


def add_time_features(df):
    """Use the same time transformations as Part B2."""
    df = df.copy()
    timestamp = pd.to_datetime(df["order_ts"], errors="coerce")

    df["order_hour"] = timestamp.dt.hour
    df["order_dayofweek"] = timestamp.dt.dayofweek
    df["order_month"] = timestamp.dt.month
    df["is_weekend"] = (
        timestamp.dt.dayofweek >= 5
    ).astype(float)
    df["is_peak_hour"] = (
        timestamp.dt.hour.isin([12, 13, 19, 20, 21])
    ).astype(float)

    return df.drop(columns=["order_ts"], errors="ignore")


def safe_rate(numerator, denominator):
    if denominator == 0:
        return None
    return float(numerator / denominator)


def calculate_group_metrics(group, threshold):
    """Calculate binary classification metrics for one city."""
    actual = group[TARGET].to_numpy(dtype=int)
    probabilities = group["predicted_probability"].to_numpy()

    predicted = (probabilities >= threshold).astype(int)

    tp = int(((actual == 1) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())

    total = len(group)

    return {
        "orders": int(total),
        "actual_cancellations": int(actual.sum()),
        "actual_cancellation_rate": float(actual.mean()),
        "predicted_cancellations": int(predicted.sum()),
        "selection_rate": safe_rate(predicted.sum(), total),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": safe_rate(tp, tp + fp),
        "recall_tpr": safe_rate(tp, tp + fn),
        "false_positive_rate": safe_rate(fp, fp + tn),
        "false_negative_rate": safe_rate(fn, fn + tp),
        "accuracy": safe_rate(tp + tn, total),
    }


def calculate_disparities(metrics):
    """Calculate max-minus-min gaps across cities."""
    metric_columns = [
        "actual_cancellation_rate",
        "selection_rate",
        "precision",
        "recall_tpr",
        "false_positive_rate",
        "false_negative_rate",
        "accuracy",
    ]

    disparities = {}

    for column in metric_columns:
        values = pd.to_numeric(
            metrics[column], errors="coerce"
        ).dropna()

        if len(values) >= 2:
            disparities[column] = {
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "max_minus_min": float(values.max() - values.min()),
            }
        else:
            disparities[column] = {
                "minimum": None,
                "maximum": None,
                "max_minus_min": None,
            }

    selection_rates = pd.to_numeric(
        metrics["selection_rate"], errors="coerce"
    ).dropna()

    if len(selection_rates) >= 2 and selection_rates.max() > 0:
        selection_rate_ratio = float(
            selection_rates.min() / selection_rates.max()
        )
    else:
        selection_rate_ratio = None

    disparities["selection_rate_min_max_ratio"] = selection_rate_ratio

    return disparities


def main():
    print("\nPART E6 - RESPONSIBLE AI AND FAIRNESS EVALUATION")

    model_path = MODELS / "cancellation_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Cancellation model not found: {model_path}"
        )

    artifact = joblib.load(model_path)

    preprocessor = artifact["preprocessor"]
    model = artifact["model"]
    threshold = float(artifact["threshold"])
    features = artifact["features"]

    test = pd.read_csv(DATA / "test.csv")
    test = add_time_features(test)

    if GROUP_COLUMN not in test.columns:
        raise ValueError("City grouping column is missing.")

    if TARGET not in test.columns:
        raise ValueError("Cancellation target is missing.")

    X_test = test.drop(
        columns=EXCLUDED_COLUMNS,
        errors="ignore",
    )

    missing_features = sorted(set(features) - set(X_test.columns))

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    # Preserve the exact feature order used by the saved artifact.
    X_test = X_test[features]
    y_test = test[TARGET].astype(int)

    X_test_processed = preprocessor.transform(X_test)
    probabilities = model.predict_proba(X_test_processed)[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError("Model generated non-finite probabilities.")

    evaluation = pd.DataFrame({
        GROUP_COLUMN: test[GROUP_COLUMN].fillna("UNKNOWN").astype(str),
        TARGET: y_test.to_numpy(),
        "predicted_probability": probabilities,
    })

    rows = []

    for city, group in evaluation.groupby(GROUP_COLUMN):
        metrics = calculate_group_metrics(group, threshold)
        metrics[GROUP_COLUMN] = city
        rows.append(metrics)

    results = pd.DataFrame(rows)

    column_order = [
        GROUP_COLUMN,
        "orders",
        "actual_cancellations",
        "actual_cancellation_rate",
        "predicted_cancellations",
        "selection_rate",
        "true_positives",
        "true_negatives",
        "false_positives",
        "false_negatives",
        "precision",
        "recall_tpr",
        "false_positive_rate",
        "false_negative_rate",
        "accuracy",
    ]

    results = results[column_order]

    disparities = calculate_disparities(results)

    results_path = REPORTS / "partE_fairness_by_city.csv"
    summary_path = REPORTS / "partE_fairness_summary.json"
    report_path = REPORTS / "partE_fairness_report.md"

    results.to_csv(results_path, index=False)

    summary = {
        "evaluation": "City-level cancellation-risk fairness audit",
        "model": artifact.get("model_name", type(model).__name__),
        "model_threshold": threshold,
        "test_rows": int(len(test)),
        "cities_evaluated": int(results[GROUP_COLUMN].nunique()),
        "features_used": features,
        "disparities": disparities,
        "overall_interpretation": (
            "Descriptive group comparison. No universal fairness "
            "pass/fail threshold is imposed."
        ),
        "limitations": [
            "City is a geographic grouping, not a demographic protected attribute.",
            "The dataset contains no demographic attributes for demographic fairness evaluation.",
            "Group metrics depend on sample size and cancellation prevalence.",
            "No confidence intervals or statistical significance tests are calculated.",
            "The synthetic test dataset does not establish real-world fairness.",
            "The audit does not establish causal discrimination."
        ],
    }

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    report_lines = [
        "# Part E6 - Responsible AI and Fairness Evaluation",
        "",
        "## 1. Objective",
        "",
        "Evaluate cancellation-risk model performance across geographic "
        "groups using the untouched test dataset.",
        "",
        "## 2. Evaluation Configuration",
        "",
        f"- Model: {summary['model']}",
        f"- Decision threshold: {threshold:.4f}",
        f"- Test rows: {len(test)}",
        f"- Cities evaluated: {results[GROUP_COLUMN].nunique()}",
        "- Evaluation dataset: data/test.csv",
        "- Existing model: models/cancellation_model.joblib",
        "",
        "The original model and its saved threshold were reused. "
        "No model retraining or threshold modification was performed.",
        "",
        "## 3. City-level Performance",
        "",
        results.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 4. Group Disparities",
        "",
        "The following values are maximum-minus-minimum differences "
        "between city-level metrics.",
        "",
        "| Metric | Minimum | Maximum | Difference |",
        "|---|---:|---:|---:|",
    ]

    for metric, values in disparities.items():
        if metric == "selection_rate_min_max_ratio":
            continue

        minimum = values["minimum"]
        maximum = values["maximum"]
        difference = values["max_minus_min"]

        if difference is None:
            report_lines.append(
                f"| {metric} | N/A | N/A | N/A |"
            )
        else:
            report_lines.append(
                f"| {metric} | {minimum:.4f} | "
                f"{maximum:.4f} | {difference:.4f} |"
            )

    ratio = disparities["selection_rate_min_max_ratio"]

    report_lines.extend([
        "",
        "Selection-rate minimum/maximum ratio: "
        + (f"{ratio:.4f}" if ratio is not None else "N/A"),
        "",
        "These are descriptive geographic-group comparisons. "
        "The selection-rate ratio is not a demographic fairness "
        "certification.",
        "",
        "## 5. Responsible AI Limitations",
        "",
        "1. City is used only as a geographic comparison group.",
        "2. No demographic protected attributes are available.",
        "3. Group-level metrics can be affected by sample sizes and "
        "different underlying cancellation rates.",
        "4. No statistical confidence intervals or significance tests "
        "are included.",
        "5. The synthetic evaluation cannot establish fairness in "
        "a real production population.",
        "6. Differences in predictive performance do not by themselves "
        "prove discrimination or causation.",
        "",
        "## 6. Generated Artifacts",
        "",
        "- `reports/partE_fairness_by_city.csv`",
        "- `reports/partE_fairness_summary.json`",
        "- `reports/partE_fairness_report.md`",
        "",
        "## 7. Conclusion",
        "",
        "The audit provides a transparent comparison of cancellation-risk "
        "predictions across five cities. Any observed disparities should "
        "be investigated before operational use. No universal pass/fail "
        "fairness threshold is assumed.",
        "",
    ])

    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\nCITY-LEVEL FAIRNESS RESULTS")
    print(results.to_string(index=False))

    print("\nSELECTION RATE AND PERFORMANCE DISPARITIES")
    print(json.dumps(disparities, indent=2))

    print("\nSaved:", results_path)
    print("Saved:", summary_path)
    print("Saved:", report_path)

    print("\nPART E6 INITIAL EVALUATION: PASS")


if __name__ == "__main__":
    main()
