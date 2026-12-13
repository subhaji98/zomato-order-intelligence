from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "train.csv"
CURRENT_PATH = ROOT / "data" / "test.csv"

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

PSI_WARNING_THRESHOLD = 0.10
PSI_ALERT_THRESHOLD = 0.20
MISSING_RATE_DELTA_THRESHOLD = 0.05

FEATURES = [
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
    "order_hour",
    "order_dayofweek",
    "order_month",
    "is_weekend",
    "is_peak_hour",
]

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "order_hour",
    "order_dayofweek",
    "order_month",
    "is_weekend",
    "is_peak_hour",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "promo_used",
]


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the same feature engineering used by the ETA model."""
    frame = frame.copy()

    dt = pd.to_datetime(frame["order_ts"], errors="coerce")

    frame["order_hour"] = dt.dt.hour
    frame["order_dayofweek"] = dt.dt.dayofweek
    frame["order_month"] = dt.dt.month
    frame["is_weekend"] = dt.dt.dayofweek.isin([5, 6]).astype(float)
    frame["is_peak_hour"] = dt.dt.hour.isin(
        [12, 13, 19, 20, 21]
    ).astype(float)

    return frame[FEATURES].copy()


def calculate_psi(
    reference: pd.Series,
    current: pd.Series,
    numeric: bool,
) -> float:
    """Calculate PSI using reference-derived bins."""
    epsilon = 1e-6

    if numeric:
        reference_numeric = pd.to_numeric(reference, errors="coerce")
        current_numeric = pd.to_numeric(current, errors="coerce")

        valid_reference = reference_numeric.dropna()

        if valid_reference.empty:
            return 0.0

        quantiles = np.linspace(0, 1, 11)
        edges = np.unique(
            valid_reference.quantile(quantiles).to_numpy()
        )

        if len(edges) < 2:
            value = float(valid_reference.iloc[0])
            edges = np.array([-np.inf, value, np.inf])
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf

        reference_bins = pd.cut(
            reference_numeric,
            bins=edges,
            include_lowest=True,
        ).astype("object").fillna("__MISSING__")

        current_bins = pd.cut(
            current_numeric,
            bins=edges,
            include_lowest=True,
        ).astype("object").fillna("__MISSING__")

    else:
        reference_bins = reference.astype("object").fillna("__MISSING__")
        current_bins = current.astype("object").fillna("__MISSING__")

    categories = set(reference_bins.unique()) | set(current_bins.unique())

    if not categories:
        return 0.0

    reference_counts = reference_bins.value_counts()
    current_counts = current_bins.value_counts()

    reference_total = max(len(reference_bins), 1)
    current_total = max(len(current_bins), 1)
    number_of_bins = len(categories)

    psi = 0.0

    for category in categories:
        reference_pct = (
            reference_counts.get(category, 0) / reference_total
        )
        current_pct = (
            current_counts.get(category, 0) / current_total
        )

        reference_pct = max(reference_pct, epsilon)
        current_pct = max(current_pct, epsilon)

        psi += (
            (current_pct - reference_pct)
            * np.log(current_pct / reference_pct)
        )

    return float(psi)


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> pd.DataFrame:
    """Compare feature distributions and missing-value rates."""
    results = []

    for feature in FEATURES:
        numeric = feature in NUMERIC_FEATURES

        psi = calculate_psi(
            reference[feature],
            current[feature],
            numeric=numeric,
        )

        reference_missing = float(reference[feature].isna().mean())
        current_missing = float(current[feature].isna().mean())
        missing_delta = current_missing - reference_missing

        if psi >= PSI_ALERT_THRESHOLD:
            status = "ALERT"
        elif (
            psi >= PSI_WARNING_THRESHOLD
            or abs(missing_delta) >= MISSING_RATE_DELTA_THRESHOLD
        ):
            status = "WARNING"
        else:
            status = "PASS"

        results.append(
            {
                "feature": feature,
                "feature_type": "numeric" if numeric else "categorical",
                "psi": round(psi, 6),
                "reference_missing_rate": round(reference_missing, 6),
                "current_missing_rate": round(current_missing, 6),
                "missing_rate_delta": round(missing_delta, 6),
                "status": status,
            }
        )

    return pd.DataFrame(results)


def main():
    print("=" * 65)
    print("PART E5 - DATA AND MODEL INPUT DRIFT DETECTION")
    print("=" * 65)

    reference_raw = pd.read_csv(TRAIN_PATH)
    current_raw = pd.read_csv(CURRENT_PATH)

    reference = prepare_features(reference_raw)
    current = prepare_features(current_raw)

    results = detect_drift(reference, current)

    drift_detected = bool((results["status"] != "PASS").any())

    summary = {
        "reference_dataset": "data/train.csv",
        "current_dataset": "data/test.csv",
        "reference_rows": len(reference),
        "current_rows": len(current),
        "features_monitored": len(FEATURES),
        "psi_warning_threshold": PSI_WARNING_THRESHOLD,
        "psi_alert_threshold": PSI_ALERT_THRESHOLD,
        "missing_rate_delta_threshold": MISSING_RATE_DELTA_THRESHOLD,
        "features_passed": int((results["status"] == "PASS").sum()),
        "features_warning": int((results["status"] == "WARNING").sum()),
        "features_alert": int((results["status"] == "ALERT").sum()),
        "drift_detected": drift_detected,
        "overall_status": "DRIFT_DETECTED" if drift_detected else "PASS",
    }

    results.to_csv(
        REPORT_DIR / "partE_drift_feature_results.csv",
        index=False,
    )

    with open(
        REPORT_DIR / "partE_drift_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    report_lines = [
        "# Part E5: Data and Model Input Drift Detection",
        "",
        "## Objective",
        "",
        "Compare incoming feature distributions against the training reference dataset.",
        "",
        "## Datasets",
        "",
        f"- Reference: data/train.csv ({len(reference)} rows)",
        f"- Current simulation: data/test.csv ({len(current)} rows)",
        f"- Monitored ETA input features: {len(FEATURES)}",
        "",
        "## Detection Method",
        "",
        "- Population Stability Index (PSI) for numerical and categorical features.",
        "- Missing-value-rate comparison for every monitored feature.",
        f"- PSI warning threshold: {PSI_WARNING_THRESHOLD}",
        f"- PSI alert threshold: {PSI_ALERT_THRESHOLD}",
        f"- Missing-rate warning threshold: {MISSING_RATE_DELTA_THRESHOLD:.0%} absolute change",
        "",
        "## Feature Results",
        "",
        "| Feature | Type | PSI | Reference Missing | Current Missing | Status |",
        "|---|---|---:|---:|---:|---|",
    ]

    for row in results.to_dict(orient="records"):
        report_lines.append(
            f"| {row['feature']} | {row['feature_type']} "
            f"| {row['psi']:.6f} "
            f"| {row['reference_missing_rate']:.2%} "
            f"| {row['current_missing_rate']:.2%} "
            f"| {row['status']} |"
        )

    report_lines.extend(
        [
            "",
            "## Summary",
            "",
            f"- Passed: {summary['features_passed']}",
            f"- Warnings: {summary['features_warning']}",
            f"- Alerts: {summary['features_alert']}",
            f"- Overall status: **{summary['overall_status']}**",
            "",
            "## Limitations",
            "",
            "- The test dataset is a synthetic held-out simulation, not live production traffic.",
            "- PSI indicates distribution changes, not model accuracy degradation.",
            "- Thresholds are project-defined monitoring heuristics.",
            "- A detected feature shift requires investigation and does not automatically mean retraining is necessary.",
            "- This script monitors ETA model inputs; it does not measure prediction error or concept drift.",
            "",
        ]
    )

    (REPORT_DIR / "partE_drift_detection_report.md").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\nFEATURE DRIFT RESULTS")
    print(results.to_string(index=False))

    print("\nSUMMARY")
    print(json.dumps(summary, indent=4))

    print("\nGenerated:")
    print("reports/partE_drift_feature_results.csv")
    print("reports/partE_drift_summary.json")
    print("reports/partE_drift_detection_report.md")


if __name__ == "__main__":
    main()
