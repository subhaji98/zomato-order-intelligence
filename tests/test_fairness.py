import pandas as pd
import pytest

from scripts.partE_fairness import (
    add_time_features,
    safe_rate,
    calculate_group_metrics,
    calculate_disparities,
)


def test_safe_rate_handles_zero_denominator():
    assert safe_rate(5, 10) == 0.5
    assert safe_rate(0, 0) is None


def test_group_metrics_calculate_confusion_matrix_and_rates():
    group = pd.DataFrame({
        "cancelled": [1, 0, 1, 0],
        "predicted_probability": [0.9, 0.8, 0.4, 0.1],
    })

    result = calculate_group_metrics(group, threshold=0.7)

    assert result["orders"] == 4
    assert result["actual_cancellations"] == 2
    assert result["predicted_cancellations"] == 2

    assert result["true_positives"] == 1
    assert result["true_negatives"] == 1
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1

    assert result["precision"] == 0.5
    assert result["recall_tpr"] == 0.5
    assert result["false_positive_rate"] == 0.5
    assert result["false_negative_rate"] == 0.5
    assert result["accuracy"] == 0.5


def test_group_metrics_confusion_counts_sum_to_total():
    group = pd.DataFrame({
        "cancelled": [1, 0, 1, 0, 0],
        "predicted_probability": [0.9, 0.8, 0.3, 0.2, 0.6],
    })

    result = calculate_group_metrics(group, threshold=0.7)

    confusion_total = (
        result["true_positives"]
        + result["true_negatives"]
        + result["false_positives"]
        + result["false_negatives"]
    )

    assert confusion_total == result["orders"]


def test_disparities_calculate_maximum_minus_minimum():
    metrics = pd.DataFrame({
        "actual_cancellation_rate": [0.05, 0.10],
        "selection_rate": [0.08, 0.12],
        "precision": [0.20, 0.40],
        "recall_tpr": [0.30, 0.50],
        "false_positive_rate": [0.04, 0.08],
        "false_negative_rate": [0.70, 0.50],
        "accuracy": [0.85, 0.90],
    })

    result = calculate_disparities(metrics)

    assert result["selection_rate"]["minimum"] == pytest.approx(0.08)
    assert result["selection_rate"]["maximum"] == pytest.approx(0.12)
    assert result["selection_rate"]["max_minus_min"] == pytest.approx(0.04)

    for metric_name, values in result.items():
        if isinstance(values, dict) and values["max_minus_min"] is not None:
            assert values["max_minus_min"] >= 0


def test_time_features_match_expected_values():
    data = pd.DataFrame({
        "order_ts": [
            "2026-12-12 19:30:00",
            "2026-12-14 10:00:00",
        ],
        "city": ["Pune", "Delhi"],
    })

    result = add_time_features(data)

    assert "order_ts" not in result.columns
    assert result["order_hour"].tolist() == [19, 10]
    assert result["order_dayofweek"].tolist() == [5, 0]
    assert result["order_month"].tolist() == [12, 12]
    assert result["is_weekend"].tolist() == [1.0, 0.0]
    assert result["is_peak_hour"].tolist() == [1.0, 0.0]
