import pandas as pd

from scripts.partE_drift_detection import (
    FEATURES,
    prepare_features,
    detect_drift,
)


def load_reference_features():
    raw = pd.read_csv("data/train.csv")
    return prepare_features(raw)


def test_feature_engineering_matches_expected_schema():
    reference = load_reference_features()

    assert reference.columns.tolist() == FEATURES
    assert len(reference) == 9568


def test_identical_data_has_no_drift():
    reference = load_reference_features()
    current = reference.copy()

    results = detect_drift(reference, current)

    assert len(results) == 14
    assert (results["psi"] < 0.000001).all()
    assert (results["status"] == "PASS").all()


def test_numeric_distribution_shift_triggers_alert():
    reference = load_reference_features()
    current = reference.copy()

    current["items"] = 999

    results = detect_drift(reference, current)
    item_result = results.loc[results["feature"] == "items"].iloc[0]

    assert item_result["psi"] >= 0.20
    assert item_result["status"] == "ALERT"


def test_categorical_distribution_shift_triggers_alert():
    reference = load_reference_features()
    current = reference.copy()

    current["city"] = "NEW_UNSEEN_CITY"

    results = detect_drift(reference, current)
    city_result = results.loc[results["feature"] == "city"].iloc[0]

    assert city_result["psi"] >= 0.20
    assert city_result["status"] == "ALERT"


def test_missing_value_increase_triggers_alert():
    reference = load_reference_features()
    current = reference.copy()

    current["distance_km"] = float("nan")

    results = detect_drift(reference, current)
    distance_result = results.loc[
        results["feature"] == "distance_km"
    ].iloc[0]

    assert distance_result["missing_rate_delta"] >= 0.05
    assert distance_result["status"] == "ALERT"
