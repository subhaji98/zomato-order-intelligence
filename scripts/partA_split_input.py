"""Stratified train/test split and train-only IQR/imputation statistics."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"

df = pd.read_csv(DATA / "cleaned_orders.csv", parse_dates=["order_ts"])
train, test = train_test_split(
    df, test_size=0.20, random_state=42, stratify=df["cancelled"]
)
train = train.copy().reset_index(drop=True)
test = test.copy().reset_index(drop=True)

# Fit IQR fences using TRAIN ONLY; do not delete rows based on test statistics.
iqr_columns = ["order_value_inr", "distance_km", "delivery_time_min", "items"]
iqr_fences = {}
for col in iqr_columns:
    q1 = float(train[col].quantile(0.25))
    q3 = float(train[col].quantile(0.75))
    iqr = q3 - q1
    iqr_fences[col] = {"q1": q1, "q3": q3, "lower": q1 - 1.5 * iqr, "upper": q3 + 1.5 * iqr}

# Store flags from train-fitted fences in both sets; fences never use test values.
for col, fence in iqr_fences.items():
    train[f"{col}_iqr_outlier"] = (
        (train[col] < fence["lower"]) | (train[col] > fence["upper"])
    ).astype("int8")
    test[f"{col}_iqr_outlier"] = (
        (test[col] < fence["lower"]) | (test[col] > fence["upper"])
    ).astype("int8")

# Fit median/mode imputers from training only, then apply to both partitions.
numeric_cols = train.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = train.select_dtypes(include=["object", "string"]).columns.tolist()
# Do not impute target or identifiers; target should be present in the source.
numeric_exclude = {"order_id", "customer_id", "restaurant_id", "cancelled", "refund_issued"}
numeric_impute_cols = [c for c in numeric_cols if c not in numeric_exclude]
categorical_exclude = {"order_ts"}  # datetime is parsed and should not be mode-imputed
categorical_impute_cols = [c for c in categorical_cols if c not in categorical_exclude]

imputation = {"numeric_medians": {}, "categorical_modes": {}}
for col in numeric_impute_cols:
    med = float(train[col].median())
    imputation["numeric_medians"][col] = med
    train[col] = train[col].fillna(med)
    test[col] = test[col].fillna(med)

for col in categorical_impute_cols:
    modes = train[col].mode(dropna=True)
    if len(modes):
        mode = str(modes.iloc[0])
        imputation["categorical_modes"][col] = mode
        train[col] = train[col].fillna(mode)
        test[col] = test[col].fillna(mode)

# Feature preparation uses train-only reference tables and named merge indicators.
restaurants = pd.read_csv(DATA / "restaurants.csv")
customers = pd.read_csv(DATA / "customers.csv")

train_merge = train.merge(
    restaurants, on="restaurant_id", how="left", validate="many_to_one",
    indicator="restaurant_merge_status"
).merge(
    customers, on="customer_id", how="left", validate="many_to_one",
    suffixes=("", "_customer"), indicator="customer_merge_status"
)
test_merge = test.merge(
    restaurants, on="restaurant_id", how="left", validate="many_to_one",
    indicator="restaurant_merge_status"
).merge(
    customers, on="customer_id", how="left", validate="many_to_one",
    suffixes=("", "_customer"), indicator="customer_merge_status"
)

# Assert both dimension joins succeeded.
assert (train_merge["restaurant_merge_status"] == "both").all()
assert (train_merge["customer_merge_status"] == "both").all()
assert (test_merge["restaurant_merge_status"] == "both").all()
assert (test_merge["customer_merge_status"] == "both").all()

train.to_csv(DATA / "train.csv", index=False)
test.to_csv(DATA / "test.csv", index=False)
train_merge.to_csv(DATA / "train_imputed.csv", index=False)
test_merge.to_csv(DATA / "test_imputed.csv", index=False)

with open(REPORTS / "partA_train_only_statistics.json", "w", encoding="utf-8") as f:
    json.dump({"iqr_fences": iqr_fences, "imputation": imputation}, f, indent=2)

print(f"Cleaned rows: {len(df)}")
print(f"Train rows: {len(train)} | Test rows: {len(test)}")
print(f"Train cancellation rate: {train['cancelled'].mean():.5f}")
print(f"Test cancellation rate: {test['cancelled'].mean():.5f}")
print("Train missing cells after imputation:", int(train.isna().sum().sum()))
print("Test missing cells after imputation:", int(test.isna().sum().sum()))
print("Merge indicators: PASS")
print("PART A SPLIT/IMPUTATION: PASS")
