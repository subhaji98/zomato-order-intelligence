"""Part A: reproducible data audit, split, train-only imputation and checks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cleaning import clean_orders, missing_cells

DATA = ROOT / "data"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

def main():
    raw = pd.read_csv(DATA / "orders.csv")
    restaurants = pd.read_csv(DATA / "restaurants.csv")
    customers = pd.read_csv(DATA / "customers.csv")

    clean, audit = clean_orders(raw)
    audit_df = pd.DataFrame(audit)
    audit_df.to_csv(DATA / "partA_cleaning_audit.csv", index=False)
    clean.to_csv(DATA / "clean_orders.csv", index=False)

    # Structural assertions required by the capstone.
    assert len(raw) == 12400, f"Expected 12400 raw rows, got {len(raw)}"
    assert int(raw.duplicated().sum()) == 400
    assert len(clean) == 11960, f"Expected 11960 clean rows, got {len(clean)}"
    assert not clean.duplicated().any()
    assert set(clean["city"].dropna().unique()) == {
        "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"
    }
    assert (clean["items"] >= 1).all()
    assert (clean.loc[clean["distance_km"].notna(), "distance_km"] >= 0).all()
    assert pd.api.types.is_numeric_dtype(clean["order_value_inr"])
    assert clean["order_ts"].notna().all()
    assert clean["order_ts"].min() >= pd.Timestamp("2026-01-01")
    assert clean["order_ts"].max() < pd.Timestamp("2026-05-01")

    # Stratified 80/20 split: do not calculate imputation or outlier
    # statistics on the held-out test partition.
    train, test = train_test_split(
        clean, test_size=0.20, random_state=42,
        stratify=clean["cancelled"]
    )
    train = train.copy().reset_index(drop=True)
    test = test.copy().reset_index(drop=True)
    train.to_csv(DATA / "train.csv", index=False)
    test.to_csv(DATA / "test.csv", index=False)

    numeric_impute = ["distance_km", "prep_time_min", "rider_load"]
    categorical_impute = ["weather"]

    # IQR fences are calculated from training data only.
    outlier_rows = []
    for col in ["order_value_inr", "distance_km", "prep_time_min", "rider_load"]:
        q1 = train[col].quantile(0.25)
        q3 = train[col].quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_rows.append({
            "column": col, "q1_train": q1, "q3_train": q3,
            "iqr_train": iqr, "lower_fence_train": low,
            "upper_fence_train": high,
            "train_outlier_count": int(((train[col] < low) | (train[col] > high)).sum())
        })
    pd.DataFrame(outlier_rows).to_csv(DATA / "partA_train_iqr_fences.csv", index=False)

    # Fit imputation values on training data only; apply unchanged to test.
    medians = train[numeric_impute].median()
    modes = {}
    for col in categorical_impute:
        mode_values = train[col].mode(dropna=True)
        modes[col] = mode_values.iloc[0] if not mode_values.empty else "clear"

    def impute(frame):
        result = frame.copy()
        for col in numeric_impute:
            result[col] = result[col].fillna(medians[col])
        for col in categorical_impute:
            result[col] = result[col].fillna(modes[col])
        return result

    train_imp = impute(train)
    test_imp = impute(test)

    # Join lookup attributes and retain explicit merge indicators.
    train_imp = train_imp.merge(
        restaurants, on="restaurant_id", how="left",
        validate="many_to_one", indicator="_restaurant_merge"
    )
    train_imp = train_imp.merge(
        customers.add_prefix("customer_").rename(
            columns={"customer_customer_id": "customer_id"}
        ),
        on="customer_id", how="left", validate="many_to_one",
        indicator="_customer_merge"
    )
    test_imp = test_imp.merge(
        restaurants, on="restaurant_id", how="left",
        validate="many_to_one", indicator="_restaurant_merge"
    )
    test_imp = test_imp.merge(
        customers.add_prefix("customer_").rename(
            columns={"customer_customer_id": "customer_id"}
        ),
        on="customer_id", how="left", validate="many_to_one",
        indicator="_customer_merge"
    )

    assert (train_imp["_restaurant_merge"] == "both").all()
    assert (train_imp["_customer_merge"] == "both").all()
    assert (test_imp["_restaurant_merge"] == "both").all()
    assert (test_imp["_customer_merge"] == "both").all()
    train_imp.to_csv(DATA / "train_imputed.csv", index=False)
    test_imp.to_csv(DATA / "test_imputed.csv", index=False)

    # Independent pandas / NumPy cross-check of city-level ETA means.
    pandas_means = clean.groupby("city")["delivery_time_min"].mean().sort_index()
    numpy_means = clean.groupby("city")["delivery_time_min"].apply(
        lambda s: float(np.mean(s.to_numpy(dtype=float)))
    ).sort_index()
    assert np.allclose(pandas_means.to_numpy(), numpy_means.to_numpy(), rtol=0, atol=1e-10)

    # Four pre-specified exploratory hypothesis tests.
    # H1: delivery time differs between heavy-rain and clear orders.
    heavy = clean.loc[clean["weather"] == "heavy_rain", "delivery_time_min"]
    clear = clean.loc[clean["weather"] == "clear", "delivery_time_min"]
    h1 = stats.mannwhitneyu(heavy, clear, alternative="two-sided")

    # H2: delivery time differs across distance quartile groups.
    dist_groups = pd.qcut(clean["distance_km"], q=4, duplicates="drop")
    h2_groups = [
        clean.loc[dist_groups == group, "delivery_time_min"].to_numpy()
        for group in dist_groups.cat.categories
    ]
    h2 = stats.kruskal(*h2_groups)

    # H3: cancellation is associated with weather category.
    weather_cancel = pd.crosstab(clean["weather"].fillna("missing"), clean["cancelled"])
    h3 = stats.chi2_contingency(weather_cancel)

    # H4: order value differs between promo and non-promo orders.
    promo_values = clean.loc[clean["promo_used"] == 1, "order_value_inr"]
    no_promo_values = clean.loc[clean["promo_used"] == 0, "order_value_inr"]
    h4 = stats.mannwhitneyu(promo_values, no_promo_values, alternative="two-sided")

    tests = [
        ("H1 heavy_rain_vs_clear_delivery_time", h1.statistic, h1.pvalue,
         "Mann-Whitney U; two-sided"),
        ("H2 delivery_time_across_distance_quartiles", h2.statistic, h2.pvalue,
         "Kruskal-Wallis"),
        ("H3 weather_vs_cancellation", h3.statistic, h3.pvalue,
         "Chi-square independence"),
        ("H4 promo_vs_nonpromo_order_value", h4.statistic, h4.pvalue,
         "Mann-Whitney U; two-sided"),
    ]

    # Concise EDA summaries for the report.
    city_summary = clean.groupby("city").agg(
        orders=("order_id", "count"),
        mean_delivery_min=("delivery_time_min", "mean"),
        cancellation_rate=("cancelled", "mean"),
        mean_order_value_inr=("order_value_inr", "mean")
    ).round(3)

    lines = [
        "# Part A — Data cleaning and audit",
        "",
        "## Cleaning sequence",
        "",
        audit_df.to_markdown(index=False),
        "",
        "Missing-cell totals above are computed across all dataframe cells at each stage.",
        "",
        "## Validation",
        "",
        f"- Raw rows: {len(raw):,}",
        f"- Exact duplicate rows in raw input: {int(raw.duplicated().sum()):,}",
        f"- Clean rows: {len(clean):,}",
        f"- Clean duplicate rows: {int(clean.duplicated().sum()):,}",
        f"- Clean city values: {', '.join(sorted(clean['city'].unique()))}",
        f"- Clean order timestamp range: {clean['order_ts'].min()} to {clean['order_ts'].max()}",
        f"- Missing cells after final cleaning: {missing_cells(clean):,}",
        "",
        "## Train/test split and leakage-safe preprocessing",
        "",
        f"- Split: stratified 80/20 by `cancelled`, random_state=42.",
        f"- Train rows: {len(train):,}; test rows: {len(test):,}.",
        "- IQR fences were calculated using training rows only and saved to `data/partA_train_iqr_fences.csv`.",
        "- Numeric medians and weather mode were fitted on training rows only, then applied to both partitions.",
        "- Restaurant and customer lookups use many-to-one merges with named merge indicators.",
        f"- Train/test imputed outputs: {len(train_imp):,} / {len(test_imp):,}.",
        "",
        "### Training-only imputation values",
        "",
        "```text",
        json.dumps({
            "numeric_medians": {k: float(v) for k, v in medians.items()},
            "categorical_modes": modes
        }, indent=2),
        "```",
        "",
        "## City-level exploratory summary",
        "",
        city_summary.to_markdown(),
        "",
        "## Pandas / NumPy cross-check",
        "",
        f"- Maximum absolute difference in city mean delivery time: {float(np.max(np.abs(pandas_means.to_numpy() - numpy_means.to_numpy()))):.12f}",
        "- Assertion passed at absolute tolerance 1e-10.",
        "",
        "## Hypothesis tests",
        "",
        "| Hypothesis | Test | Statistic | p-value |",
        "|---|---|---:|---:|",
    ]
    for name, statistic, pvalue, test_name in tests:
        lines.append(f"| {name} | {test_name} | {statistic:.4f} | {pvalue:.6g} |")
    lines += [
        "",
        "These are exploratory association tests, not causal claims. A p-value below 0.05 is treated as evidence against the corresponding null hypothesis.",
        "",
        "## Outputs",
        "",
        "- `data/partA_cleaning_audit.csv`",
        "- `data/clean_orders.csv`",
        "- `data/train.csv` and `data/test.csv`",
        "- `data/partA_train_iqr_fences.csv`",
        "- `data/train_imputed.csv` and `data/test_imputed.csv`",
    ]
    (REPORTS / "partA_data_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(audit_df.to_string(index=False))
    print(f"\nPASS: clean rows={len(clean)}, train={len(train)}, test={len(test)}")
    print(f"Report: {REPORTS / 'partA_data_audit.md'}")

if __name__ == "__main__":
    main()
