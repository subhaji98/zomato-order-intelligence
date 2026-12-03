"""Part A grouped statistics, NumPy cross-checks, and four hypothesis tests."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "cleaned_orders.csv", parse_dates=["order_ts"])
train = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["order_ts"])

# Pandas group statistics with independent NumPy cross-check for delivery time.
grouped = df.groupby("city")["delivery_time_min"].agg(["count", "mean", "median", "std"])
numpy_means = {}
for city, group in df.groupby("city"):
    arr = group["delivery_time_min"].dropna().to_numpy(dtype=float)
    numpy_means[city] = float(np.mean(arr))
    assert np.isclose(numpy_means[city], grouped.loc[city, "mean"], rtol=1e-10, atol=1e-10)

# Descriptive summaries.
summary = {
    "rows": int(len(df)),
    "unique_orders": int(df["order_id"].nunique()),
    "cancellation_rate": float(df["cancelled"].mean()),
    "eta_mean_min": float(df["delivery_time_min"].mean()),
    "eta_median_min": float(df["delivery_time_min"].median()),
    "order_value_mean_inr": float(df["order_value_inr"].mean()),
    "city_counts": {str(k): int(v) for k, v in df["city"].value_counts().items()},
    "weather_counts": {str(k): int(v) for k, v in df["weather"].value_counts(dropna=False).items()},
}

tests = []
def add_ttest(name, a, b):
    a = pd.Series(a).dropna()
    b = pd.Series(b).dropna()
    stat, p = ttest_ind(a, b, equal_var=False)
    tests.append({"test": name, "test_type": "Welch two-sample t-test",
                  "group1_n": int(len(a)), "group2_n": int(len(b)),
                  "statistic": float(stat), "p_value": float(p)})

def add_chi2(name, x, y):
    table = pd.crosstab(x, y)
    stat, p, dof, _ = chi2_contingency(table)
    tests.append({"test": name, "test_type": "Chi-square test of independence",
                  "statistic": float(stat), "p_value": float(p), "degrees_of_freedom": int(dof)})

# Four predeclared exploratory association/difference tests.
add_ttest("Delivery time: rainy vs clear weather",
          df.loc[df.weather == "rain", "delivery_time_min"],
          df.loc[df.weather == "clear", "delivery_time_min"])
peak = df["order_ts"].dt.hour.between(19, 21)
add_ttest("Delivery time: peak vs non-peak",
          df.loc[peak, "delivery_time_min"], df.loc[~peak, "delivery_time_min"])
add_chi2("Cancellation vs payment mode", df["payment_mode"], df["cancelled"])
add_chi2("Cancellation vs promotion use", df["promo_used"], df["cancelled"])

report = ROOT / "reports" / "partA_data_audit.md"
with open(report, "w", encoding="utf-8") as f:
    f.write("# Part A — Data Audit and Exploratory Analysis\n\n")
    f.write("## Dataset overview\n\n")
    f.write(f"- Clean order rows: **{summary['rows']:,}**\n")
    f.write(f"- Unique order IDs: **{summary['unique_orders']:,}**\n")
    f.write(f"- Cancellation rate: **{summary['cancellation_rate']:.3%}**\n")
    f.write(f"- Mean delivery time: **{summary['eta_mean_min']:.2f} minutes**\n")
    f.write(f"- Median delivery time: **{summary['eta_median_min']:.2f} minutes**\n")
    f.write(f"- Mean order value: **INR {summary['order_value_mean_inr']:.2f}**\n\n")
    f.write("## City counts\n\n")
    f.write(pd.Series(summary["city_counts"]).to_frame("orders").to_markdown())
    f.write("\n\n## Delivery-time group statistics\n\n")
    f.write(grouped.to_markdown(floatfmt=".3f"))
    f.write("\n\nNumPy mean cross-checks:\n\n")
    f.write(pd.Series(numpy_means, name="numpy_mean").to_frame().to_markdown(floatfmt=".6f"))
    f.write("\n\n## Hypothesis tests\n\n")
    f.write("These are exploratory tests on the cleaned dataset; p-values are not causal evidence.\n\n")
    f.write(pd.DataFrame(tests).to_markdown(index=False, floatfmt=".6g"))
    f.write("\n\n## Interpretation guidance\n\n")
    f.write("- A p-value below 0.05 indicates evidence against the corresponding null hypothesis under the test assumptions.\n")
    f.write("- Statistical significance does not establish practical importance or causation.\n")
    f.write("- Missing distance, rider-load, preparation-time, and weather values are retained for train-only imputation.\n")
    f.write("- Outlier fences and imputation statistics are fitted only on the training partition.\n")

with open(ROOT / "reports" / "partA_summary.json", "w", encoding="utf-8") as f:
    json.dump({"summary": summary, "numpy_city_eta_means": numpy_means, "hypothesis_tests": tests}, f, indent=2)

print(grouped.to_string())
print("\nHypothesis tests:")
print(pd.DataFrame(tests).to_string(index=False))
print(f"\nReport saved: {report.relative_to(ROOT)}")
print("PANDAS/NUMPY CROSS-CHECK: PASS")
