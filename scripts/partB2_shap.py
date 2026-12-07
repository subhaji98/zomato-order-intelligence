
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)

# Load the verified original cancellation model.
artifact = joblib.load(MODELS / "cancellation_model.joblib")
model = artifact["model"]
preprocessor = artifact["preprocessor"]

# Load a sample from the training data.
df = pd.read_csv(DATA / "train.csv")
df = df.drop(
    columns=[
        "cancelled",
        "refund_issued",
        "delivery_time_min",
        "order_id",
        "customer_id",
        "restaurant_id",
    ],
    errors="ignore",
)

# Recreate the same time features used during training.
ts = pd.to_datetime(df.pop("order_ts"), errors="coerce")
df["order_hour"] = ts.dt.hour
df["order_dayofweek"] = ts.dt.dayofweek
df["order_month"] = ts.dt.month
df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(float)
df["is_peak_hour"] = ts.dt.hour.isin([12, 13, 19, 20, 21]).astype(float)

# Use a reproducible sample for explainability.
sample = df.sample(
    n=min(500, len(df)),
    random_state=42,
)

X_processed = preprocessor.transform(sample)

# Logistic Regression SHAP explanation.
explainer = shap.LinearExplainer(
    model,
    X_processed,
)

shap_values = explainer(X_processed)

# Recover transformed feature names.
feature_names = preprocessor.get_feature_names_out()

# Global importance: mean absolute SHAP value.
importance = np.abs(shap_values.values).mean(axis=0)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": importance,
}).sort_values(
    "mean_abs_shap",
    ascending=False,
)

# Save global importance.
importance_df.to_csv(
    REPORTS / "partB2_shap_feature_importance.csv",
    index=False,
)

# Save SHAP summary plot.
plt.figure()
shap.summary_plot(
    shap_values.values,
    X_processed,
    feature_names=feature_names,
    show=False,
    max_display=15,
)
plt.tight_layout()
plt.savefig(
    REPORTS / "partB2_shap_summary.png",
    dpi=150,
    bbox_inches="tight",
)
plt.close()

# Save SHAP bar plot.
plt.figure()
shap.summary_plot(
    shap_values.values,
    X_processed,
    feature_names=feature_names,
    plot_type="bar",
    show=False,
    max_display=15,
)
plt.tight_layout()
plt.savefig(
    REPORTS / "partB2_shap_importance.png",
    dpi=150,
    bbox_inches="tight",
)
plt.close()

# Save top features in JSON.
top_features = importance_df.head(15).to_dict(orient="records")

with open(REPORTS / "partB2_shap_report.json", "w") as f:
    json.dump(
        {
            "model": artifact["model_name"],
            "explained_rows": len(sample),
            "feature_count": len(feature_names),
            "top_features": top_features,
        },
        f,
        indent=2,
    )

print("SHAP VERSION:", shap.__version__)
print("EXPLAINED ROWS:", len(sample))
print("\nTOP 15 CANCELLATION FEATURES")
print(importance_df.head(15).to_string(index=False))

print("\nFILES CREATED:")
print(REPORTS / "partB2_shap_feature_importance.csv")
print(REPORTS / "partB2_shap_summary.png")
print(REPORTS / "partB2_shap_importance.png")
print(REPORTS / "partB2_shap_report.json")
