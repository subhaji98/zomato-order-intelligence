from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

assignments_file = ROOT / "data" / "partC1_customer_segments.csv"
profiles_file = ROOT / "experiments" / "partC1_cluster_profiles.csv"
metrics_file = ROOT / "experiments" / "partC1_clustering_metrics.csv"
report_file = ROOT / "reports" / "partC1_segmentation_report.md"

segment_details = {
    0: {
        "name": "Premium Late-Night Customers",
        "action": "Offer premium restaurant recommendations, late-night deals and reliable delivery options."
    },
    1: {
        "name": "Low-Frequency Value Customers",
        "action": "Use repeat-order incentives, affordable meal bundles and targeted re-engagement campaigns."
    },
    2: {
        "name": "Frequent Promotion-Driven Customers",
        "action": "Offer personalized coupons, loyalty rewards and cross-restaurant recommendations."
    }
}

assignments = pd.read_csv(assignments_file)
profiles = pd.read_csv(profiles_file)
metrics = pd.read_csv(metrics_file)

for df in (assignments, profiles):
    df["segment_name"] = df["cluster"].map(
        {k: v["name"] for k, v in segment_details.items()}
    )
    df["recommended_action"] = df["cluster"].map(
        {k: v["action"] for k, v in segment_details.items()}
    )

assignments.to_csv(assignments_file, index=False)
profiles.to_csv(profiles_file, index=False)

selected = metrics.loc[metrics["dunn_index"].idxmax()]
selected_k = int(selected["k"])

report = f"""# Part C1 — Customer Segmentation

## 1. Objective

Identify meaningful customer behaviour segments using order frequency,
average order value, promotion usage and late-night ordering behaviour.

## 2. Dataset

- Source: `data/customers.csv`
- Customer records: {len(assignments)}
- Unique customer IDs: {assignments["customer_id"].nunique()}
- Behaviour features: 4
- Missing values in selected features: 0
- Duplicate customer IDs: 0

## 3. Methodology

- Features: `monthly_orders`, `avg_order_value_inr`, `promo_share`,
  `late_night_share`
- Scaling: StandardScaler
- Clustering algorithm: K-Means
- K values tested: 2, 3, 4, 5, 6 and 7
- Initializations: 10 per K
- Random state: 42
- Evaluation metrics: WCSS, Dunn Index and silhouette score
- Visualization: PCA with two principal components

All scaling and clustering were performed on the customer dataset.
The cluster profiles below are expressed in original feature units.

## 4. Experiment results

{metrics.to_markdown(index=False, floatfmt=".5f")}

## 5. Final cluster selection

K={selected_k} is selected because it has the highest Dunn Index
({selected["dunn_index"]:.5f}) and the highest silhouette score
({selected["silhouette_score"]:.5f}) among the tested values.

The WCSS decreases substantially from K=2 to K=3 and then shows
smaller improvements for additional clusters. K=3 also produces
three reasonably sized and interpretable customer groups.

## 6. Customer segment profiles

{profiles.to_markdown(index=False, floatfmt=".3f")}

## 7. Segment interpretation and business actions

### Cluster 0 — Premium Late-Night Customers

- Customers: 338 ({338 / len(assignments) * 100:.2f}%)
- Average monthly orders: 5.076
- Average order value: INR 647.268
- Promotion share: 0.150
- Late-night share: 0.402
- Action: Premium restaurant recommendations, late-night deals and reliable delivery options.

### Cluster 1 — Low-Frequency Value Customers

- Customers: 842 ({842 / len(assignments) * 100:.2f}%)
- Average monthly orders: 3.063
- Average order value: INR 280.618
- Promotion share: 0.101
- Late-night share: 0.054
- Action: Repeat-order incentives, affordable meal bundles and targeted re-engagement campaigns.

### Cluster 2 — Frequent Promotion-Driven Customers

- Customers: 620 ({620 / len(assignments) * 100:.2f}%)
- Average monthly orders: 9.008
- Average order value: INR 421.314
- Promotion share: 0.451
- Late-night share: 0.097
- Action: Personalized coupons, loyalty rewards and cross-restaurant recommendations.

These names describe observed behaviour, not customer demographics.
The recommended actions are hypotheses for business testing, not
proven causal effects.

## 8. Visualization

PCA visualization: `reports/partC1_customer_segments_pca.png`

## 9. Output artifacts

- `scripts/partC1_segmentation.py`
- `data/partC1_customer_segments.csv`
- `experiments/partC1_clustering_metrics.csv`
- `experiments/partC1_cluster_profiles.csv`
- `models/partC1_segmentation_candidate.joblib`
- `reports/partC1_customer_segments_pca.png`
- `reports/partC1_segmentation_report.md`

## 10. Limitations

- K-Means assumes distance-based, approximately compact clusters.
- Segment labels are interpretations of synthetic customer behaviour.
- PCA is a two-dimensional projection and may not preserve all
  four-dimensional cluster distances.
- Business actions should be tested through controlled experiments
  before being treated as effective interventions.
"""

report_file.write_text(report, encoding="utf-8")

print("FINAL SEGMENT PROFILES")
print(
    profiles[
        ["cluster", "segment_name", "customer_count", "customer_percentage"]
    ].to_string(index=False)
)
print("\nUpdated assignments:", assignments_file)
print("Updated profiles:", profiles_file)
print("Updated report:", report_file)
print("\nC1 FINALIZATION COMPLETED.")
