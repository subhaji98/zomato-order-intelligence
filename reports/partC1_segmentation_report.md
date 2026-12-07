# Part C1 — Customer Segmentation

## 1. Objective

Identify meaningful customer behaviour segments using order frequency,
average order value, promotion usage and late-night ordering behaviour.

## 2. Dataset

- Source: `data/customers.csv`
- Customer records: 1800
- Unique customer IDs: 1800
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

|       k |       wcss |   dunn_index |   silhouette_score |   minimum_cluster_size |   maximum_cluster_size |
|--------:|-----------:|-------------:|-------------------:|-----------------------:|-----------------------:|
| 2.00000 | 3587.04252 |      0.17405 |            0.53187 |              842.00000 |              958.00000 |
| 3.00000 |  900.64265 |      0.33418 |            0.70565 |              338.00000 |              842.00000 |
| 4.00000 |  811.79050 |      0.01084 |            0.46368 |              338.00000 |              620.00000 |
| 5.00000 |  741.75133 |      0.01377 |            0.29979 |              296.00000 |              433.00000 |
| 6.00000 |  702.14866 |      0.02817 |            0.28915 |              235.00000 |              338.00000 |
| 7.00000 |  667.21308 |      0.02817 |            0.28316 |              171.00000 |              340.00000 |

## 5. Final cluster selection

K=3 is selected because it has the highest Dunn Index
(0.33418) and the highest silhouette score
(0.70565) among the tested values.

The WCSS decreases substantially from K=2 to K=3 and then shows
smaller improvements for additional clusters. K=3 also produces
three reasonably sized and interpretable customer groups.

## 6. Customer segment profiles

|   cluster |   customer_count |   monthly_orders_mean |   avg_order_value_mean |   promo_share_mean |   late_night_share_mean |   customer_percentage | largest_city_group   | segment_name                        | recommended_action                                                                         |
|----------:|-----------------:|----------------------:|-----------------------:|-------------------:|------------------------:|----------------------:|:---------------------|:------------------------------------|:-------------------------------------------------------------------------------------------|
|         0 |              338 |                 5.076 |                647.268 |              0.150 |                   0.402 |                18.778 | Mumbai               | Premium Late-Night Customers        | Offer premium restaurant recommendations, late-night deals and reliable delivery options.  |
|         1 |              842 |                 3.063 |                280.618 |              0.101 |                   0.054 |                46.778 | Mumbai               | Low-Frequency Value Customers       | Use repeat-order incentives, affordable meal bundles and targeted re-engagement campaigns. |
|         2 |              620 |                 9.008 |                421.314 |              0.451 |                   0.097 |                34.444 | Mumbai               | Frequent Promotion-Driven Customers | Offer personalized coupons, loyalty rewards and cross-restaurant recommendations.          |

## 7. Segment interpretation and business actions

### Cluster 0 — Premium Late-Night Customers

- Customers: 338 (18.78%)
- Average monthly orders: 5.076
- Average order value: INR 647.268
- Promotion share: 0.150
- Late-night share: 0.402
- Action: Premium restaurant recommendations, late-night deals and reliable delivery options.

### Cluster 1 — Low-Frequency Value Customers

- Customers: 842 (46.78%)
- Average monthly orders: 3.063
- Average order value: INR 280.618
- Promotion share: 0.101
- Late-night share: 0.054
- Action: Repeat-order incentives, affordable meal bundles and targeted re-engagement campaigns.

### Cluster 2 — Frequent Promotion-Driven Customers

- Customers: 620 (34.44%)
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
