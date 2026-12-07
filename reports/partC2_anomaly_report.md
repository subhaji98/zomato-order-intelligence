# Part C2 — Anomaly Detection

## 1. Dataset

- Clean orders: 11960
- Known anomalies: 120
- Normal orders: 11840
- Matched ground-truth IDs: 120
- Numeric features: items, order_value_inr, distance_km, prep_time_min, rider_load, delivery_time_min
- Missing numeric feature cells: 1198

Ground-truth IDs were used only for evaluation, not as input features.

## 2. Methods

- Z-score: flag if any feature has absolute Z-score greater than 3.
- IQR: flag if any feature falls outside the 1.5 × IQR fences.
- Isolation Forest: contamination values 0.005, 0.01 and 0.02.
- Missing values for Isolation Forest were median-imputed.
- Isolation Forest used 300 trees and random state 42.

## 3. Evaluation results

| method                   |   flagged_orders |   true_positives |   false_positives |   true_negatives |   false_negatives |   precision |   recall |   f1_score |
|:-------------------------|-----------------:|-----------------:|------------------:|-----------------:|------------------:|------------:|---------:|-----------:|
| Z-score (threshold=3)    |              382 |              120 |               262 |            11578 |                 0 |     0.31414 |  1.00000 |    0.47809 |
| IQR (1.5 multiplier)     |              661 |              120 |               541 |            11299 |                 0 |     0.18154 |  1.00000 |    0.30730 |
| Isolation Forest (0.005) |               60 |               59 |                 1 |            11839 |                61 |     0.98333 |  0.49167 |    0.65556 |
| Isolation Forest (0.010) |              120 |              110 |                10 |            11830 |                10 |     0.91667 |  0.91667 |    0.91667 |
| Isolation Forest (0.020) |              240 |              120 |               120 |            11720 |                 0 |     0.50000 |  1.00000 |    0.66667 |

## 4. F1-based comparison

| method                   |   flagged_orders |   true_positives |   false_positives |   true_negatives |   false_negatives |   precision |   recall |   f1_score |
|:-------------------------|-----------------:|-----------------:|------------------:|-----------------:|------------------:|------------:|---------:|-----------:|
| Isolation Forest (0.010) |              120 |              110 |                10 |            11830 |                10 |     0.91667 |  0.91667 |    0.91667 |
| Isolation Forest (0.020) |              240 |              120 |               120 |            11720 |                 0 |     0.50000 |  1.00000 |    0.66667 |
| Isolation Forest (0.005) |               60 |               59 |                 1 |            11839 |                61 |     0.98333 |  0.49167 |    0.65556 |
| Z-score (threshold=3)    |              382 |              120 |               262 |            11578 |                 0 |     0.31414 |  1.00000 |    0.47809 |
| IQR (1.5 multiplier)     |              661 |              120 |               541 |            11299 |                 0 |     0.18154 |  1.00000 |    0.30730 |

Best method by F1 in this experiment: **Isolation Forest (0.010)** (F1=0.91667).

This is an empirical ranking against the supplied synthetic ground truth, not proof that the method generalizes to real orders.

## 5. Sensitivity analysis

Compare Isolation Forest precision, recall, F1 and flagged-order counts across the three contamination settings. Higher contamination generally increases the number of flagged orders, but may also increase false positives.

## 6. Output artifacts

- `scripts/partC2_anomaly_detection.py`
- `experiments/partC2_anomaly_metrics.csv`
- `data/partC2_anomaly_predictions.csv`
- `reports/partC2_anomaly_report.md`

## 7. Limitations

- Z-score and IQR use univariate feature thresholds combined with an OR rule.
- Isolation Forest is unsupervised, but its contamination parameter controls the expected proportion of flagged observations.
- Median imputation can affect anomaly scores for rows with missing features.
- The supplied truth set represents injected synthetic anomalies, so real-world anomaly patterns may differ.


## 8. Final findings and recommended configuration

The best-performing configuration in this experiment is
**Isolation Forest (0.010)**, selected by F1-score.

- Flagged orders: 120
- True positives: 110
- False positives: 10
- True negatives: 11830
- False negatives: 10
- Precision: 0.91667
- Recall: 0.91667
- F1-score: 0.91667

### Contamination sensitivity

| method                   |   flagged_orders |   true_positives |   false_positives |   true_negatives |   false_negatives |   precision |   recall |   f1_score |
|:-------------------------|-----------------:|-----------------:|------------------:|-----------------:|------------------:|------------:|---------:|-----------:|
| Isolation Forest (0.005) |               60 |               59 |                 1 |            11839 |                61 |     0.98333 |  0.49167 |    0.65556 |
| Isolation Forest (0.010) |              120 |              110 |                10 |            11830 |                10 |     0.91667 |  0.91667 |    0.91667 |
| Isolation Forest (0.020) |              240 |              120 |               120 |            11720 |                 0 |     0.50000 |  1.00000 |    0.66667 |

At contamination 0.005, the model is conservative and misses many
known anomalies. At 0.020, recall reaches 1.0 but false positives
increase. At 0.010, precision and recall are balanced.

The 0.010 configuration is therefore recommended for this synthetic
dataset. This setting should not be assumed optimal for production data:
contamination must be validated against representative, independently
reviewed examples.

## 9. Evaluation limitations

- The injected anomaly truth represents a specific synthetic pattern,
  especially unusually high item counts and order values.
- Results may not generalize to naturally occurring fraud, operational
  errors or unusual but legitimate orders.
- The unsupervised models were fitted to the full cleaned dataset;
  ground-truth labels were used only for evaluation.
- The selected contamination value was compared against this known
  evaluation set, so it is an evaluation-informed choice, not an
  independently validated production threshold.

## 10. Additional experiment artifact

- `experiments/partC2_sensitivity.csv`
