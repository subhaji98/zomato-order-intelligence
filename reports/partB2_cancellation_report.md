# Part B2 — Cancellation-Risk Classification

## 1. Objective

Develop a machine-learning classification system to predict whether a Zomato order will be cancelled.

## 2. Dataset

- Training dataset: 9,568 rows
- Training rows used for model fitting: 7,654
- Validation rows: 1,914
- Test rows: 2,392
- Training cancellations: 626
- Training non-cancellations: 8,942
- Cancellation rate: 6.54%

The target variable is `cancelled`.

Identifier columns, `refund_issued`, and `delivery_time_min` were excluded to prevent leakage.

## 3. Models Compared

Three classification algorithms were evaluated:

1. Logistic Regression with balanced class weights.
2. Random Forest with balanced class weights.
3. XGBoost with scale_pos_weight to address class imbalance.

Logistic Regression achieved the highest validation PR-AUC of 0.2877 and was selected for the initial final model.

## 4. Final Model Test Results

- Model: Logistic Regression
- Decision threshold: 0.72
- Precision: 0.2897
- Recall: 0.4650
- F1-score: 0.3570
- PR-AUC: 0.3008
- ROC-AUC: 0.8034

### Confusion Matrix

| Actual / Predicted | Not cancelled | Cancelled |
|---|---:|---:|
| Not cancelled | 2,056 | 179 |
| Cancelled | 84 | 73 |

The model correctly identified 73 of the 157 cancelled orders in the test dataset.

## 5. Probability Calibration

A separate Logistic Regression model was calibrated using sigmoid calibration with five-fold cross-validation within the training data.

Calibrated model test results:

- Precision: 0.2462
- Recall: 0.5159
- F1-score: 0.3333
- PR-AUC: 0.3008
- ROC-AUC: 0.8035
- Brier score: 0.0531
- Log loss: 0.1986
- Selected validation threshold: 0.12

The calibrated model achieved higher cancellation recall but lower precision and F1 than the original model.

Both model artifacts were retained for comparison.

## 6. SHAP Explainability

SHAP version 0.54.1 was used to explain the original Logistic Regression model using a reproducible sample of 500 training orders.

The five highest-ranked features by mean absolute SHAP value were:

| Feature | Mean Absolute SHAP |
|---|---:|
| Rider load | 0.4432 |
| Distance | 0.4091 |
| Items | 0.3966 |
| Promo used | 0.3157 |
| COD payment | 0.2932 |

These values measure the magnitude of each feature's contribution to model output. They do not establish causation.

## 7. Generated Artifacts

- `models/cancellation_model.joblib`
- `models/cancellation_model_calibrated.joblib`
- `reports/partB2_cancellation_report.json`
- `reports/partB2_calibration_report.json`
- `reports/partB2_calibration_plot.png`
- `reports/partB2_shap_feature_importance.csv`
- `reports/partB2_shap_summary.png`
- `reports/partB2_shap_importance.png`
- `reports/partB2_shap_report.json`
- `experiments/partB2_cancellation_leaderboard.csv`
- `experiments/partB2_threshold_tuning.csv`
- `experiments/partB2_calibrated_thresholds.csv`

## 8. Verification

- Classification model training: PASS
- Three-model comparison: PASS
- Validation-based threshold selection: PASS
- Final test evaluation: PASS
- Original model loading: PASS
- 2,392 finite test predictions: PASS
- SHA-256 checksum generated: PASS
- Sigmoid calibration: PASS
- SHAP explainability: PASS

## 9. Conclusion

The cancellation-risk classification pipeline successfully compares three classification algorithms, addresses class imbalance, tunes the decision threshold, evaluates probability calibration, and explains model predictions using SHAP.

The original Logistic Regression model provides the stronger F1-score, while the calibrated model offers higher cancellation recall. The appropriate model depends on the operational trade-off between missed cancellations and false alerts.
