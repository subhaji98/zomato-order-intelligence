# Part B1 — Delivery-Time Prediction (ETA Regression)

## 1. Objective

Build a machine-learning regression model to predict food delivery time in minutes using order details and delivery conditions.

## 2. Dataset

- Training dataset: 9,568 rows
- Test dataset: 2,392 rows
- Validation subset: 1,914 rows
- Training subset during validation: 7,654 rows
- Target: `delivery_time_min`
- Predictor features: 14

## 3. Feature Engineering and Leakage Prevention

Excluded the following fields:
- `delivery_time_min`: target variable
- `cancelled` and `refund_issued`: outcome leakage
- `order_id`, `customer_id`, `restaurant_id`: identifiers
- `order_ts`: raw timestamp

Created time features:
- Order hour
- Day of week
- Month
- Weekend indicator
- Peak-hour indicator

Numerical features were median-imputed and standardized. Categorical features were imputed using the most frequent value and one-hot encoded.

## 4. Experiments

A total of 24 experiment records were generated.

Models included:
- Mean baseline
- Linear Regression
- KNN regression (K=3 to 31)
- Ridge, Lasso and ElasticNet with cross-validation
- Random Forest with out-of-bag evaluation
- Ridge Grid Search
- HistGradientBoosting Randomized Search (20 parameter combinations)
- XGBoost with early stopping

## 5. Validation Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| XGBoost | 3.640 | 5.010 | 0.8774 |
| HistGradientBoosting | 3.648 | 5.019 | 0.8769 |
| Lasso | 3.680 | 4.989 | 0.8784 |
| ElasticNet | 3.683 | 4.992 | 0.8783 |
| Linear Regression | 3.683 | 4.993 | 0.8782 |
| Random Forest | 3.873 | 5.250 | 0.8654 |
| Mean baseline | 11.287 | 14.309 | -0.0002 |

XGBoost was selected based on validation MAE.

## 6. Final Test Results

The final XGBoost model used 160 boosting rounds, based on the early-stopping iteration selected during validation.

| Metric | Test result |
|---|---:|
| MAE | 3.6622 minutes |
| RMSE | 5.0716 minutes |
| R² | 0.8818 |

The final model was retrained using all 9,568 training rows. The test set was not used for model selection.

## 7. Model Artifact

- Model: `models/eta_model.joblib`
- Compressed size: 0.214 MB
- Checksum: `models/eta_model.sha256`
- SHA-256: `8103fb2948be7afcb6ef0fcc9970827c1e7da3ded02810ed17ee250f27cdf7b5`

## 8. Verification

- Model loading: PASS
- Predictions generated: 2,392
- All predictions finite: PASS
- Saved metrics match final evaluation: PASS
- SHA-256 checksum comparison: PASS

## 9. Deliverables

- `scripts/partB_eta.py`
- `experiments/partB_eta_experiments.csv`
- `models/eta_model.joblib`
- `models/eta_model.sha256`
- `reports/partB_eta_residuals_by_city_distance.csv`
- `reports/partB_eta_residual_plot.png`
- `reports/partB1_eta_report.md`
- `docs/verification_log.md`

## 10. Conclusion

The XGBoost ETA regression model achieved a test MAE of approximately 3.66 minutes and an R² score of approximately 0.882. The model was successfully saved, loaded and verified against the complete test dataset.

Part B1 training and artifact verification are complete.
