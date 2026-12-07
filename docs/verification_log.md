
## Part B1 � ETA Regression Verification

- Training dataset: 9,568 rows
- Test dataset: 2,392 rows
- Predictor features: 14
- Experiment records: 24
- Selected model: XGBoost
- Test MAE: 3.6622
- Test RMSE: 5.0716
- Test R2: 0.881760
- Model size: 0.214 MB
- Model load test: PASS
- Prediction count: 2,392
- Finite predictions: PASS
- SHA-256 verification: PASS
- Checksum: 8103fb2948be7afcb6ef0fcc9970827c1e7da3ded02810ed17ee250f27cdf7b5

## Part B2 - Cancellation Risk Classification Verification

- Training dataset: 9,568 rows
- Test dataset: 2,392 rows
- Cancellation rate: 6.54%
- Models compared: Logistic Regression, Random Forest, XGBoost
- Selected model: Logistic Regression
- Selection metric: Validation PR-AUC = 0.2877
- Test precision: 0.2897
- Test recall: 0.4650
- Test F1-score: 0.3570
- Test PR-AUC: 0.3008
- Test ROC-AUC: 0.8034
- Selected threshold: 0.72
- Confusion matrix: [[2056, 179], [84, 73]]
- Model load test: PASS
- Prediction count: 2,392
- Finite probabilities: PASS
- SHA-256: C6D540F63B0F3176178EC089BEF5936A776DAA1F20B7A19246CD96299CF76DDB

### Calibration
- Method: Sigmoid calibration
- Cross-validation folds: 5
- Test Brier score: 0.0531
- Test log loss: 0.1986
- Calibrated threshold: 0.12

### Explainability
- Method: SHAP LinearExplainer
- Explained samples: 500
- Top feature: rider_load
- SHAP importance report: PASS


## Part B3 - PyTorch Neural Network Verification

- Architecture: 64 -> 32 -> 1
- Framework: PyTorch 2.15.0+cpu
- Training rows: 7,654
- Validation rows: 1,914
- Test rows: 2,392
- Best epoch: 20
- Best validation PR-AUC: 0.28996
- Selected threshold: 0.77
- Test precision: 0.29703
- Test recall: 0.38217
- Test F1: 0.33426
- Test PR-AUC: 0.29724
- Test ROC-AUC: 0.77073
- Early stopping: PASS
- Model saved: cancel_mlp.pt
- Training history saved: PASS
- Model reload verification: Pending
