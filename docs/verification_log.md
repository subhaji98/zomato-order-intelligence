
## Part B1 ï¿½ ETA Regression Verification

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

## Part D3 - Retrieval Evaluation Verification

- Help-center documents: 18
- Golden questions: 16
- Dense model: sentence-transformers/all-MiniLM-L6-v2
- Cross-encoder: cross-encoder/ms-marco-MiniLM-L-6-v2
- BM25 implementation: rank-bm25
- Hybrid method: Reciprocal Rank Fusion (RRF)
- Evaluation methods: 4
- Total evaluation records: 64
- Duplicate question/method records: 0
- Missing top-1 predictions: 0

### Retrieval Metrics

| Method | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---:|---:|---:|---:|
| Dense | 0.8125 | 0.8750 | 0.9375 | 0.8529 |
| Cross-encoder | 0.7500 | 0.8125 | 0.8125 | 0.7960 |
| Hybrid RRF | 0.5625 | 0.6875 | 0.8750 | 0.6814 |
| BM25 | 0.3750 | 0.6875 | 0.6875 | 0.5496 |

- Best method by MRR: Dense
- Overall expected-document top-5 retrieval: 53/64
- Per-question evaluation CSV: PASS
- Detailed rankings CSV: PASS
- Aggregate summary CSV: PASS
- Evaluation report: PASS
- Four retrieval methods evaluated on all 16 questions: PASS




## Part D4 - Grounded Answers and Similarity Guardrail Verification

- Help-center documents: 18
- Golden questions: 16
- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- Similarity threshold: 0.48
- Threshold calibration: PASS
- Calibration accepted precision: 1.0000
- Calibration coverage: 0.5625
- Grounded answers generated: 9
- Questions abstained: 7
- Incorrect accepted sources: 0
- Grounded answer accepted precision: 1.0000
- Grounded answer coverage: 0.5625
- Unsupported questions tested: 5
- Unsupported questions correctly rejected: 5
- Unsupported-question guardrail: PASS
- Calibration CSV and report: PASS
- Grounded answers CSV and report: PASS
- Guardrail test CSV and report: PASS

### D4 Limitations

- Calibration uses a small synthetic golden set of 16 questions.
- Negative guardrail evaluation uses five unrelated questions.
- Answers are extractive and return the retrieved policy text rather than generated conversational responses.
- Similarity threshold performance is not a production guarantee.

### D4 Overall Verification

- Policy-grounded answers: PASS
- Similarity-based abstention: PASS
- Unsupported-question rejection: PASS
- Artifact verification: PASS

## Part D5 - Input and Output Guardrails Verification

- Input guardrail tests: 8/8 PASS
- Output guardrail tests: 8/8 PASS
- Total tests: 16
- Failed tests: 0
- Input validation, injection detection and PII redaction: PASS
- Output validation, grounding and internal-information leakage checks: PASS
- Evaluation summary CSV: `experiments/partD5_guardrail_summary.csv`
- Evaluation report: `reports/partD5_guardrail_report.md`

### D5 Limitations
- Tests use a small manually defined test set.
- Pattern-based PII detection is not comprehensive.
- Passing the tests is not a production security guarantee.

### D5 Overall Verification
- Input guardrails: PASS
- Output guardrails: PASS
- Artifact generation: PASS

## Part D6 - Final Support Assistant Evaluation

- Ticket classification unique-message accuracy: 1.0000
- Ticket classification unique-message macro F1: 1.0000
- Persistent ChromaDB index verification: PASS
- Dense retrieval Hit@1: 0.8125
- Dense retrieval Hit@5: 0.9375
- Dense retrieval MRR: 0.8529
- Grounded answers accepted: 9/16
- Grounded answer precision: 1.0000
- Grounded answer coverage: 0.5625
- Unsupported-question tests: 5/5 PASS
- Input/output guardrail tests: 16/16 PASS
- Final scorecard: `experiments/partD6_final_scorecard.csv`
- Final evaluation report: `reports/partD6_final_evaluation_report.md`

### D6 Limitations
- Evaluation datasets are synthetic and relatively small.
- Similarity threshold calibration and answer evaluation use the same golden set.
- Perfect ticket classification metrics should not be interpreted as production performance.
- Further independent testing is required before deployment.

### D6 Overall Verification
- Final evaluation script: PASS
- Scorecard generation: PASS
- Final report generation: PASS

## Part E1 - FastAPI Automated Tests

- Test file: `tests/test_api.py`
- Test framework: pytest 9.2.0
- Python: 3.14.0
- Total tests: 8
- Passed: 8
- Failed: 0
- Result: PASS
- Coverage: API endpoints, model metadata, ETA prediction, cancellation prediction, grounded support, prompt-injection rejection and invalid input validation.
- Note: One AnyIO deprecation warning; no test failures.

## Part E2 - Docker Deployment

- [x] Docker image built successfully.
- [x] Container started successfully.
- [x] FastAPI startup completed.
- [x] Health endpoint returned status ok.
- [x] ETA prediction tested inside Docker.
- [x] Cancellation-risk prediction tested inside Docker.
- [x] Support assistant tested inside Docker.
- [x] Grounded support answer and output guardrail verified.
- [x] All 18 support documents loaded.


## Part E3 - Automated Release Gates

- [x] Required project artifacts verified.
- [x] ETA model loading verified.
- [x] ETA SHA-256 checksum verified.
- [x] ETA MAE release threshold passed.
- [x] ETA R-squared release threshold passed.
- [x] Cancellation model loading verified.
- [x] Cancellation PR-AUC threshold passed.
- [x] Cancellation recall threshold passed.
- [x] Dense retrieval Hit@5 threshold passed.
- [x] Grounded-answer precision threshold passed.
- [x] Unsupported-question guardrails passed (5/5).
- [x] Input/output guardrails passed (16/16).
- [x] API automated tests passed (8/8).
- [x] Final release decision: PASS (13/13 checks).

Report: reports/partE_release_gate_report.md
Script: scripts/partE_release_gates.py


## Part E4 - Structured Logging and Metrics

- [x] Custom JSON logging formatter implemented.
- [x] Structured request logs include timestamps, log levels, request IDs, HTTP methods, endpoint paths, status codes and durations.
- [x] Unique UUID request IDs generated by HTTP middleware.
- [x] X-Request-ID response header verified.
- [x] API request and error counters implemented.
- [x] HTTP status-code counts implemented.
- [x] Per-endpoint request counts implemented.
- [x] Average and maximum response-time metrics implemented.
- [x] GET /metrics endpoint verified.
- [x] JSON log formatter verified.
- [x] Existing API tests passed.
- Total API tests: 11
- Passed: 11
- Failed: 0
- Result: PASS

Report: reports/partE_observability_report.md
Test file: tests/test_api.py

### E4 Limitations
- Metrics are held in application memory and reset on restart.
- Metrics are not shared across multiple application workers.
- External monitoring and persistent metrics storage are not configured.
- Passing tests does not guarantee production security or reliability.

## Part E5 - Data and Model Input Drift Detection

**Status: PASS**

Implemented: `scripts/partE_drift_detection.py`

Reference dataset: `data/train.csv` (9,568 rows)  
Current evaluation dataset: `data/test.csv` (2,392 rows)

### Implementation
- Monitored all 14 ETA model input features.
- Applied the same feature engineering used by the ETA model.
- Implemented Population Stability Index (PSI) for numerical and categorical features.
- Monitored missing-value rate changes.
- Added PASS, WARNING and ALERT status thresholds.

### Results
- Features monitored: 14
- Features passed: 14
- Features with warnings: 0
- Features with alerts: 0
- Overall status: PASS
- Drift detected: No
- Largest observed PSI: 0.004693

### Automated Verification
- Drift-specific tests: 5/5 passed.
- Complete project test suite: 16/16 passed.
- Failed tests: 0.

### Generated Outputs
- `reports/partE_drift_feature_results.csv`
- `reports/partE_drift_summary.json`
- `reports/partE_drift_detection_report.md`

### Limitations
The current dataset comparison uses a synthetic held-out test set rather than a live production data stream. PSI thresholds are project-defined heuristics. This monitoring detects input distribution changes; it does not independently detect concept drift or guarantee model accuracy.
## Part E6 — Responsible AI and Fairness Evaluation

**Status:** PASS

### Implementation
- Created `scripts/partE_fairness.py`.
- Evaluated the existing Logistic Regression cancellation model on the untouched test dataset.
- Reused the original model threshold of 0.72 without retraining or threshold modification.
- Compared cancellation-risk predictions across Bengaluru, Delhi, Hyderabad, Mumbai, and Pune.
- Calculated actual cancellation rates, selection rates, precision, recall, false-positive rates, false-negative rates, accuracy, and group disparities.
- Generated city-level CSV, JSON summary, and Markdown report.

### Key Results
- Test records evaluated: 2,392
- Geographic groups evaluated: 5
- Selection-rate difference: 0.0495
- Recall difference: 0.2184
- False-positive-rate difference: 0.0460
- Selection-rate minimum/maximum ratio: 0.6176

### Automated Verification
- Fairness-specific tests: 5 passed
- Complete project test suite: 21 passed, 0 failed
- JSON summary validation: PASS

### Responsible AI Limitations
- City is a geographic comparison group, not a demographic protected attribute.
- No demographic protected attributes are available.
- Group disparities are descriptive and do not establish discrimination or causation.
- No confidence intervals or statistical significance tests are included.
- Synthetic test data cannot establish fairness in a real-world population.
- No universal fairness pass/fail threshold is imposed.

### Generated Artifacts
- `scripts/partE_fairness.py`
- `tests/test_fairness.py`
- `reports/partE_fairness_by_city.csv`
- `reports/partE_fairness_summary.json`
- `reports/partE_fairness_report.md`

### Verification Outcome
Part E6 fairness evaluation and automated tests completed successfully.
