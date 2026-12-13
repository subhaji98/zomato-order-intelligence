# Zomato Order Intelligence Platform

An end-to-end machine learning and MLOps project for a fictional, synthetic food-delivery platform inspired by Zomato.

The platform combines delivery-time prediction, cancellation-risk classification, customer intelligence, a retrieval-augmented support assistant, REST API serving, Docker packaging, automated release gates, observability, drift detection, and responsible AI evaluation.

> **Project scope:** This project uses synthetic data for educational and demonstration purposes. It is not an official Zomato product and is not intended for real-world operational decisions.

## 1. Project Objectives

The platform addresses five main objectives:

1. Predict estimated delivery time for customer orders.
2. Estimate the probability of order cancellation.
3. Identify customer segments, anomalous orders, and restaurant recommendations.
4. Provide grounded customer-support answers using a knowledge base.
5. Deploy and monitor the machine learning application with testing, release gates, drift checks, and fairness analysis.

## 2. Technology Stack

| Area | Technologies |
|---|---|
| Language | Python 3.14 |
| Data processing | Pandas, NumPy, SciPy |
| Machine learning | Scikit-learn, XGBoost |
| Explainability | SHAP |
| Neural network | PyTorch |
| Recommendation | Collaborative filtering |
| Retrieval | Sentence Transformers, ChromaDB, BM25 |
| API | FastAPI, Pydantic, Uvicorn |
| Testing | Pytest, HTTPX |
| Deployment | Docker |
| Version control | Git and GitHub |

## 3. Project Architecture

```text
Synthetic Order Data
        |
        v
Data Cleaning and Validation
        |
        v
Feature Engineering
        |
        +---------------------------+
        |                           |
        v                           v
ETA Prediction              Cancellation Risk
(XGBoost Regressor)         (Logistic Regression)
        |                           |
        |                     PyTorch Challenger
        |                           |
        +-------------+-------------+
                      |
                      v
             Customer Intelligence
             - Customer Segmentation
             - Anomaly Detection
             - Restaurant Recommendation
                      |
                      v
             Support Assistant
             - Ticket Classification
             - Document Retrieval
             - Grounded Answers
             - Input/Output Guardrails
                      |
                      v
                 FastAPI
                      |
                      v
                   Docker
                      |
                      v
             MLOps and Monitoring
             - Automated Release Gates
             - Structured Logging
             - API Metrics
             - Data Drift Detection
             - Fairness Evaluation
```

## 4. Repository Structure

```text
zomato-order-intelligence/
|
+-- app/
|   +-- main.py
|
+-- data/
|   +-- Synthetic datasets and support knowledge base
|
+-- docs/
|   +-- verification_log.md
|
+-- experiments/
|
+-- guardrails/
|
+-- logs/
|
+-- mlops/
|
+-- models/
|   +-- Trained model artifacts and retrieval index
|
+-- prompts/
|
+-- reports/
|   +-- Model evaluation reports
|   +-- API test report
|   +-- Release gate report
|   +-- Observability report
|   +-- Drift detection results
|   +-- Fairness evaluation results
|
+-- scripts/
|   +-- Part A: Data preparation
|   +-- Part B: ETA and cancellation models
|   +-- Part C: Customer intelligence
|   +-- Part D: Support assistant
|   +-- Part E: MLOps and responsible AI
|
+-- src/
|
+-- tests/
|   +-- API, drift detection, and fairness tests
|
+-- Dockerfile
+-- .dockerignore
+-- .gitignore
+-- requirements.txt
+-- requirements-api.txt
+-- README.md
```

## 5. Model Development and Results

### Part A — Data Preparation

- Generated and validated synthetic order data.
- Prepared cleaned datasets and reproducible train/test splits.
- Checked data quality and feature consistency.

### Part B — Machine Learning

**Delivery-time prediction**

- Selected model: XGBoost Regressor.
- Test MAE: 3.6622 minutes.
- Test RMSE: 5.0716 minutes.
- Test R²: 0.881760.

**Cancellation-risk prediction**

- Selected model: Logistic Regression.
- Decision threshold: 0.72.
- Test precision: 0.2897.
- Test recall: 0.4650.
- Test F1: 0.3570.
- Test PR-AUC: 0.3008.
- Test ROC-AUC: 0.8034.

**Neural network challenger**

- Implemented a PyTorch neural network.
- Test PR-AUC: 0.29724.
- Test ROC-AUC: 0.77073.

The neural network was evaluated as a challenger rather than automatically replacing the selected Logistic Regression model.

### Part C — Customer Intelligence

- Customer segmentation using K-Means.
- Anomaly detection using Isolation Forest.
- Item-based collaborative filtering for restaurant recommendations.

Selected results:

- Segmentation: 3 customer groups.
- Anomaly detection F1: 0.91667.
- Item-based recommender RMSE: 1.171294.
- Recommendation coverage: 49.71%.

### Part D — Support Assistant

- Ticket classification and triage.
- Dense retrieval using Sentence Transformers.
- BM25 and hybrid retrieval evaluation.
- Cross-encoder reranking experiments.
- Grounded support answers.
- Input and output guardrails.

Selected evaluation results:

- Ticket triage accuracy: 1.0 on the evaluated split.
- Dense retrieval Hit@5: 0.9375.
- Grounded-answer coverage: 56.25%.
- Unsupported-answer guardrail tests: 5/5 passed.
- Input/output guardrail tests: 16/16 passed.

These results are based on a small synthetic evaluation dataset and should not be interpreted as production performance.

## 6. API Endpoints

The FastAPI application is implemented in `app/main.py`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health and model status |
| GET | `/info` | Model and application information |
| GET | `/metrics` | Request and latency metrics |
| POST | `/predict/eta` | Delivery-time prediction |
| POST | `/predict/cancel-risk` | Cancellation-risk prediction |
| POST | `/support/ask` | Grounded customer-support answer |

### Run the API locally

Install the API dependencies:

```powershell
python -m pip install -r requirements-api.txt
```

Start the application from the repository root:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open the following URLs in a browser:

- API root: http://127.0.0.1:8000/
- Health: http://127.0.0.1:8000/health
- API information: http://127.0.0.1:8000/info
- Metrics: http://127.0.0.1:8000/metrics
- Interactive API documentation: http://127.0.0.1:8000/docs

The application requires its model artifacts, support knowledge base, and guardrail files to be present.

## 7. Docker Deployment

The Dockerfile packages the FastAPI application and its inference dependencies.

### Build the Docker image

```powershell
docker build -t zomato-order-intelligence:1.0 .
```

### Run the container

```powershell
docker run -d --name zomato-api -p 8000:8000 zomato-order-intelligence:1.0
```

### Check container status

```powershell
docker ps
```

### Verify application health

```powershell
Invoke-RestMethod http://localhost:8000/health
```

### View container logs

```powershell
docker logs zomato-api
```

### Stop the container

```powershell
docker stop zomato-api
```

### Remove the container

```powershell
docker rm zomato-api
```

## 8. Automated Testing

Run the complete test suite from the repository root:

```powershell
python -m pytest -v
```

The verified test suite currently contains:

- API endpoint and validation tests.
- Support-answer and prompt-injection tests.
- Request ID, metrics, and JSON logging tests.
- Drift detection tests.
- Fairness metric calculation tests.

Latest verified result:

**21 passed, 0 failed.**

One non-blocking AnyIO/pytest deprecation warning was observed during testing.

## 9. MLOps and Release Gates

The project includes automated release checks covering:

- Required model and report artifacts.
- Model loading and checksum verification.
- ETA model quality thresholds.
- Cancellation model quality thresholds.
- Retrieval evaluation.
- Grounded-answer precision.
- Guardrail test results.
- API test results.

The release-gate evaluation completed with 13 checks passed and 0 failed.

The configured thresholds are project-specific evaluation criteria, not universal production standards.

## 10. Observability

The API implements:

- Structured JSON logging.
- Request identifiers.
- HTTP status tracking.
- Request duration measurement.
- Request and error counters.
- Average and maximum latency metrics.
- A `/metrics` endpoint.

The metrics are maintained in memory and reset when the application restarts. They are not a replacement for a persistent production monitoring system.

## 11. Data Drift Detection

The drift detection implementation compares reference training data with the held-out test dataset.

It evaluates:

- Numeric feature distribution changes.
- Categorical feature distribution changes.
- Missing-value rate changes.
- Population Stability Index (PSI).

Project thresholds:

- PSI warning: 0.10.
- PSI alert: 0.20.
- Missing-rate warning: 0.05.

The evaluated dataset produced 14 passing feature checks, with no warning or alert.

This is a distribution-drift assessment, not a direct measurement of model accuracy or concept drift.

## 12. Responsible AI and Fairness

The cancellation-risk model was evaluated across five geographic groups:

- Bengaluru
- Delhi
- Hyderabad
- Mumbai
- Pune

The audit compares:

- Actual cancellation rate.
- Prediction selection rate.
- Precision and recall.
- False-positive and false-negative rates.
- Accuracy.
- Maximum-minus-minimum group disparities.

The evaluation uses the original Logistic Regression model and its existing 0.72 decision threshold.

Important limitations:

- City is a geographic comparison group, not a demographic protected attribute.
- The synthetic dataset contains no demographic protected attributes.
- Group differences do not establish discrimination or causation.
- No confidence intervals or statistical significance tests are calculated.
- The evaluation does not constitute a formal fairness certification.

## 13. Reproducibility

The project uses pinned dependencies in:

- `requirements.txt` — complete project dependencies.
- `requirements-api.txt` — API runtime dependencies.

Install the complete project dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run commands from the repository root so scripts can resolve project data, models, and reports correctly.

Model artifacts and generated reports are maintained in the repository's project directories.

## 14. Known Limitations

1. All datasets are synthetic and do not represent actual Zomato customer or delivery records.
2. Model metrics are based on the project's generated train/test splits.
3. Cancellation prediction is an imbalanced classification problem.
4. Neural-network and classical-model results are not evidence of production superiority.
5. Support evaluation uses a limited knowledge base and a small golden question set.
6. Guardrails use defined test cases and do not guarantee protection against every possible attack or privacy issue.
7. Drift checks use statistical distribution comparisons and do not establish model degradation.
8. Fairness comparisons are descriptive geographic evaluations, not demographic fairness certification.
9. API metrics are in-memory and are not aggregated across multiple workers.
10. Production deployment would require broader independent data, security review, persistent monitoring, access controls, and human oversight.

## 15. Project Status

| Component | Status |
|---|---|
| Part A — Data preparation | Complete |
| Part B — Predictive models | Complete |
| Part C — Customer intelligence | Complete |
| Part D — Support assistant | Complete |
| Part E1–E2 — API and Docker | Complete |
| Part E3 — Release gates | Complete |
| Part E4 — Observability | Complete |
| Part E5 — Drift detection | Complete |
| Part E6 — Responsible AI | Complete |

## 16. Repository

GitHub: https://github.com/subhaji98/zomato-order-intelligence

Main development branch: `main`

---

**Project:** Zomato Order Intelligence Platform
**Purpose:** Educational machine learning, AI engineering, and MLOps capstone
**Data:** Synthetic
**API:** FastAPI
**Deployment:** Docker
