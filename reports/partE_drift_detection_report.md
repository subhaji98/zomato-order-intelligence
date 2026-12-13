# Part E5: Data and Model Input Drift Detection

## Objective

Compare incoming feature distributions against the training reference dataset.

## Datasets

- Reference: data/train.csv (9568 rows)
- Current simulation: data/test.csv (2392 rows)
- Monitored ETA input features: 14

## Detection Method

- Population Stability Index (PSI) for numerical and categorical features.
- Missing-value-rate comparison for every monitored feature.
- PSI warning threshold: 0.1
- PSI alert threshold: 0.2
- Missing-rate warning threshold: 5% absolute change

## Feature Results

| Feature | Type | PSI | Reference Missing | Current Missing | Status |
|---|---|---:|---:|---:|---|
| city | categorical | 0.002264 | 0.00% | 0.00% | PASS |
| items | numeric | 0.000893 | 0.00% | 0.00% | PASS |
| order_value_inr | numeric | 0.001771 | 0.00% | 0.00% | PASS |
| distance_km | numeric | 0.002610 | 4.06% | 3.80% | PASS |
| prep_time_min | numeric | 0.002428 | 2.99% | 3.09% | PASS |
| rider_load | numeric | 0.000993 | 2.94% | 3.26% | PASS |
| weather | categorical | 0.000682 | 2.02% | 1.92% | PASS |
| payment_mode | categorical | 0.001161 | 0.00% | 0.00% | PASS |
| promo_used | categorical | 0.000308 | 0.00% | 0.00% | PASS |
| order_hour | numeric | 0.004693 | 0.00% | 0.00% | PASS |
| order_dayofweek | numeric | 0.000635 | 0.00% | 0.00% | PASS |
| order_month | numeric | 0.001734 | 0.00% | 0.00% | PASS |
| is_weekend | numeric | 0.000000 | 0.00% | 0.00% | PASS |
| is_peak_hour | numeric | 0.000000 | 0.00% | 0.00% | PASS |

## Summary

- Passed: 14
- Warnings: 0
- Alerts: 0
- Overall status: **PASS**

## Limitations

- The test dataset is a synthetic held-out simulation, not live production traffic.
- PSI indicates distribution changes, not model accuracy degradation.
- Thresholds are project-defined monitoring heuristics.
- A detected feature shift requires investigation and does not automatically mean retraining is necessary.
- This script monitors ETA model inputs; it does not measure prediction error or concept drift.

## Automated Test Verification

The complete project test suite was executed after implementing drift detection.

- Total tests: 16
- Passed: 16
- Failed: 0
- Execution time: 40.82 seconds
- Result: PASS

Drift detection-specific tests: 5/5 passed.
API and observability tests: 11/11 passed.

A non-blocking PytestRemovedIn10Warning was emitted by the installed AnyIO pytest plugin. It did not affect test execution or results.

## Automated Test Verification

The complete project test suite was executed after implementing drift detection.

- Total tests: 16
- Passed: 16
- Failed: 0
- Execution time: 40.82 seconds
- Result: PASS

Drift detection-specific tests: 5/5 passed.
API and observability tests: 11/11 passed.

A non-blocking PytestRemovedIn10Warning was emitted by the installed AnyIO pytest plugin. It did not affect test execution or results.
