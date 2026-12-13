# Part E6 - Responsible AI and Fairness Evaluation

## 1. Objective

Evaluate cancellation-risk model performance across geographic groups using the untouched test dataset.

## 2. Evaluation Configuration

- Model: Logistic Regression
- Decision threshold: 0.7200
- Test rows: 2392
- Cities evaluated: 5
- Evaluation dataset: data/test.csv
- Existing model: models/cancellation_model.joblib

The original model and its saved threshold were reused. No model retraining or threshold modification was performed.

## 3. City-level Performance

| city      |   orders |   actual_cancellations |   actual_cancellation_rate |   predicted_cancellations |   selection_rate |   true_positives |   true_negatives |   false_positives |   false_negatives |   precision |   recall_tpr |   false_positive_rate |   false_negative_rate |   accuracy |
|:----------|---------:|-----------------------:|---------------------------:|--------------------------:|-----------------:|-----------------:|-----------------:|------------------:|------------------:|------------:|-------------:|----------------------:|----------------------:|-----------:|
| Bengaluru |      518 |                     33 |                     0.0637 |                        51 |           0.0985 |               11 |              445 |                40 |                22 |      0.2157 |       0.3333 |                0.0825 |                0.6667 |     0.8803 |
| Delhi     |      450 |                     25 |                     0.0556 |                        36 |           0.0800 |               11 |              400 |                25 |                14 |      0.3056 |       0.4400 |                0.0588 |                0.5600 |     0.9133 |
| Hyderabad |      426 |                     29 |                     0.0681 |                        46 |           0.1080 |               15 |              366 |                31 |                14 |      0.3261 |       0.5172 |                0.0781 |                0.4828 |     0.8944 |
| Mumbai    |      525 |                     29 |                     0.0552 |                        68 |           0.1295 |               16 |              444 |                52 |                13 |      0.2353 |       0.5517 |                0.1048 |                0.4483 |     0.8762 |
| Pune      |      473 |                     41 |                     0.0867 |                        51 |           0.1078 |               20 |              401 |                31 |                21 |      0.3922 |       0.4878 |                0.0718 |                0.5122 |     0.8901 |

## 4. Group Disparities

The following values are maximum-minus-minimum differences between city-level metrics.

| Metric | Minimum | Maximum | Difference |
|---|---:|---:|---:|
| actual_cancellation_rate | 0.0552 | 0.0867 | 0.0314 |
| selection_rate | 0.0800 | 0.1295 | 0.0495 |
| precision | 0.2157 | 0.3922 | 0.1765 |
| recall_tpr | 0.3333 | 0.5517 | 0.2184 |
| false_positive_rate | 0.0588 | 0.1048 | 0.0460 |
| false_negative_rate | 0.4483 | 0.6667 | 0.2184 |
| accuracy | 0.8762 | 0.9133 | 0.0371 |

Selection-rate minimum/maximum ratio: 0.6176

These are descriptive geographic-group comparisons. The selection-rate ratio is not a demographic fairness certification.

## 5. Responsible AI Limitations

1. City is used only as a geographic comparison group.
2. No demographic protected attributes are available.
3. Group-level metrics can be affected by sample sizes and different underlying cancellation rates.
4. No statistical confidence intervals or significance tests are included.
5. The synthetic evaluation cannot establish fairness in a real production population.
6. Differences in predictive performance do not by themselves prove discrimination or causation.

## 6. Generated Artifacts

- `reports/partE_fairness_by_city.csv`
- `reports/partE_fairness_summary.json`
- `reports/partE_fairness_report.md`

## 7. Conclusion

The audit provides a transparent comparison of cancellation-risk predictions across five cities. Any observed disparities should be investigated before operational use. No universal pass/fail fairness threshold is assumed.
