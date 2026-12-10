# Part D1 - Support Ticket Triage

## Objective

Classify incoming support tickets into six categories using
TF-IDF and Logistic Regression.

## Dataset

- Original ticket rows: 600
- Unique ticket messages: 172
- Training unique messages: 137
- Testing unique messages: 35
- Held-out ticket instances evaluated: 115

## Category Distribution

| Category | Ticket Count |
|---|---:|
| account | 97 |
| delivery_delay | 96 |
| food_quality | 94 |
| payment_failure | 103 |
| refund | 101 |
| wrong_item | 109 |

## Evaluation Method

A stratified split was performed on unique ticket messages.
All copies of a message were kept in the same partition.

The classifier was trained on unique training messages.
Evaluation was performed on all original ticket instances
belonging to the held-out messages.

- Random seed: 42
- Training/testing text overlap: 0

## Model

TF-IDF with unigram and bigram features,
followed by Logistic Regression.

## Test Ticket Instance Metrics

| Metric | Score |
|---|---:|
| Accuracy | 1.0000 |
| Macro Precision | 1.0000 |
| Macro Recall | 1.0000 |
| Macro F1 | 1.0000 |

## Unique Message Metrics

| Metric | Score |
|---|---:|
| Accuracy | 1.0000 |
| Macro Precision | 1.0000 |
| Macro Recall | 1.0000 |
| Macro F1 | 1.0000 |

## Classification Report

```text
                 precision    recall  f1-score   support

        account       1.00      1.00      1.00        22
 delivery_delay       1.00      1.00      1.00        14
   food_quality       1.00      1.00      1.00        17
payment_failure       1.00      1.00      1.00        19
         refund       1.00      1.00      1.00        17
     wrong_item       1.00      1.00      1.00        26

       accuracy                           1.00       115
      macro avg       1.00      1.00      1.00       115
   weighted avg       1.00      1.00      1.00       115

```

## Confusion Matrix

|                 |   account |   delivery_delay |   food_quality |   payment_failure |   refund |   wrong_item |
|:----------------|----------:|-----------------:|---------------:|------------------:|---------:|-------------:|
| account         |        22 |                0 |              0 |                 0 |        0 |            0 |
| delivery_delay  |         0 |               14 |              0 |                 0 |        0 |            0 |
| food_quality    |         0 |                0 |             17 |                 0 |        0 |            0 |
| payment_failure |         0 |                0 |              0 |                19 |        0 |            0 |
| refund          |         0 |                0 |              0 |                 0 |       17 |            0 |
| wrong_item      |         0 |                0 |              0 |                 0 |        0 |           26 |

Rows are actual categories; columns are predicted categories.

## Generated Artifacts

- `models/partD1_ticket_classifier.joblib`
- `experiments/partD1_ticket_metrics.csv`
- `experiments/partD1_confusion_matrix.csv`
- `data/partD1_ticket_predictions.csv`

## Limitations

The dataset contains repeated synthetic message templates.
The leakage-safe evaluation tests generalization to unseen
messages from this dataset, but does not establish real-world
support-ticket performance.

Human review is recommended for ambiguous or unfamiliar tickets.
