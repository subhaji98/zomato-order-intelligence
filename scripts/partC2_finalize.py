from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

metrics_file = ROOT / "experiments" / "partC2_anomaly_metrics.csv"
predictions_file = ROOT / "data" / "partC2_anomaly_predictions.csv"
report_file = ROOT / "reports" / "partC2_anomaly_report.md"
sensitivity_file = ROOT / "experiments" / "partC2_sensitivity.csv"

metrics = pd.read_csv(metrics_file)
predictions = pd.read_csv(predictions_file)

if len(predictions) != 11960:
    raise ValueError("Unexpected prediction row count.")

if predictions["order_id"].duplicated().any():
    raise ValueError("Duplicate order IDs in predictions.")

if int(predictions["is_known_anomaly"].sum()) != 120:
    raise ValueError("Expected exactly 120 known anomalies.")

best = metrics.loc[metrics["f1_score"].idxmax()]

if best["method"] != "Isolation Forest (0.010)":
    raise ValueError("Unexpected best-performing method.")

sensitivity = metrics[
    metrics["method"].str.startswith("Isolation Forest")
].copy()

sensitivity.to_csv(sensitivity_file, index=False)

conclusion = f"""

## 8. Final findings and recommended configuration

The best-performing configuration in this experiment is
**{best['method']}**, selected by F1-score.

- Flagged orders: {int(best['flagged_orders'])}
- True positives: {int(best['true_positives'])}
- False positives: {int(best['false_positives'])}
- True negatives: {int(best['true_negatives'])}
- False negatives: {int(best['false_negatives'])}
- Precision: {best['precision']:.5f}
- Recall: {best['recall']:.5f}
- F1-score: {best['f1_score']:.5f}

### Contamination sensitivity

{ sensitivity.to_markdown(index=False, floatfmt=".5f") }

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
"""

existing = report_file.read_text(encoding="utf-8")

if "## 8. Final findings and recommended configuration" in existing:
    existing = existing.split(
        "## 8. Final findings and recommended configuration"
    )[0].rstrip()

report_file.write_text(existing + "\n" + conclusion, encoding="utf-8")

print("SELECTED METHOD:", best["method"])
print("F1 SCORE:", round(float(best["f1_score"]), 5))
print("GROUND-TRUTH ANOMALIES:", int(predictions["is_known_anomaly"].sum()))
print("PREDICTION ROWS:", len(predictions))
print("SENSITIVITY FILE:", sensitivity_file)
print("FINAL REPORT:", report_file)
print("\nC2 FINALIZATION PASSED.")
