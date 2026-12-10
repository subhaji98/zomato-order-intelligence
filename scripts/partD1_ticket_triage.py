
from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
MODELS = ROOT / "models"
EXPERIMENTS = ROOT / "experiments"
REPORTS = ROOT / "reports"

for folder in [MODELS, EXPERIMENTS, REPORTS]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42

# 1. Load and validate data
df = pd.read_csv(DATA / "tickets.csv")

required = {"ticket_id", "text", "category"}

if not required.issubset(df.columns):
    raise ValueError("Required columns are missing.")

if df[list(required)].isnull().any().any():
    raise ValueError("Missing values found.")

if df["ticket_id"].duplicated().any():
    raise ValueError("Duplicate ticket IDs found.")

df["text"] = df["text"].astype(str).str.strip()
df["category"] = df["category"].astype(str)

# 2. Create one row per unique message
unique_df = df.drop_duplicates(subset=["text"]).copy()

if unique_df["text"].duplicated().any():
    raise ValueError("Unique message preparation failed.")

print("Total tickets:", len(df))
print("Unique messages:", len(unique_df))
print("\nUnique messages per category:")
print(unique_df["category"].value_counts().sort_index())

# 3. Split unique messages, keeping duplicates together
train_unique, test_unique = train_test_split(
    unique_df,
    test_size=0.20,
    random_state=SEED,
    stratify=unique_df["category"],
)

train_texts = set(train_unique["text"])
test_texts = set(test_unique["text"])

overlap = train_texts.intersection(test_texts)

assert len(overlap) == 0, "Text leakage detected!"

# Train on unique training messages.
# Evaluate on every original ticket belonging to held-out messages.
test_df = df[df["text"].isin(test_texts)].copy()

X_train = train_unique["text"]
y_train = train_unique["category"]

X_test = test_df["text"]
y_test = test_df["category"]

print("\nLeakage-safe split")
print("Training unique messages:", len(train_unique))
print("Testing unique messages:", len(test_unique))
print("Training tickets:", len(X_train))
print("Testing ticket instances:", len(X_test))
print("Text overlap:", len(overlap))

# 4. Build classifier
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            random_state=SEED,
        ),
    ),
])

# 5. Train
print("\nTraining leakage-safe classifier...")
model.fit(X_train, y_train)
print("Training completed.")

# 6. Evaluate on all held-out ticket instances
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

precision, recall, f1, _ = precision_recall_fscore_support(
    y_test,
    y_pred,
    average="macro",
    zero_division=0,
)

labels = sorted(df["category"].unique())

class_report = classification_report(
    y_test,
    y_pred,
    labels=labels,
    zero_division=0,
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels,
)

print("\nLeakage-safe evaluation")
print("-----------------------")
print(f"Accuracy:        {accuracy:.4f}")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall:    {recall:.4f}")
print(f"Macro F1:        {f1:.4f}")
print("\nClassification report:")
print(class_report)

print("Confusion matrix:")
print(pd.DataFrame(cm, index=labels, columns=labels))

# 7. Also evaluate once per unique held-out message
unique_predictions = model.predict(test_unique["text"])

unique_accuracy = accuracy_score(
    test_unique["category"],
    unique_predictions,
)

unique_precision, unique_recall, unique_f1, _ = (
    precision_recall_fscore_support(
        test_unique["category"],
        unique_predictions,
        average="macro",
        zero_division=0,
    )
)

# 8. Save predictions
predictions = test_df[
    ["ticket_id", "text", "category"]
].copy()

predictions["predicted_category"] = y_pred
predictions["correct_prediction"] = (
    predictions["category"] == predictions["predicted_category"]
)

predictions.to_csv(
    DATA / "partD1_ticket_predictions.csv",
    index=False,
)

# 9. Save model
model_file = MODELS / "partD1_ticket_classifier.joblib"

joblib.dump(
    {
        "model": model,
        "labels": labels,
        "seed": SEED,
        "training_unique_messages": len(train_unique),
        "testing_unique_messages": len(test_unique),
        "test_ticket_instances": len(test_df),
    },
    model_file,
)

# 10. Save metrics
metrics = pd.DataFrame([{
    "model": "TF-IDF + Logistic Regression",
    "split_method": "unique_text_stratified",
    "training_unique_messages": len(train_unique),
    "testing_unique_messages": len(test_unique),
    "test_ticket_instances": len(test_df),
    "text_overlap": len(overlap),
    "accuracy": accuracy,
    "macro_precision": precision,
    "macro_recall": recall,
    "macro_f1": f1,
    "unique_message_accuracy": unique_accuracy,
    "unique_message_macro_precision": unique_precision,
    "unique_message_macro_recall": unique_recall,
    "unique_message_macro_f1": unique_f1,
    "random_seed": SEED,
}])

metrics.to_csv(
    EXPERIMENTS / "partD1_ticket_metrics.csv",
    index=False,
)

pd.DataFrame(
    cm,
    index=labels,
    columns=labels,
).rename_axis("actual_category").to_csv(
    EXPERIMENTS / "partD1_confusion_matrix.csv"
)

# 11. Generate report
category_table = "\n".join(
    f"| {category} | {count} |"
    for category, count in df["category"].value_counts().sort_index().items()
)

confusion_table = pd.DataFrame(
    cm,
    index=labels,
    columns=labels,
).to_markdown()

report = f"""# Part D1 - Support Ticket Triage

## Objective

Classify incoming support tickets into six categories using
TF-IDF and Logistic Regression.

## Dataset

- Original ticket rows: {len(df)}
- Unique ticket messages: {len(unique_df)}
- Training unique messages: {len(train_unique)}
- Testing unique messages: {len(test_unique)}
- Held-out ticket instances evaluated: {len(test_df)}

## Category Distribution

| Category | Ticket Count |
|---|---:|
{category_table}

## Evaluation Method

A stratified split was performed on unique ticket messages.
All copies of a message were kept in the same partition.

The classifier was trained on unique training messages.
Evaluation was performed on all original ticket instances
belonging to the held-out messages.

- Random seed: {SEED}
- Training/testing text overlap: {len(overlap)}

## Model

TF-IDF with unigram and bigram features,
followed by Logistic Regression.

## Test Ticket Instance Metrics

| Metric | Score |
|---|---:|
| Accuracy | {accuracy:.4f} |
| Macro Precision | {precision:.4f} |
| Macro Recall | {recall:.4f} |
| Macro F1 | {f1:.4f} |

## Unique Message Metrics

| Metric | Score |
|---|---:|
| Accuracy | {unique_accuracy:.4f} |
| Macro Precision | {unique_precision:.4f} |
| Macro Recall | {unique_recall:.4f} |
| Macro F1 | {unique_f1:.4f} |

## Classification Report

```text
{class_report}
```

## Confusion Matrix

{confusion_table}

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
"""

report_file = REPORTS / "partD1_ticket_triage_report.md"
report_file.write_text(report, encoding="utf-8")

# 12. Reload and verify
artifact = joblib.load(model_file)
reloaded_model = artifact["model"]

reloaded_predictions = reloaded_model.predict(X_test)

assert (reloaded_predictions == y_pred).all()
assert len(overlap) == 0
assert len(predictions) == len(test_df)
assert report_file.exists()

print("\nVerification: PASS")
print("Training/testing text overlap:", len(overlap))
print("Reloaded model predictions match.")
print("Saved test predictions:", len(predictions))
print("\nPart D1 leakage-safe evaluation completed.")
