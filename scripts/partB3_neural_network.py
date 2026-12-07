
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


SEED = 42
EPOCHS = 60
BATCH_SIZE = 256
PATIENCE = 8
LEARNING_RATE = 0.001

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
EXPERIMENTS = ROOT / "experiments"
REPORTS = ROOT / "reports"

for folder in [MODELS, EXPERIMENTS, REPORTS]:
    folder.mkdir(parents=True, exist_ok=True)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def add_time_features(df):
    df = df.copy()
    ts = pd.to_datetime(df["order_ts"], errors="coerce")

    df["order_hour"] = ts.dt.hour
    df["order_dayofweek"] = ts.dt.dayofweek
    df["order_month"] = ts.dt.month
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(float)
    df["is_peak_hour"] = (
        ts.dt.hour.between(18, 22)
        | ts.dt.hour.between(12, 14)
    ).astype(float)

    return df


def build_model(input_dim):
    model = nn.Sequential(
        nn.Linear(input_dim, 64),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )

    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_normal_(
                layer.weight,
                nonlinearity="relu"
            )
            nn.init.zeros_(layer.bias)

    return model


def metrics(y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "pr_auc": float(
            average_precision_score(y_true, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
    }


def main():
    start = time.time()
    set_seed()

    device = torch.device("cpu")
    print("DEVICE:", device)
    print("PYTORCH:", torch.__version__)

    train_df = pd.read_csv(DATA / "train.csv")
    test_df = pd.read_csv(DATA / "test.csv")

    target = "cancelled"

    excluded = [
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "delivery_time_min",
        "refund_issued",
        target,
    ]

    train_df = add_time_features(train_df)
    test_df = add_time_features(test_df)

    feature_columns = [
        column for column in train_df.columns
        if column not in excluded
    ]

    X = train_df[feature_columns]
    y = train_df[target].astype(int)

    X_test = test_df[feature_columns]
    y_test = test_df[target].astype(int)

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    print("TRAIN:", X.shape)
    print("TEST:", X_test.shape)
    print("FEATURES:", len(feature_columns))
    print("CANCELLATION RATE:", round(y.mean(), 4))

    X_fit, X_val, y_fit, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=SEED,
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    X_fit_processed = preprocessor.fit_transform(X_fit)
    X_val_processed = preprocessor.transform(X_val)

    X_test_processed = preprocessor.transform(X_test)

    X_fit_processed = X_fit_processed.astype(np.float32)
    X_val_processed = X_val_processed.astype(np.float32)
    X_test_processed = X_test_processed.astype(np.float32)

    y_fit_array = y_fit.to_numpy(dtype=np.float32)
    y_val_array = y_val.to_numpy(dtype=np.float32)
    y_test_array = y_test.to_numpy(dtype=np.float32)

    def make_loader(features, labels, shuffle):
        dataset = TensorDataset(
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(labels.reshape(-1, 1), dtype=torch.float32),
        )

        return DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            drop_last=shuffle,
        )

    train_loader = make_loader(
        X_fit_processed, y_fit_array, True
    )

    model = build_model(X_fit_processed.shape[1]).to(device)

    positive_count = int(y_fit.sum())
    negative_count = len(y_fit) - positive_count

    pos_weight = torch.tensor(
        [negative_count / positive_count],
        dtype=torch.float32,
        device=device,
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    X_val_tensor = torch.tensor(
        X_val_processed,
        dtype=torch.float32,
        device=device,
    )

    best_pr_auc = -1
    best_state = None
    best_epoch = 0
    wait = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        batch_losses = []

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            loss.backward()
            optimizer.step()

            batch_losses.append(loss.item())

        model.eval()

        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_probabilities = torch.sigmoid(
                val_logits
            ).cpu().numpy().ravel()

        val_pr_auc = average_precision_score(
            y_val_array,
            val_probabilities,
        )

        scheduler.step(val_pr_auc)

        train_loss = float(np.mean(batch_losses))
        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_pr_auc": float(val_pr_auc),
            "learning_rate": float(current_lr),
        })

        print(
            f"Epoch {epoch:02d} | "
            f"loss={train_loss:.5f} | "
            f"val_PR_AUC={val_pr_auc:.5f} | "
            f"lr={current_lr:.6f}"
        )

        if val_pr_auc > best_pr_auc:
            best_pr_auc = val_pr_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1

        if wait >= PATIENCE:
            print("Early stopping triggered.")
            break

    if best_state is None:
        raise RuntimeError("No valid model checkpoint was produced.")

    model.load_state_dict(best_state)

# Select classification threshold using validation data only.
    model.eval()

    with torch.no_grad():
        val_logits = model(X_val_tensor)
        val_probabilities = torch.sigmoid(
            val_logits
        ).cpu().numpy().ravel()

    threshold_results = []

    for threshold in np.arange(0.05, 0.96, 0.01):
        result = metrics(y_val_array, val_probabilities, threshold)
        threshold_results.append(result)

    best_threshold_result = max(
        threshold_results,
        key=lambda row: (row["f1"], row["precision"])
    )

    best_threshold = best_threshold_result["threshold"]

    print("\nSELECTED VALIDATION THRESHOLD:", best_threshold)
    print("VALIDATION METRICS:", best_threshold_result)

    # Final evaluation using the validation-selected threshold.

    X_test_tensor = torch.tensor(
        X_test_processed,
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():
        test_logits = model(X_test_tensor)
        test_probabilities = torch.sigmoid(
            test_logits
        ).cpu().numpy().ravel()

    test_metrics = metrics(
    y_test_array,
    test_probabilities,
    best_threshold,
    )

    artifact = {
        "state_dict": model.state_dict(),
        "input_dim": X_fit_processed.shape[1],
        "feature_columns": feature_columns,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "preprocessor": preprocessor,
        "best_epoch": best_epoch,
        "validation_pr_auc": best_pr_auc,
        "test_metrics": test_metrics,
        "seed": SEED,
        "threshold": best_threshold,
    }

    torch.save(artifact, MODELS / "cancel_mlp.pt")

    pd.DataFrame(history).to_csv(
        EXPERIMENTS / "partB3_training_history.csv",
        index=False,
    )

    report = {
        "model": "PyTorch MLP",
        "architecture": [64, 32, 1],
        "device": str(device),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_pr_auc": float(best_pr_auc),
        "positive_weight": float(pos_weight.item()),
        "test_metrics": test_metrics,
        "training_rows": len(X_fit),
        "validation_rows": len(X_val),
        "test_rows": len(X_test),
        "elapsed_seconds": round(time.time() - start, 2),
        "selected_threshold": best_threshold,
        "validation_threshold_metrics": best_threshold_result,
    }

    with open(
        REPORTS / "partB3_neural_network_report.json",
        "w",
    ) as file:
        json.dump(report, file, indent=2)

    print("\nBEST EPOCH:", best_epoch)
    print("BEST VALIDATION PR-AUC:", best_pr_auc)
    print("TEST METRICS:", json.dumps(test_metrics, indent=2))
    print("MODEL SAVED:", MODELS / "cancel_mlp.pt")
    print("ELAPSED SECONDS:", report["elapsed_seconds"])


if __name__ == "__main__":
    main()
