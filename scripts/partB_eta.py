
from pathlib import Path
import hashlib
import json
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.stats import randint, uniform

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
EXPERIMENTS = ROOT / "experiments"

for folder in [MODELS, REPORTS, EXPERIMENTS]:
    folder.mkdir(exist_ok=True)

TARGET = "delivery_time_min"
RANDOM_STATE = 42


def load_data():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    # Remove rows where the target is unavailable.
    train = train.dropna(subset=[TARGET]).copy()
    test = test.dropna(subset=[TARGET]).copy()

    # Extract useful time features without using raw timestamps.
    for frame in [train, test]:
        dt = pd.to_datetime(frame["order_ts"], errors="coerce")
        frame["order_hour"] = dt.dt.hour
        frame["order_dayofweek"] = dt.dt.dayofweek
        frame["order_month"] = dt.dt.month
        frame["is_weekend"] = dt.dt.dayofweek.isin([5, 6]).astype(float)
        frame["is_peak_hour"] = dt.dt.hour.isin(
            [12, 13, 19, 20, 21]
        ).astype(float)

    # Exclude target, leakage fields, IDs and raw timestamp.
    excluded = [
        TARGET,
        "cancelled",
        "refund_issued",
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
    ]

    features = [c for c in train.columns if c not in excluded]

    X_train = train[features].copy()
    y_train = train[TARGET].astype(float)

    X_test = test[features].copy()
    y_test = test[TARGET].astype(float)

    return train, test, X_train, y_train, X_test, y_test, features


def make_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])


def metrics(y_true, predictions):
    return {
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "R2": float(r2_score(y_true, predictions)),
    }


def main():
    started = time.time()

    (
        train_df,
        test_df,
        X,
        y,
        X_test,
        y_test,
        features,
    ) = load_data()

    # Validation is taken only from training data.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    print("Training rows:", len(X_fit))
    print("Validation rows:", len(X_val))
    print("Final test rows:", len(X_test))
    print("Predictor columns:", features)

    preprocessor = make_preprocessor(X_fit)
    X_fit_t = preprocessor.fit_transform(X_fit)
    X_val_t = preprocessor.transform(X_val)

    records = []

    def record(name, model, predictions, extra=None):
        result = metrics(y_val, predictions)
        result["experiment"] = name
        result["seconds"] = round(time.time() - started, 2)

        if extra:
            result.update(extra)

        records.append(result)
        print(
            f"{name:30s} "
            f"MAE={result['MAE']:.3f} "
            f"RMSE={result['RMSE']:.3f} "
            f"R2={result['R2']:.4f}"
        )

    # 1. Mean baseline.
    baseline_prediction = np.full(len(y_val), y_fit.mean())
    record("Mean baseline", None, baseline_prediction)

    # 2. Linear Regression.
    linear = LinearRegression()
    linear.fit(X_fit_t, y_fit)
    record("Linear Regression", linear, linear.predict(X_val_t))

    # 3. KNN, odd k values from 3 to 31.
    for k in range(3, 32, 2):
        model = KNeighborsRegressor(n_neighbors=k, weights="distance")
        model.fit(X_fit_t, y_fit)
        record(f"KNN k={k}", model, model.predict(X_val_t))

    # 4. Ridge, Lasso and ElasticNet with CV-based alpha selection.
    for name, estimator, params in [
        ("Ridge CV", Ridge(), {"alpha": [0.01, 0.1, 1, 10, 100]}),
        ("Lasso CV", Lasso(max_iter=10000), {"alpha": [0.001, 0.01, 0.1, 1]}),
        (
            "ElasticNet CV",
            ElasticNet(max_iter=10000),
            {
                "alpha": [0.001, 0.01, 0.1, 1],
                "l1_ratio": [0.2, 0.5, 0.8],
            },
        ),
    ]:
        search = GridSearchCV(
            estimator,
            params,
            cv=3,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        search.fit(X_fit_t, y_fit)
        record(
            name,
            search.best_estimator_,
            search.best_estimator_.predict(X_val_t),
            {"best_params": str(search.best_params_)},
        )

    # 5. Random Forest with out-of-bag evaluation.
    rf = RandomForestRegressor(
        n_estimators=250,
        min_samples_leaf=2,
        max_features=0.8,
        bootstrap=True,
        oob_score=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_fit_t, y_fit)
    record(
        "Random Forest OOB",
        rf,
        rf.predict(X_val_t),
        {"oob_score": float(rf.oob_score_)},
    )

    # 6. Grid Search: Ridge regression.
    ridge_search = GridSearchCV(
        Ridge(),
        {"alpha": [0.01, 0.1, 1, 10, 100, 500]},
        cv=3,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    ridge_search.fit(X_fit_t, y_fit)
    record(
        "Ridge Grid Search",
        ridge_search.best_estimator_,
        ridge_search.best_estimator_.predict(X_val_t),
        {"best_params": str(ridge_search.best_params_)},
    )

    # 7. Randomized Search: at least 20 parameter combinations.
    hist = HistGradientBoostingRegressor(random_state=RANDOM_STATE)
    random_search = RandomizedSearchCV(
        hist,
        {
            "learning_rate": uniform(0.03, 0.17),
            "max_iter": randint(100, 301),
            "max_leaf_nodes": randint(15, 41),
            "l2_regularization": uniform(0.0, 2.0),
            "min_samples_leaf": randint(10, 41),
        },
        n_iter=20,
        cv=3,
        scoring="neg_mean_absolute_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    random_search.fit(X_fit_t, y_fit)
    record(
        "HistGradient Random Search",
        random_search.best_estimator_,
        random_search.best_estimator_.predict(X_val_t),
        {"best_params": str(random_search.best_params_)},
    )

    # 8. XGBoost with early stopping.
    try:
        from xgboost import XGBRegressor

        xgb = XGBRegressor(
            n_estimators=1200,
            learning_rate=0.04,
            max_depth=6,
            min_child_weight=3,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            eval_metric="mae",
            early_stopping_rounds=40,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        xgb.fit(
            X_fit_t,
            y_fit,
            eval_set=[(X_val_t, y_val)],
            verbose=False,
        )
        record(
            "XGBoost Early Stopping",
            xgb,
            xgb.predict(X_val_t),
            {"best_iteration": int(xgb.best_iteration)},
        )
    except Exception as exc:
        print("XGBoost training issue:", repr(exc))

    # Save experiment results.
    results = pd.DataFrame(records).sort_values("MAE")
    results.to_csv(EXPERIMENTS / "partB_eta_experiments.csv", index=False)

    print("\nValidation leaderboard:")
    print(results[["experiment", "MAE", "RMSE", "R2"]].to_string(index=False))

    # Select the best validation model from the recorded candidates.
    # Refit the selected model on the complete training split.
    best_name = results.iloc[0]["experiment"]
    print("\nBest validation model:", best_name)

    # Recreate the selected model using the same configuration.
    model_map = {
        "Linear Regression": LinearRegression(),
        "Random Forest OOB": RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=2,
            max_features=0.8,
            bootstrap=True,
            oob_score=True,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    # Use the best candidate already fitted where possible.
    # For selected models not in this map, use the saved validation candidate
    # through a second fitting pass below.
    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest OOB": RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=2,
            max_features=0.8,
            bootstrap=True,
            oob_score=True,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }
    
    # Refit preprocessing on the complete training dataset.
    final_preprocessor = make_preprocessor(X)
    X_full_t = final_preprocessor.fit_transform(X)
    X_test_t = final_preprocessor.transform(X_test)

    # Use the best early-stopping iteration found during validation.
    if best_name == "XGBoost Early Stopping":
        from xgboost import XGBRegressor

        best_iteration = int(
            results.loc[
                results["experiment"] == "XGBoost Early Stopping",
                "best_iteration"
            ].iloc[0]
        )

        final_model = XGBRegressor(
            n_estimators=best_iteration + 1,
            learning_rate=0.04,
            max_depth=6,
            min_child_weight=3,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            eval_metric="mae",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    elif best_name == "Linear Regression":
        final_model = LinearRegression()

    elif best_name == "Random Forest OOB":
        final_model = RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=2,
            max_features=0.8,
            bootstrap=True,
            oob_score=True,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    else:
        raise RuntimeError(
            f"Final refit configuration is not defined for: {best_name}"
        )

    # Train on all 9,568 training rows.
    final_model.fit(X_full_t, y)

    # Evaluate on the untouched test dataset.
    test_predictions = final_model.predict(X_test_t)
    test_metrics = metrics(y_test, test_predictions)

    print("\nFinal test metrics:")
    print(json.dumps(test_metrics, indent=2))

    # Update residual analysis using the final fitted model.
    residuals = y_test.to_numpy() - test_predictions
    
    
    # Residual analysis.
    residuals = y_test.to_numpy() - test_predictions
    residual_df = test_df.copy()
    residual_df["actual_eta"] = y_test.to_numpy()
    residual_df["predicted_eta"] = test_predictions
    residual_df["residual"] = residuals

    residual_df["distance_band"] = pd.cut(
        residual_df["distance_km"],
        bins=[-np.inf, 2, 5, 10, np.inf],
        labels=["0-2 km", "2-5 km", "5-10 km", "10+ km"],
    )

    residual_summary = residual_df.groupby(
        ["city", "distance_band"], observed=False
    )["residual"].agg(["count", "mean", "std"]).reset_index()

    residual_summary.to_csv(
        REPORTS / "partB_eta_residuals_by_city_distance.csv",
        index=False,
    )

    plt.figure(figsize=(8, 5))
    plt.scatter(test_predictions, residuals, alpha=0.35)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted delivery time (minutes)")
    plt.ylabel("Residual (actual - predicted)")
    plt.title("ETA Model Residual Analysis")
    plt.tight_layout()
    plt.savefig(REPORTS / "partB_eta_residual_plot.png", dpi=150)
    plt.close()

    # Save model and preprocessing together.
    artifact = {
        "preprocessor": final_preprocessor,
        "model": final_model,
        "features": features,
        "target": TARGET,
        "test_metrics": test_metrics,
        "selected_by_validation": best_name,
    }

    model_path = MODELS / "eta_model.joblib"
    joblib.dump(artifact, model_path, compress=3)

    # SHA-256 verification.
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    size_mb = model_path.stat().st_size / (1024 * 1024)

    with open(MODELS / "eta_model.sha256", "w", encoding="utf-8") as f:
        f.write(f"{digest}  eta_model.joblib\n")

    print("\nModel saved:", model_path)
    print("Model size MB:", round(size_mb, 3))
    print("SHA-256:", digest)
    print("Experiment records:", len(results))
    print("Elapsed seconds:", round(time.time() - started, 2))


if __name__ == "__main__":
    main()
