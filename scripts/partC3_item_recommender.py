import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
SCRIPTS = ROOT / "scripts"
EXPERIMENTS = ROOT / "experiments"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

for folder in [EXPERIMENTS, REPORTS, MODELS]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
TOP_K = 10
RATING_MIN = 1.0
RATING_MAX = 5.0


def main():
    interactions = pd.read_csv(DATA / "interactions.csv")
    restaurants = pd.read_csv(DATA / "restaurants.csv")

    required = {"user_id", "restaurant_id", "rating"}
    if not required.issubset(interactions.columns):
        raise ValueError("Interactions dataset is missing required columns.")

    if interactions[list(required)].isna().any().any():
        raise ValueError("Missing values found in interactions.")

    if interactions.duplicated(["user_id", "restaurant_id"]).any():
        raise ValueError("Duplicate user-restaurant pairs found.")

    if not interactions["rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5.")

    if restaurants["restaurant_id"].duplicated().any():
        raise ValueError("Duplicate restaurant IDs in catalogue.")

    if not set(interactions["restaurant_id"]).issubset(
        set(restaurants["restaurant_id"])
    ):
        raise ValueError("Some interaction restaurant IDs are not in catalogue.")

    train, test = train_test_split(
        interactions,
        test_size=0.20,
        random_state=SEED,
        shuffle=True
    )

    train = train.copy().reset_index(drop=True)
    test = test.copy().reset_index(drop=True)

    global_mean = float(train["rating"].mean())

    user_means = train.groupby("user_id")["rating"].mean().to_dict()

    item_ids = sorted(train["restaurant_id"].unique())
    item_means = train.groupby("restaurant_id")["rating"].mean().to_dict()

    # Build a user-item matrix using training interactions only.
    matrix = train.pivot(
        index="user_id",
        columns="restaurant_id",
        values="rating"
    ).reindex(columns=item_ids)

    # Center each user's observed ratings by that user's training mean.
    centered = matrix.sub(matrix.mean(axis=1), axis=0).fillna(0.0)

    # Item-item cosine similarity from the centered training matrix.
    similarity = cosine_similarity(centered.T)
    similarity = np.nan_to_num(similarity, nan=0.0, posinf=0.0, neginf=0.0)

    item_position = {item_id: idx for idx, item_id in enumerate(item_ids)}

    # Keep the ten strongest positive neighbors for each restaurant.
    neighbors = {}

    for item_id in item_ids:
        idx = item_position[item_id]
        scores = similarity[idx].copy()
        scores[idx] = 0.0

        positive_indices = np.where(scores > 0)[0]
        ordered = sorted(
            positive_indices,
            key=lambda j: scores[j],
            reverse=True
        )[:TOP_K]

        neighbors[item_id] = [
            (item_ids[j], float(scores[j])) for j in ordered
        ]

    def predict(user_id, target_item):
        user_mean = float(user_means.get(user_id, global_mean))

        if target_item not in item_position:
            return float(np.clip(user_mean, RATING_MIN, RATING_MAX))

        if user_id not in matrix.index:
            return float(np.clip(global_mean, RATING_MIN, RATING_MAX))

        history = matrix.loc[user_id].dropna()

        weighted_residual = 0.0
        similarity_total = 0.0

        for neighbor_id, sim in neighbors.get(target_item, []):
            if neighbor_id not in history.index:
                continue

            observed_rating = float(history[neighbor_id])
            residual = observed_rating - user_mean

            weighted_residual += sim * residual
            similarity_total += abs(sim)

        if similarity_total > 0:
            prediction = user_mean + weighted_residual / similarity_total
        else:
            prediction = user_mean

        return float(np.clip(prediction, RATING_MIN, RATING_MAX))

    # Global-mean baseline and item-based predictions on the untouched holdout.
    actual = test["rating"].to_numpy(dtype=float)
    baseline_predictions = np.full(len(test), global_mean, dtype=float)

    item_predictions = np.array([
        predict(int(row.user_id), int(row.restaurant_id))
        for row in test.itertuples(index=False)
    ])

    baseline_rmse = float(np.sqrt(mean_squared_error(
        actual, baseline_predictions
    )))
    item_rmse = float(np.sqrt(mean_squared_error(
        actual, item_predictions
    )))

    # Coverage: fraction of test predictions that used at least one neighbor.
    neighbor_used = 0
    for row in test.itertuples(index=False):
        user_id = int(row.user_id)
        target_item = int(row.restaurant_id)
        if user_id not in matrix.index or target_item not in neighbors:
            continue
        history = matrix.loc[user_id].dropna().index
        if any(
            neighbor_id in history
            for neighbor_id, _ in neighbors[target_item]
        ):
            neighbor_used += 1

    coverage = neighbor_used / len(test) if len(test) else 0.0

    metrics = pd.DataFrame([
        {
            "model": "Global Mean Baseline",
            "test_rmse": baseline_rmse,
            "test_interactions": len(test),
            "neighbor_coverage": 0.0
        },
        {
            "model": "User-Mean-Centered Item-Based CF",
            "test_rmse": item_rmse,
            "test_interactions": len(test),
            "neighbor_coverage": coverage
        }
    ])

    metrics.to_csv(
        EXPERIMENTS / "partC3_recommendation_metrics.csv",
        index=False
    )

    # Top-five recommendations for users 1, 2, and 3.
    # Exclude restaurants already rated in the training set.
    catalog = restaurants[
        restaurants["restaurant_id"].isin(item_ids)
    ].copy()

    recommendation_rows = []

    for user_id in [1, 2, 3]:
        seen = set(
            train.loc[train["user_id"] == user_id, "restaurant_id"]
        )

        candidates = catalog[
            ~catalog["restaurant_id"].isin(seen)
        ].copy()

        candidates["predicted_rating"] = candidates[
            "restaurant_id"
        ].apply(lambda item: predict(user_id, int(item)))

        candidates = candidates.sort_values(
            ["predicted_rating", "rating"],
            ascending=[False, False]
        ).head(5)

        for rank, row in enumerate(candidates.itertuples(index=False), 1):
            recommendation_rows.append({
                "user_id": user_id,
                "rank": rank,
                "restaurant_id": int(row.restaurant_id),
                "cuisine": row.cuisine,
                "predicted_rating": round(
                    float(row.predicted_rating), 4
                ),
                "catalogue_rating": float(row.rating),
                "price_tier": int(row.price_tier)
            })

    recommendations = pd.DataFrame(recommendation_rows)

    recommendations.to_csv(
        DATA / "partC3_top5_recommendations.csv",
        index=False
    )

    # Save the train-only recommender artefact.
    artifact = {
        "seed": SEED,
        "top_k": TOP_K,
        "global_mean": global_mean,
        "user_means": user_means,
        "item_means": item_means,
        "item_ids": item_ids,
        "neighbors": neighbors,
        "rating_min": RATING_MIN,
        "rating_max": RATING_MAX,
        "similarity_matrix": similarity,
        "model_description": (
            "User-mean-centered item-item cosine similarity; "
            "top-10 positive neighbors; train-only statistics."
        )
    }

    joblib.dump(
        artifact,
        MODELS / "partC3_item_similarity.joblib"
    )

    # Report summary.
    improvement = (
        (baseline_rmse - item_rmse) / baseline_rmse * 100
        if baseline_rmse > 0 else 0.0
    )

    report = f"""# Part C3 — Item-Based Restaurant Recommendation

## 1. Objective

Build an item-based collaborative filtering recommender using restaurant ratings.
Compare its holdout RMSE against a global-mean baseline and generate top-five
recommendations for users 1, 2, and 3.

## 2. Dataset and validation

- Total interactions: {len(interactions):,}
- Unique users: {interactions['user_id'].nunique():,}
- Restaurants with interaction history: {interactions['restaurant_id'].nunique()}
- Restaurants in catalogue: {len(restaurants)}
- Training interactions: {len(train):,}
- Holdout interactions: {len(test):,}
- Training split: 80%
- Test split: 20%
- Random seed: {SEED}
- Missing interaction values: 0
- Duplicate user-restaurant pairs: 0
- Rating range: 1 to 5

The split was performed before calculating user means, item similarities,
or other model statistics. The holdout ratings were not used to fit the model.

Collaborative recommendations are restricted to restaurants with interaction
history. Catalogue-only restaurants without interaction evidence are excluded.

## 3. Methodology

1. Calculate each user's mean rating from training data only.
2. Subtract the user's training mean from their observed training ratings.
3. Calculate cosine similarity between restaurant columns of the centered
   user-item matrix.
4. Retain the ten strongest positive neighbors per restaurant.
5. Predict a rating using the user's mean plus a similarity-weighted average
   of their residual ratings for the target restaurant's neighbors.
6. Clip predictions to the valid rating range of 1 to 5.
7. Fall back to the user's training mean when no useful neighbor ratings exist.
   Unknown users fall back to the training global mean.

The baseline predicts the training global mean for every test interaction.

## 4. Holdout evaluation

| Model | RMSE | Test interactions | Neighbor coverage |
|---|---:|---:|---:|
| Global Mean Baseline | {baseline_rmse:.4f} | {len(test)} | 0.00% |
| User-Mean-Centered Item-Based CF | {item_rmse:.4f} | {len(test)} | {coverage:.2%} |

Relative RMSE change versus baseline: {improvement:.2f}%.

A positive value indicates lower RMSE than the baseline; a negative value
indicates worse RMSE. Coverage is the share of test interactions for which
at least one retained similar restaurant was present in the user's training
history. Predictions without neighbor evidence use the documented fallback.

## 5. Top-five recommendations

Recommendations are ranked by predicted rating for each user. Restaurants
already rated in the training set are excluded.

{recommendations.to_markdown(index=False) if not recommendations.empty else "No recommendations generated."}

## 6. Limitations

- This is offline evaluation on synthetic interaction data.
- The random row-level holdout evaluates rating prediction, not online
  recommendation engagement or conversion.
- Similarity is based on user-mean-centered ratings and positive cosine
  neighbors only.
- The recommendation candidate pool is limited to the 80 restaurants with
  interaction history; the remaining catalogue restaurants have no
  collaborative rating evidence.
- Users with sparse histories may receive fallback predictions.
- Predicted ratings are estimates, not guaranteed customer preferences.

## 7. Reproducibility and outputs

- Script: `scripts/partC3_item_recommender.py`
- Metrics: `experiments/partC3_recommendation_metrics.csv`
- Recommendations: `data/partC3_top5_recommendations.csv`
- Model: `models/partC3_item_similarity.joblib`
- Seed: {SEED}
"""

    (REPORTS / "partC3_recommender_report.md").write_text(
        report, encoding="utf-8"
    )

    # Reload saved artefact and perform basic integrity checks.
    loaded = joblib.load(MODELS / "partC3_item_similarity.joblib")

    assert len(loaded["item_ids"]) == len(item_ids)
    assert len(loaded["neighbors"]) == len(item_ids)
    assert len(test) == int(round(len(interactions) * 0.20))
    assert recommendations.groupby("user_id").size().eq(5).all()
    assert not recommendations.duplicated(
        ["user_id", "restaurant_id"]
    ).any()

    for user_id in [1, 2, 3]:
        seen = set(
            train.loc[train["user_id"] == user_id, "restaurant_id"]
        )
        recommended = set(
            recommendations.loc[
                recommendations["user_id"] == user_id,
                "restaurant_id"
            ]
        )
        assert not (seen & recommended), (
            f"Seen restaurant leaked into recommendations for user {user_id}"
        )

    print("TRAIN INTERACTIONS:", len(train))
    print("TEST INTERACTIONS:", len(test))
    print("TRAIN GLOBAL MEAN:", round(global_mean, 4))
    print("RESTAURANTS WITH TRAIN HISTORY:", len(item_ids))
    print("TOP-K NEIGHBORS:", TOP_K)
    print("\nHOLDOUT METRICS:")
    print(metrics.to_string(index=False))
    print("\nRELATIVE RMSE IMPROVEMENT (%):", round(improvement, 2))
    print("NEIGHBOR COVERAGE (%):", round(coverage * 100, 2))
    print("\nTOP-FIVE RECOMMENDATIONS:")
    print(recommendations.to_string(index=False))
    print("\nPASS: saved model reloaded and recommendation checks passed.")
    print("REPORT:", REPORTS / "partC3_recommender_report.md")


if __name__ == "__main__":
    main()
