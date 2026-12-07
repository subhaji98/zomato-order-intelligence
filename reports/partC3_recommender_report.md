# Part C3 — Item-Based Restaurant Recommendation

## 1. Objective

Build an item-based collaborative filtering recommender using restaurant ratings.
Compare its holdout RMSE against a global-mean baseline and generate top-five
recommendations for users 1, 2, and 3.

## 2. Dataset and validation

- Total interactions: 19,694
- Unique users: 2,996
- Restaurants with interaction history: 80
- Restaurants in catalogue: 240
- Training interactions: 15,755
- Holdout interactions: 3,939
- Training split: 80%
- Test split: 20%
- Random seed: 42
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
| Global Mean Baseline | 1.1751 | 3939 | 0.00% |
| User-Mean-Centered Item-Based CF | 1.1713 | 3939 | 49.71% |

Relative RMSE change versus baseline: 0.32%.

A positive value indicates lower RMSE than the baseline; a negative value
indicates worse RMSE. Coverage is the share of test interactions for which
at least one retained similar restaurant was present in the user's training
history. Predictions without neighbor evidence use the documented fallback.

## 5. Top-five recommendations

Recommendations are ranked by predicted rating for each user. Restaurants
already rated in the training set are excluded.

|   user_id |   rank |   restaurant_id | cuisine      |   predicted_rating |   catalogue_rating |   price_tier |
|----------:|-------:|----------------:|:-------------|-------------------:|-------------------:|-------------:|
|         1 |      1 |              49 | Chinese      |                  2 |                5   |            1 |
|         1 |      2 |              52 | Chinese      |                  2 |                5   |            3 |
|         1 |      3 |              23 | Pizza        |                  2 |                4.9 |            1 |
|         1 |      4 |               3 | North Indian |                  2 |                4.8 |            1 |
|         1 |      5 |              25 | South Indian |                  2 |                4.8 |            2 |
|         2 |      1 |              68 | Biryani      |                  5 |                4.6 |            2 |
|         2 |      2 |               8 | Chinese      |                  5 |                4.5 |            2 |
|         2 |      3 |              50 | Chinese      |                  5 |                4.5 |            1 |
|         2 |      4 |              70 | Chinese      |                  5 |                4.5 |            3 |
|         2 |      5 |              35 | Chinese      |                  5 |                4.3 |            3 |
|         3 |      1 |              23 | Pizza        |                  4 |                4.9 |            1 |
|         3 |      2 |              64 | Desserts     |                  4 |                4.7 |            1 |
|         3 |      3 |              61 | Desserts     |                  4 |                4.6 |            1 |
|         3 |      4 |              11 | Pizza        |                  4 |                4.5 |            2 |
|         3 |      5 |              24 | Desserts     |                  4 |                4.4 |            3 |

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
- Seed: 42
