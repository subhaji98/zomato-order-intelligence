
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
EXPERIMENTS = ROOT / "experiments"
MODELS = ROOT / "models"

for folder in (REPORTS, EXPERIMENTS, MODELS):
    folder.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA / "customers.csv"

FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]

RANDOM_STATE = 42
K_VALUES = range(2, 8)


def calculate_dunn_index(X, labels):
    """Dunn Index = minimum inter-cluster distance / maximum intra-cluster diameter."""
    unique_labels = np.unique(labels)

    max_diameter = 0.0
    min_separation = np.inf

    cluster_points = {
        label: X[labels == label]
        for label in unique_labels
    }

    for label in unique_labels:
        points = cluster_points[label]

        if len(points) > 1:
            distances = cdist(points, points, metric="euclidean")
            max_diameter = max(max_diameter, float(distances.max()))

    for i, label_a in enumerate(unique_labels):
        for label_b in unique_labels[i + 1:]:
            distances = cdist(
                cluster_points[label_a],
                cluster_points[label_b],
                metric="euclidean",
            )
            min_separation = min(
                min_separation,
                float(distances.min()),
            )

    if max_diameter == 0:
        return np.nan

    return float(min_separation / max_diameter)


def main():
    customers = pd.read_csv(INPUT_FILE)

    if customers["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer IDs found.")

    if customers[FEATURES].isna().any().any():
        raise ValueError("Missing values found in segmentation features.")

    if not np.isfinite(customers[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values found in segmentation features.")

    X_original = customers[FEATURES].astype(float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_original)

    print("CUSTOMER DATA:", customers.shape)
    print("FEATURES:", FEATURES)
    print("STANDARDIZED MATRIX:", X_scaled.shape)
    print("\nRUNNING K-MEANS EXPERIMENTS")

    experiment_rows = []
    fitted_models = {}

    for k in K_VALUES:
        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=RANDOM_STATE,
        )

        labels = model.fit_predict(X_scaled)
        dunn = calculate_dunn_index(X_scaled, labels)
        silhouette = silhouette_score(X_scaled, labels)

        experiment_rows.append({
            "k": k,
            "wcss": float(model.inertia_),
            "dunn_index": dunn,
            "silhouette_score": float(silhouette),
            "minimum_cluster_size": int(
                pd.Series(labels).value_counts().min()
            ),
            "maximum_cluster_size": int(
                pd.Series(labels).value_counts().max()
            ),
        })

        fitted_models[k] = (model, labels)

        print(
            f"K={k} | WCSS={model.inertia_:.3f} "
            f"| Dunn={dunn:.5f} "
            f"| Silhouette={silhouette:.5f}"
        )

    metrics = pd.DataFrame(experiment_rows)
    metrics.to_csv(
        EXPERIMENTS / "partC1_clustering_metrics.csv",
        index=False,
    )

    # Select the highest Dunn Index as a diagnostic candidate.
    # Final K selection will also consider WCSS, silhouette and interpretability.
    candidate_k = int(
        metrics.loc[metrics["dunn_index"].idxmax(), "k"]
    )

    selected_model, selected_labels = fitted_models[candidate_k]

    # Save customer-level cluster assignments.
    assignments = customers.copy()
    assignments["cluster"] = selected_labels
    assignments.to_csv(
        DATA / "partC1_customer_segments.csv",
        index=False,
    )

    # Profile clusters using original, interpretable feature values.
    profile = (
        assignments.groupby("cluster")
        .agg(
            customer_count=("customer_id", "count"),
            monthly_orders_mean=("monthly_orders", "mean"),
            avg_order_value_mean=("avg_order_value_inr", "mean"),
            promo_share_mean=("promo_share", "mean"),
            late_night_share_mean=("late_night_share", "mean"),
        )
        .reset_index()
    )

    profile["customer_percentage"] = (
        profile["customer_count"] / len(assignments) * 100
    )

    city_profile = (
        assignments.groupby(["cluster", "city"])
        .size()
        .rename("city_customer_count")
        .reset_index()
    )

    dominant_city = (
        city_profile.sort_values(
            ["cluster", "city_customer_count"],
            ascending=[True, False],
        )
        .drop_duplicates("cluster")
        .rename(columns={"city": "largest_city_group"})
        [["cluster", "largest_city_group"]]
    )

    profile = profile.merge(dominant_city, on="cluster", how="left")

    profile.to_csv(
        EXPERIMENTS / "partC1_cluster_profiles.csv",
        index=False,
    )

    # PCA visualization of the selected clustering.
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    components = pca.fit_transform(X_scaled)

    plt.figure(figsize=(10, 7))

    scatter = plt.scatter(
        components[:, 0],
        components[:, 1],
        c=selected_labels,
        cmap="tab10",
        alpha=0.70,
        s=24,
    )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title(f"Customer Segmentation — K-Means (K={candidate_k})")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(
        REPORTS / "partC1_customer_segments_pca.png",
        dpi=180,
    )
    plt.close()

    # Persist the candidate model and scaler for reproducibility.
    joblib.dump(
        {
            "scaler": scaler,
            "model": selected_model,
            "features": FEATURES,
            "candidate_k": candidate_k,
            "random_state": RANDOM_STATE,
        },
        MODELS / "partC1_segmentation_candidate.joblib",
    )

    report = [
        "# Part C1 — Customer Segmentation",
        "",
        "## Dataset and methodology",
        "",
        f"- Customers: {len(customers)}",
        f"- Features: {', '.join(FEATURES)}",
        "- Scaling: StandardScaler",
        "- Algorithm: K-Means",
        "- K values tested: 2 through 7",
        "- Initializations: 10 per K",
        "- Random state: 42",
        "- Metrics: WCSS, Dunn Index and silhouette score",
        "",
        "## Clustering experiment results",
        "",
        metrics.to_markdown(index=False, floatfmt=".5f"),
        "",
        "## Candidate cluster profile",
        "",
        f"Dunn Index identifies K={candidate_k} as the initial candidate. "
        "This is not an automatic final selection; compare the other metrics "
        "and cluster interpretability before confirming K.",
        "",
        profile.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## PCA visualization",
        "",
        "See `partC1_customer_segments_pca.png`.",
        "",
        "## Outputs",
        "",
        "- `experiments/partC1_clustering_metrics.csv`",
        "- `experiments/partC1_cluster_profiles.csv`",
        "- `data/partC1_customer_segments.csv`",
        "- `models/partC1_segmentation_candidate.joblib`",
        "- `reports/partC1_customer_segments_pca.png`",
    ]

    (REPORTS / "partC1_segmentation_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\nCLUSTER PROFILES")
    print(profile.round(3).to_string(index=False))

    print("\nEXPERIMENT METRICS")
    print(metrics.round(5).to_string(index=False))

    print(f"\nINITIAL DUNN CANDIDATE K: {candidate_k}")
    print("\nPART C1 SEGMENTATION COMPLETED.")


if __name__ == "__main__":
    main()
