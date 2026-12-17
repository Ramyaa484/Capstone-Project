import numpy as np
import pandas as pd

from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler



RANDOM_STATE = 42

CUSTOMER_FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]


def calculate_dunn_index(X, labels):
    """Calculate Dunn index from its mathematical definition."""

    X = np.asarray(X)
    labels = np.asarray(labels)

    unique_labels = np.unique(labels)

    if len(unique_labels) < 2:
        raise ValueError("At least two clusters are required.")

    clusters = [
        X[labels == label]
        for label in unique_labels
    ]

    # Maximum distance within any cluster
    max_intra_distance = 0.0


    for cluster in clusters:
        if len(cluster) > 1:
            diameter = float(pdist(cluster).max())

            max_intra_distance = max(
                max_intra_distance,
                diameter
            )

    # Minimum distance between different clusters
    min_inter_distance = np.inf

    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):

            distance = float(
                cdist(clusters[i], clusters[j]).min()
            )

            min_inter_distance = min(
                min_inter_distance,
                distance
            )
    if max_intra_distance == 0:
        raise ValueError("Cluster diameter cannot be zero.")

    return float(
        min_inter_distance / max_intra_distance
    )


def evaluate_customer_clusters(customers):
    """Standardise features and evaluate K-Means for K=2 to 7."""

    X = customers[CUSTOMER_FEATURES].copy()

    assert not X.isna().any().any(), (
        "Missing customer features detected."
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    assert np.isfinite(X_scaled).all()

    assert np.allclose(
        X_scaled.mean(axis=0),
        0,
        atol=1e-8
    )

    assert np.allclose(
        X_scaled.std(axis=0),
        1,
        atol=1e-8
    )

    results = []
    models = {}

    for k in range(2, 8):

        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=RANDOM_STATE
        )

        labels = model.fit_predict(X_scaled)

        assert len(np.unique(labels)) == k

        dunn = calculate_dunn_index(
            X_scaled,
            labels
        )

        results.append({
            "K": k,
            "WCSS": float(model.inertia_),
            "Dunn_Index": dunn
        })

        models[k] = model

    results = pd.DataFrame(results)

    return results, scaler, X_scaled, models