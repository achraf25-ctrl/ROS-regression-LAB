"""Failure clustering (Phase 3 - optional ML dependency)."""

from __future__ import annotations

try:
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
except ImportError:
    np = None
    KMeans = None
    adjusted_rand_score = None

try:
    import hdbscan
except ImportError:
    hdbscan = None

from dataclasses import dataclass


@dataclass
class ClusteringResult:
    """Result of clustering failed runs."""
    labels: np.ndarray
    n_clusters: int
    cluster_centers: np.ndarray | None = None
    cluster_labels: dict[int, str] = None  # human-readable labels


def kmeans_baseline(
    features: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
) -> ClusteringResult:
    """
    Baseline clustering using k-means on hand-crafted features.

    Args:
        features: (n_samples, n_features) array
        n_clusters: Number of clusters
        random_state: Random seed

    Returns:
        ClusteringResult with labels
    """
    if KMeans is None:
        raise ImportError("scikit-learn required for k-means clustering")

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(features)

    return ClusteringResult(
        labels=labels,
        n_clusters=n_clusters,
        cluster_centers=kmeans.cluster_centers_,
        cluster_labels={i: f"cluster_{i}" for i in range(n_clusters)},
    )


def learned_clustering(
    features: np.ndarray,
    min_cluster_size: int = 5,
    min_samples: int = 3,
) -> ClusteringResult:
    """
    Learned clustering using HDBSCAN on embeddings.

    Args:
        features: (n_samples, n_features) array (embeddings from encoder)
        min_cluster_size: Minimum cluster size for HDBSCAN
        min_samples: Minimum samples for HDBSCAN

    Returns:
        ClusteringResult with labels (-1 for noise)
    """
    if hdbscan is None:
        raise ImportError("hdbscan required for learned clustering")

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='euclidean',
        cluster_selection_method='eom',
    )
    labels = clusterer.fit_predict(features)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    return ClusteringResult(
        labels=labels,
        n_clusters=n_clusters,
        cluster_labels={i: f"cluster_{i}" for i in range(n_clusters) if i != -1},
    )


def label_clusters(
    features: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
) -> dict[int, str]:
    """
    Generate human-readable labels for clusters based on feature statistics.

    Args:
        features: (n_samples, n_features) array
        labels: Cluster labels
        feature_names: Names of features

    Returns:
        Dict mapping cluster_id -> description
    """
    if np is None:
        raise ImportError("numpy required")

    cluster_labels = {}
    unique_labels = set(labels)
    unique_labels.discard(-1)  # Remove noise

    for cluster_id in unique_labels:
        mask = labels == cluster_id
        cluster_features = features[mask]

        # Find most distinctive features (highest z-score vs global)
        global_mean = np.mean(features, axis=0)
        global_std = np.std(features, axis=0) + 1e-8
        cluster_mean = np.mean(cluster_features, axis=0)
        z_scores = (cluster_mean - global_mean) / global_std

        # Top 3 distinctive features
        top_indices = np.argsort(np.abs(z_scores))[-3:][::-1]

        parts = []
        for idx in top_indices:
            fname = feature_names[idx]
            z = z_scores[idx]
            direction = "high" if z > 0 else "low"
            parts.append(f"{fname}={direction}")

        cluster_labels[cluster_id] = "; ".join(parts)

    return cluster_labels


def evaluate_clustering(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
) -> float:
    """
    Evaluate clustering against ground truth using adjusted Rand index.

    Args:
        true_labels: Ground truth labels
        pred_labels: Predicted labels

    Returns:
        Adjusted Rand Index (1.0 = perfect match, 0.0 = random)
    """
    if adjusted_rand_score is None:
        raise ImportError("scikit-learn required for evaluation")

    return adjusted_rand_score(true_labels, pred_labels)
