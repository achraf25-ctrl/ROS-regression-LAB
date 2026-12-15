"""Sim-to-real gap estimation (Phase 7 - optional ML dependency)."""

from __future__ import annotations

try:
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import StratifiedKFold, cross_val_score
except ImportError:
    np = None
    RandomForestClassifier = None
    cross_val_score = None
    StratifiedKFold = None
    permutation_importance = None

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Sim2RealResult:
    """Result of sim-to-real gap analysis."""
    classifier_accuracy: float  # Near 0.5 = small gap, near 1.0 = large gap
    feature_importances: dict[str, float]  # Top features driving separation
    metric_fidelity: dict[str, float]  # Per-metric simulator fidelity
    n_sim_runs: int
    n_real_runs: int


def extract_sim2real_features(
    bag_paths: list[Path],
    labels: list[int],  # 0 = sim, 1 = real
) -> tuple[np.ndarray, list[str]]:
    """
    Extract features for sim-to-real classification.

    Returns:
        (feature_matrix, feature_names)
    """
    if np is None:
        raise ImportError("numpy required")

    # This would extract features from bags
    # Placeholder - implement actual feature extraction
    n_samples = len(bag_paths)
    n_features = 20  # Placeholder
    features = np.random.randn(n_samples, n_features)
    feature_names = [f"feature_{i}" for i in range(n_features)]

    return features, feature_names


def train_domain_classifier(
    X: np.ndarray,
    y: np.ndarray,
    cv_folds: int = 5,
) -> tuple[RandomForestClassifier, dict]:
    """
    Train classifier to distinguish sim vs real.

    Returns:
        (model, metrics_dict)
    """
    if RandomForestClassifier is None or cross_val_score is None:
        raise ImportError("scikit-learn required")

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
    )

    # Cross-validation accuracy
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")

    # Train on full data
    clf.fit(X, y)

    return clf, {
        "cv_accuracy_mean": float(np.mean(scores)),
        "cv_accuracy_std": float(np.std(scores)),
        "cv_scores": scores.tolist(),
    }


def compute_feature_importance(
    model: RandomForestClassifier,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 10,
) -> dict[str, float]:
    """Compute permutation feature importance."""
    if permutation_importance is None:
        raise ImportError("scikit-learn required")

    result = permutation_importance(
        model, X, y,
        n_repeats=n_repeats,
        random_state=42,
        n_jobs=-1,
    )

    importances = dict(zip(feature_names, result.importances_mean))
    # Sort by importance
    importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

    return importances


def compute_metric_fidelity(
    sim_bags: list[Path],
    real_bags: list[Path],
    metric_names: list[str],
) -> dict[str, float]:
    """
    Compute per-metric simulator fidelity.

    For each metric, compare distributions between sim and real.
    Fidelity = 1 - statistical distance (e.g., KS test statistic).
    Returns NaN only when data is genuinely missing.

    Returns:
        Dict metric_name -> fidelity_score (1.0 = identical, 0.0 = completely different, NaN = no data)
    """
    from scipy import stats

    fidelities = {}

    for metric_name in metric_names:
        # Extract metric values from bags
        sim_values = _extract_metric_from_bags(sim_bags, metric_name)
        real_values = _extract_metric_from_bags(real_bags, metric_name)

        if len(sim_values) > 0 and len(real_values) > 0:
            # Kolmogorov-Smirnov test
            # Handle constant values - KS test on identical constant arrays raises
            if np.all(sim_values == sim_values[0]) and np.all(real_values == real_values[0]):
                # Both are constant - fidelity is 1 if same constant, 0 if different
                fidelity = 1.0 if sim_values[0] == real_values[0] else 0.0
            else:
                try:
                    ks_stat, p_value = stats.ks_2samp(sim_values, real_values)
                    fidelity = 1.0 - ks_stat  # KS stat in [0, 1]
                except Exception:
                    fidelity = float('nan')
            fidelities[metric_name] = max(0.0, min(1.0, fidelity))
        else:
            fidelities[metric_name] = float('nan')

    return fidelities


def _extract_metric_from_bags(bag_paths: list[Path], metric_name: str) -> np.ndarray:
    """Extract metric values from bag files. Returns empty array if not available."""
    if np is None:
        return np.array([])

    values = []
    for bag_path in bag_paths:
        try:
            # Try to load metrics.json from same directory as bag
            bag_dir = Path(bag_path)
            if bag_dir.suffix == '.db3' or bag_dir.suffix == '.yaml':
                bag_dir = bag_dir.parent

            # Check for metrics.json
            metrics_file = bag_dir / "metrics.json"
            if metrics_file.exists():
                import json
                with open(metrics_file) as f:
                    metrics = json.load(f)
                if metric_name in metrics:
                    values.append(float(metrics[metric_name]))
                    continue

            # Check for run_record.json
            record_file = bag_dir / "run_record.json"
            if record_file.exists():
                import json
                with open(record_file) as f:
                    record = json.load(f)
                metrics = record.get("metrics", {})
                if metric_name in metrics:
                    values.append(float(metrics[metric_name]))
                    continue

        except Exception:
            pass

    return np.array(values)


def analyze_sim2real_gap(
    sim_bag_dir: Path,
    real_bag_dir: Path,
    metric_names: list[str] | None = None,
) -> Sim2RealResult:
    """
    Full sim-to-real gap analysis pipeline.

    Args:
        sim_bag_dir: Directory with simulated bags
        real_bag_dir: Directory with real-world bags
        metric_names: Metrics to analyze for fidelity

    Returns:
        Sim2RealResult
    """
    if np is None:
        raise ImportError("numpy required")

    # Collect bag paths
    sim_bags = list(sim_bag_dir.glob("**/*.db3")) + list(sim_bag_dir.glob("**/metadata.yaml"))
    real_bags = list(real_bag_dir.glob("**/*.db3")) + list(real_bag_dir.glob("**/metadata.yaml"))

    if not sim_bags or not real_bags:
        raise ValueError("Need both simulated and real bags")

    # Create labels
    all_bags = sim_bags + real_bags
    labels = [0] * len(sim_bags) + [1] * len(real_bags)

    # Extract features
    X, feature_names = extract_sim2real_features(all_bags, labels)
    y = np.array(labels)

    # Train classifier
    model, cv_metrics = train_domain_classifier(X, y)

    # Feature importance
    importances = compute_feature_importance(model, X, y, feature_names)

    # Metric fidelity
    if metric_names is None:
        metric_names = ["time_to_goal", "path_length", "collision_count",
                        "min_obstacle_distance", "goal_reached", "success"]

    fidelities = compute_metric_fidelity(sim_bags, real_bags, metric_names)

    return Sim2RealResult(
        classifier_accuracy=cv_metrics["cv_accuracy_mean"],
        feature_importances=importances,
        metric_fidelity=fidelities,
        n_sim_runs=len(sim_bags),
        n_real_runs=len(real_bags),
    )


def generate_synthetic_real_bags(
    sim_bag_dir: Path,
    output_dir: Path,
    perturbations: dict[str, float] | None = None,
) -> list[Path]:
    """
    Generate synthetic "real" bags by perturbing simulated bags.

    This is for testing the pipeline without real robot data.

    Perturbations:
        - odometry_bias: Systematic bias in odometry
        - sensor_noise: Added noise to laser scans
        - actuation_delay: Control delay
        - friction_change: Different ground friction
    """
    if perturbations is None:
        perturbations = {
            "odometry_bias": 0.05,  # 5% bias
            "sensor_noise": 0.02,   # 2cm noise
            "actuation_delay": 0.1,  # 100ms delay
        }

    # This would read sim bags, apply perturbations, write new bags
    # Placeholder
    return []
