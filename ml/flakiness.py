"""Flakiness detection model (Phase 2 - optional ML dependency)."""

from __future__ import annotations

try:
    import lightgbm as lgb
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from sklearn.model_selection import GroupKFold
except ImportError:
    np = None
    lgb = None
    GroupKFold = None
    precision_score = recall_score = f1_score = accuracy_score = None

from dataclasses import dataclass
from pathlib import Path


@dataclass
class FlakinessFeatures:
    """Features for flakiness prediction."""
    seed: int
    initial_x: float
    initial_y: float
    initial_yaw: float
    bag_duration: float
    bag_message_count: int
    timing_jitter: float  # Std of inter-message intervals
    cpu_load_mean: float
    cpu_load_std: float
    memory_usage_mb: float


@dataclass
class FlakinessResult:
    """Flakiness prediction result."""
    is_flaky: bool
    probability: float
    threshold: float


def extract_flakiness_features(
    run_record_path: Path,
    bag_path: Path,
) -> FlakinessFeatures:
    """
    Extract features for flakiness prediction from a run.

    This is a placeholder - would need actual system monitoring data.
    """
    import json

    # Load run record
    with open(run_record_path) as f:
        record = json.load(f)

    # Extract basic features
    seed = record.get("seed", 42)

    # Initial pose from scenario (placeholder)
    initial_x = 0.0
    initial_y = 0.0
    initial_yaw = 0.0

    # Bag stats (placeholder)
    bag_duration = 0.0
    bag_message_count = 0
    timing_jitter = 0.0

    # System metrics (placeholder - would need actual monitoring)
    cpu_load_mean = 50.0
    cpu_load_std = 10.0
    memory_usage_mb = 1024.0

    return FlakinessFeatures(
        seed=seed,
        initial_x=initial_x,
        initial_y=initial_y,
        initial_yaw=initial_yaw,
        bag_duration=bag_duration,
        bag_message_count=bag_message_count,
        timing_jitter=timing_jitter,
        cpu_load_mean=cpu_load_mean,
        cpu_load_std=cpu_load_std,
        memory_usage_mb=memory_usage_mb,
    )


def features_to_array(features_list: list[FlakinessFeatures]) -> np.ndarray:
    """Convert list of FlakinessFeatures to numpy array."""
    if np is None:
        raise ImportError("numpy required")

    arr = np.array([
        [
            f.seed, f.initial_x, f.initial_y, f.initial_yaw,
            f.bag_duration, f.bag_message_count, f.timing_jitter,
            f.cpu_load_mean, f.cpu_load_std, f.memory_usage_mb,
        ]
        for f in features_list
    ])
    return arr


def majority_class_baseline(labels: np.ndarray) -> np.ndarray:
    """Baseline: always predict majority class."""
    if np is None:
        raise ImportError("numpy required")

    unique, counts = np.unique(labels, return_counts=True)
    majority = unique[np.argmax(counts)]
    return np.full_like(labels, majority)


def train_flakiness_model(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,  # Scenario IDs for grouped CV
    params: dict | None = None,
) -> lgb.Booster:
    """
    Train LightGBM flakiness model with grouped cross-validation.

    Args:
        X: Feature matrix (n_samples, n_features)
        y: Binary labels (1 = flaky, 0 = stable)
        groups: Group labels for GroupKFold (scenario IDs)
        params: LightGBM parameters

    Returns:
        Trained LightGBM model
    """
    if lgb is None:
        raise ImportError("LightGBM required")

    default_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "random_state": 42,
    }
    if params:
        default_params.update(params)

    # Determine valid number of splits based on unique groups
    n_unique_groups = len(np.unique(groups))
    n_splits = min(5, n_unique_groups)

    if n_splits < 2:
        raise ValueError(f"Need at least 2 unique groups for GroupKFold, got {n_unique_groups}")

    # Grouped cross-validation
    gkf = GroupKFold(n_splits=n_splits)
    models = []
    scores = []

    for train_idx, val_idx in gkf.split(X, y, groups):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Check class balance in training fold
        if len(np.unique(y_train)) < 2:
            # Skip fold with only one class
            scores.append({
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "accuracy": 0.0,
            })
            continue

        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        model = lgb.train(
            default_params,
            train_data,
            valid_sets=[val_data],
            num_boost_round=1000,
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
        )
        models.append(model)

        # Evaluate
        y_pred = (model.predict(X_val) > 0.5).astype(int)
        scores.append({
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "recall": recall_score(y_val, y_pred, zero_division=0),
            "f1": f1_score(y_val, y_pred, zero_division=0),
            "accuracy": accuracy_score(y_val, y_pred),
        })

    if not models:
        raise ValueError("No valid training folds - insufficient class diversity")

    # Return model from best fold
    best_idx = np.argmax([s["f1"] for s in scores])
    return models[best_idx], scores


def predict_flakiness(
    model: lgb.Booster,
    X: np.ndarray,
    threshold: float = 0.5,
) -> list[FlakinessResult]:
    """Predict flakiness for new runs."""
    if lgb is None:
        raise ImportError("LightGBM required")

    probs = model.predict(X)
    return [
        FlakinessResult(
            is_flaky=bool(p > threshold),
            probability=float(p),
            threshold=threshold,
        )
        for p in probs
    ]


def evaluate_flakiness_model(
    model: lgb.Booster,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """
    Evaluate flakiness model with grouped cross-validation.

    Returns metrics for both model and majority-class baseline.
    """
    if lgb is None or np is None:
        raise ImportError("LightGBM and numpy required")

    gkf = GroupKFold(n_splits=5)
    model_scores = []
    baseline_scores = []

    for train_idx, val_idx in gkf.split(X, y, groups):
        X_val, y_val = X[val_idx], y[val_idx]

        # Model predictions
        probs = model.predict(X_val)
        y_pred = (probs > threshold).astype(int)

        model_scores.append({
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "recall": recall_score(y_val, y_pred, zero_division=0),
            "f1": f1_score(y_val, y_pred, zero_division=0),
            "accuracy": accuracy_score(y_val, y_pred),
        })

        # Baseline predictions
        y_baseline = majority_class_baseline(y_val)
        baseline_scores.append({
            "precision": precision_score(y_val, y_baseline, zero_division=0),
            "recall": recall_score(y_val, y_baseline, zero_division=0),
            "f1": f1_score(y_val, y_baseline, zero_division=0),
            "accuracy": accuracy_score(y_val, y_baseline),
        })

    return {
        "model": {
            "precision": np.mean([s["precision"] for s in model_scores]),
            "recall": np.mean([s["recall"] for s in model_scores]),
            "f1": np.mean([s["f1"] for s in model_scores]),
            "accuracy": np.mean([s["accuracy"] for s in model_scores]),
            "per_fold": model_scores,
        },
        "baseline": {
            "precision": np.mean([s["precision"] for s in baseline_scores]),
            "recall": np.mean([s["recall"] for s in baseline_scores]),
            "f1": np.mean([s["f1"] for s in baseline_scores]),
            "accuracy": np.mean([s["accuracy"] for s in baseline_scores]),
            "per_fold": baseline_scores,
        },
    }
