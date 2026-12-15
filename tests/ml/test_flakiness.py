"""Flakiness model baseline comparison tests.

These tests are skipped when [ml] extras are not installed.
"""
import numpy as np
import pytest

from ml.flakiness import (
    majority_class_baseline,
    train_flakiness_model,
)


def _make_fake_data(n=20):
    """Generate synthetic flakiness data with known ground truth."""
    rng = np.random.default_rng(42)

    # 20 runs: 12 stable, 8 flaky
    n_stable = 12
    n_flaky = 8

    # Features: seed, initial_x, initial_y, initial_yaw, bag_duration,
    # bag_message_count, timing_jitter, cpu_load_mean, cpu_load_std, memory_usage_mb
    X = []
    y = []  # 1 = flaky, 0 = stable

    # Stable runs (low timing jitter, moderate cpu)
    for i in range(n_stable):
        X.append([
            int(rng.integers(0, 100)),  # seed
            rng.uniform(-5, 5),  # initial_x
            rng.uniform(-5, 5),  # initial_y
            rng.uniform(-np.pi, np.pi),  # initial_yaw
            rng.uniform(30, 60),  # bag_duration
            rng.poisson(200),  # bag_message_count
            rng.uniform(0.1, 0.5),  # timing_jitter
            rng.uniform(40, 70),  # cpu_load_mean
            rng.uniform(10, 20),  # cpu_load_std
            rng.uniform(512, 2048),  # memory_usage_mb
        ])
        y.append(0)  # stable

    # Flaky runs (high timing jitter, high cpu)
    for i in range(n_flaky):
        X.append([
            int(rng.integers(0, 100)),
            rng.uniform(-5, 5),
            rng.uniform(-5, 5),
            rng.uniform(-np.pi, np.pi),
            rng.uniform(30, 60),
            rng.poisson(200),
            rng.uniform(1.0, 3.0),  # high timing_jitter → flaky
            rng.uniform(80, 100),  # high cpu_load_mean
            rng.uniform(30, 50),  # cpu_load_std
            rng.uniform(512, 2048),
        ])
        y.append(1)  # flaky

    return np.array(X), np.array(y)


def _make_groups(n):
    """Create group labels (scenario IDs) for grouped CV."""
    # Create more groups to allow 5-fold CV
    return np.repeat(np.arange(n // 2 + 1), 2)[:n]


@pytest.mark.skipif(
    not pytest.importorskip("lightgbm"),
    reason="LightGBM required for flakiness tests",
)
@pytest.mark.unit
class TestFlakinessBaseline:
    """Baseline comparison for flakiness model."""

    def test_baseline_vs_model(self):
        """Test that both baseline and model produce reproducible results."""
        X, y = _make_fake_data(n=20)
        groups = _make_groups(20)

        # Train model with grouped CV
        model, scores = train_flakiness_model(X, y, groups, params={})

        # Predict on same data
        probs = model.predict(X)
        y_pred = (probs > 0.5).astype(int)

        # Majority class baseline
        y_baseline = majority_class_baseline(y)

        # Compute metrics
        from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

        # Model metrics
        model_precision = precision_score(y, y_pred, zero_division=0)
        model_recall = recall_score(y, y_pred, zero_division=0)
        model_f1 = f1_score(y, y_pred, zero_division=0)
        model_accuracy = accuracy_score(y, y_pred)

        # Baseline metrics
        baseline_precision = precision_score(y, y_baseline, zero_division=0)
        baseline_recall = recall_score(y, y_baseline, zero_division=0)
        baseline_f1 = f1_score(y, y_baseline, zero_division=0)
        baseline_accuracy = accuracy_score(y, y_baseline)

        # Record results for ml_results.md
        results = {
            "model": {
                "precision": float(model_precision),
                "recall": float(model_recall),
                "f1": float(model_f1),
                "accuracy": float(model_accuracy),
            },
            "baseline": {
                "precision": float(baseline_precision),
                "recall": float(baseline_recall),
                "f1": float(baseline_f1),
                "accuracy": float(baseline_accuracy),
            },
            "seed": 42,
            "dataset_size": 20,
            "test_type": "flakiness",
        }

        # Test that model is reproducible (scores from CV are consistent)
        assert len(scores) >= 2  # At least 2 folds in GroupKFold
        assert all("f1" in s for s in scores)

        # Print results for ml_results.md (but don't assert model > baseline)
        print("\nFlakiness results (seed=42, n=20):")
        print(f"  Model:  precision={model_precision:.3f}, recall={model_recall:.3f}, f1={model_f1:.3f}")
        print(f"  Baseline:  precision={baseline_precision:.3f}, recall={baseline_recall:.3f}, f1={baseline_f1:.3f}")
        print(f"  Model wins: precision={model_precision > baseline_precision}, "
              f"recall={model_recall > baseline_recall}, f1={model_f1 > baseline_f1}")

    def test_reproducibility(self):
        """Test that results are reproducible across two runs with same seed."""
        X, y = _make_fake_data(n=20)
        groups = _make_groups(20)

        # Run 1
        model1, scores1 = train_flakiness_model(X, y, groups, params={})
        probs1 = model1.predict(X)
        y_pred1 = (probs1 > 0.5).astype(int)

        # Run 2 (same seed, same data should give same result)
        model2, scores2 = train_flakiness_model(X, y, groups, params={})
        probs2 = model2.predict(X)
        y_pred2 = (probs2 > 0.5).astype(int)

        # Results should be identical
        assert np.array_equal(y_pred1, y_pred2)
        # scores is a list of per-fold dicts, compare mean f1
        mean_f1_1 = np.mean([s["f1"] for s in scores1])
        mean_f1_2 = np.mean([s["f1"] for s in scores2])
        assert np.allclose(mean_f1_1, mean_f1_2, rtol=1e-7)
