"""Tests for the comparator module."""


import numpy as np
import pytest

from metrics.comparator import (
    DEFAULT_THRESHOLDS,
    BaselineMetrics,
    ComparisonResult,
    MetricThreshold,
    RunMetrics,
    bootstrap_ci,
    compare_metric,
    compare_runs,
    compute_baseline,
    load_baseline,
    save_baseline,
)


class TestMetricThreshold:
    """Tests for MetricThreshold dataclass."""

    def test_default_threshold(self):
        """Test creating a threshold with defaults."""
        threshold = MetricThreshold(
            metric_name="test_metric",
            regression_threshold_high=10.0,
            improvement_threshold_low=-10.0,
        )
        assert threshold.metric_name == "test_metric"
        assert threshold.regression_threshold_high == 10.0
        assert threshold.improvement_threshold_low == -10.0
        assert threshold.higher_is_better is False
        assert threshold.min_runs == 5

    def test_custom_threshold(self):
        """Test creating a custom threshold."""
        threshold = MetricThreshold(
            metric_name="test_metric",
            regression_threshold_high=20.0,
            improvement_threshold_low=-15.0,
            higher_is_better=True,
            min_runs=3,
        )
        assert threshold.regression_threshold_high == 20.0
        assert threshold.improvement_threshold_low == -15.0
        assert threshold.higher_is_better is True
        assert threshold.min_runs == 3


class TestBootstrapCI:
    """Tests for bootstrap_ci function."""

    def test_bootstrap_ci_basic(self):
        """Test bootstrap CI with basic data."""
        data = [1.0, 2.0, 3.0, 4.0, 5.0]
        low, high = bootstrap_ci(data, confidence=0.95, n_bootstrap=1000)

        assert low <= high
        assert 1.0 <= low <= 5.0
        assert 1.0 <= high <= 5.0

    def test_bootstrap_ci_insufficient_data(self):
        """Test bootstrap CI with insufficient data."""
        data = [1.0]
        low, high = bootstrap_ci(data)

        assert np.isnan(low)
        assert np.isnan(high)

    def test_bootstrap_ci_empty(self):
        """Test bootstrap CI with empty data."""
        data = []
        low, high = bootstrap_ci(data)

        assert np.isnan(low)
        assert np.isnan(high)


class TestComputeBaseline:
    """Tests for compute_baseline function."""

    def test_compute_baseline_basic(self):
        """Test computing baseline from runs."""
        runs = [
            RunMetrics(
                scenario_name="test_scenario",
                seed=42,
                metrics={"time_to_goal": 10.0, "path_length": 5.0, "collision_count": 0},
                success=True,
                duration_sec=10.0,
                commit_hash="abc123",
            ),
            RunMetrics(
                scenario_name="test_scenario",
                seed=123,
                metrics={"time_to_goal": 12.0, "path_length": 5.5, "collision_count": 0},
                success=True,
                duration_sec=12.0,
                commit_hash="abc123",
            ),
            RunMetrics(
                scenario_name="test_scenario",
                seed=456,
                metrics={"time_to_goal": 11.0, "path_length": 5.2, "collision_count": 1},
                success=False,
                duration_sec=11.0,
                commit_hash="abc123",
            ),
        ]

        baseline = compute_baseline(runs, DEFAULT_THRESHOLDS)

        assert baseline.scenario_name == "test_scenario"
        assert baseline.n_runs == 3
        assert baseline.commit_hash == "abc123"
        assert "time_to_goal" in baseline.metric_means
        assert "path_length" in baseline.metric_means
        assert "collision_count" in baseline.metric_means

    def test_compute_baseline_empty(self):
        """Test computing baseline with no runs."""
        with pytest.raises(ValueError, match="No runs provided"):
            compute_baseline([])

    def test_compute_baseline_thresholds(self):
        """Test that thresholds are included in baseline."""
        runs = [
            RunMetrics(
                scenario_name="test_scenario",
                seed=42,
                metrics={"time_to_goal": 10.0},
                success=True,
                duration_sec=10.0,
                commit_hash="abc123",
            ),
        ]

        custom_thresholds = {
            "time_to_goal": MetricThreshold(
                metric_name="time_to_goal",
                regression_threshold_high=5.0,
                improvement_threshold_low=-5.0,
            ),
        }

        baseline = compute_baseline(runs, custom_thresholds)

        assert "time_to_goal" in baseline.thresholds
        assert baseline.thresholds["time_to_goal"].regression_threshold_high == 5.0


class TestCompareMetric:
    """Tests for compare_metric function."""

    def test_compare_metric_regression_lower_is_better(self):
        """Test detecting regression for lower-is-better metric."""
        baseline = BaselineMetrics(
            scenario_name="test",
            metric_means={"time_to_goal": 10.0},
            metric_stds={"time_to_goal": 1.0},
            metric_ci_low={"time_to_goal": 8.5},
            metric_ci_high={"time_to_goal": 11.5},
            n_runs=10,
            commit_hash="baseline",
            thresholds={
                "time_to_goal": MetricThreshold(
                    metric_name="time_to_goal",
                    regression_threshold_high=10.0,
                    improvement_threshold_low=-10.0,
                    higher_is_better=False,
                    min_runs=3,
                ),
            },
        )

        # Candidate values significantly higher (worse)
        candidate_values = [15.0, 16.0, 14.0, 15.5, 14.5]

        result, detail = compare_metric(baseline, candidate_values, "time_to_goal")

        assert result == ComparisonResult.REGRESSED
        assert detail["relative_change_pct"] > 10.0

    def test_compare_metric_improvement_lower_is_better(self):
        """Test detecting improvement for lower-is-better metric."""
        baseline = BaselineMetrics(
            scenario_name="test",
            metric_means={"time_to_goal": 10.0},
            metric_stds={"time_to_goal": 1.0},
            metric_ci_low={"time_to_goal": 8.5},
            metric_ci_high={"time_to_goal": 11.5},
            n_runs=10,
            commit_hash="baseline",
            thresholds={
                "time_to_goal": MetricThreshold(
                    metric_name="time_to_goal",
                    regression_threshold_high=10.0,
                    improvement_threshold_low=-10.0,
                    higher_is_better=False,
                    min_runs=3,
                ),
            },
        )

        # Candidate values significantly lower (better)
        candidate_values = [5.0, 5.5, 4.5, 5.0, 5.5]

        result, detail = compare_metric(baseline, candidate_values, "time_to_goal")

        assert result == ComparisonResult.IMPROVED
        assert detail["relative_change_pct"] < -10.0

    def test_compare_metric_unchanged(self):
        """Test unchanged result for similar values."""
        baseline = BaselineMetrics(
            scenario_name="test",
            metric_means={"time_to_goal": 10.0},
            metric_stds={"time_to_goal": 1.0},
            metric_ci_low={"time_to_goal": 8.5},
            metric_ci_high={"time_to_goal": 11.5},
            n_runs=10,
            commit_hash="baseline",
            thresholds={
                "time_to_goal": MetricThreshold(
                    metric_name="time_to_goal",
                    regression_threshold_high=10.0,
                    improvement_threshold_low=-10.0,
                    higher_is_better=False,
                    min_runs=3,
                ),
            },
        )

        # Candidate values similar to baseline
        candidate_values = [10.0, 10.5, 9.5, 10.0, 10.0]

        result, detail = compare_metric(baseline, candidate_values, "time_to_goal")

        assert result == ComparisonResult.UNCHANGED

    def test_compare_metric_higher_is_better(self):
        """Test comparison for higher-is-better metric."""
        baseline = BaselineMetrics(
            scenario_name="test",
            metric_means={"min_obstacle_distance": 1.0},
            metric_stds={"min_obstacle_distance": 0.2},
            metric_ci_low={"min_obstacle_distance": 0.8},
            metric_ci_high={"min_obstacle_distance": 1.2},
            n_runs=10,
            commit_hash="baseline",
            thresholds={
                "min_obstacle_distance": MetricThreshold(
                    metric_name="min_obstacle_distance",
                    regression_threshold_high=-20.0,
                    improvement_threshold_low=20.0,
                    higher_is_better=True,
                    min_runs=3,
                ),
            },
        )

        # Candidate values lower (worse for higher-is-better)
        candidate_values = [0.5, 0.6, 0.4, 0.5, 0.5]

        result, detail = compare_metric(baseline, candidate_values, "min_obstacle_distance")

        assert result == ComparisonResult.REGRESSED

    def test_compare_metric_insufficient_data(self):
        """Test insufficient data result."""
        baseline = BaselineMetrics(
            scenario_name="test",
            metric_means={"time_to_goal": 10.0},
            metric_stds={"time_to_goal": 1.0},
            metric_ci_low={"time_to_goal": 8.5},
            metric_ci_high={"time_to_goal": 11.5},
            n_runs=10,
            commit_hash="baseline",
            thresholds={
                "time_to_goal": MetricThreshold(
                    metric_name="time_to_goal",
                    regression_threshold_high=10.0,
                    improvement_threshold_low=-10.0,
                    higher_is_better=False,
                    min_runs=5,
                ),
            },
        )

        # Only 2 candidate runs
        candidate_values = [12.0, 13.0]

        result, detail = compare_metric(baseline, candidate_values, "time_to_goal")

        assert result == ComparisonResult.INSUFFICIENT_DATA
        assert "error" in detail

    def test_compare_metric_boolean_success_rate(self):
        """Test comparison for boolean metrics (success rate)."""
        baseline = BaselineMetrics(
            scenario_name="test",
            metric_means={"success": 0.8},  # 80% success rate
            metric_stds={"success": 0.4},
            metric_ci_low={"success": 0.5},
            metric_ci_high={"success": 1.0},
            n_runs=10,
            commit_hash="baseline",
            thresholds={
                "success": MetricThreshold(
                    metric_name="success",
                    regression_threshold_high=-10.0,  # 10% drop
                    improvement_threshold_low=10.0,
                    higher_is_better=True,
                    min_runs=3,
                ),
            },
        )

        # Candidate success rate dropped to 50%
        candidate_values = [0.0, 1.0, 0.0, 1.0, 0.0]  # 2/5 = 40%

        result, detail = compare_metric(baseline, candidate_values, "success")

        assert result == ComparisonResult.REGRESSED
        assert detail["baseline_rate"] == 0.8
        assert detail["candidate_rate"] == 0.4


class TestCompareRuns:
    """Tests for compare_runs function."""

    def test_compare_runs_basic(self):
        """Test comparing candidate runs against baseline."""
        baseline = BaselineMetrics(
            scenario_name="test_scenario",
            metric_means={
                "time_to_goal": 10.0,
                "path_length": 5.0,
                "collision_count": 0.0,
                "success": 1.0,
            },
            metric_stds={
                "time_to_goal": 1.0,
                "path_length": 0.5,
                "collision_count": 0.0,
                "success": 0.0,
            },
            metric_ci_low={
                "time_to_goal": 8.5,
                "path_length": 4.5,
                "collision_count": 0.0,
                "success": 1.0,
            },
            metric_ci_high={
                "time_to_goal": 11.5,
                "path_length": 5.5,
                "collision_count": 0.0,
                "success": 1.0,
            },
            n_runs=10,
            commit_hash="baseline_commit",
            thresholds=DEFAULT_THRESHOLDS,
        )

        candidate_runs = [
            RunMetrics(
                scenario_name="test_scenario",
                seed=42,
                metrics={"time_to_goal": 15.0, "path_length": 7.0, "collision_count": 1, "success": 0.0},
                success=False,
                duration_sec=15.0,
                commit_hash="candidate_commit",
            ),
            RunMetrics(
                scenario_name="test_scenario",
                seed=123,
                metrics={"time_to_goal": 16.0, "path_length": 7.5, "collision_count": 1, "success": 0.0},
                success=False,
                duration_sec=16.0,
                commit_hash="candidate_commit",
            ),
            RunMetrics(
                scenario_name="test_scenario",
                seed=456,
                metrics={"time_to_goal": 14.0, "path_length": 6.5, "collision_count": 0, "success": 1.0},
                success=True,
                duration_sec=14.0,
                commit_hash="candidate_commit",
            ),
            RunMetrics(
                scenario_name="test_scenario",
                seed=789,
                metrics={"time_to_goal": 15.5, "path_length": 7.2, "collision_count": 1, "success": 0.0},
                success=False,
                duration_sec=15.5,
                commit_hash="candidate_commit",
            ),
            RunMetrics(
                scenario_name="test_scenario",
                seed=999,
                metrics={"time_to_goal": 14.5, "path_length": 6.8, "collision_count": 0, "success": 1.0},
                success=True,
                duration_sec=14.5,
                commit_hash="candidate_commit",
            ),
        ]

        report = compare_runs(baseline, candidate_runs)

        assert report.scenario_name == "test_scenario"
        assert report.baseline_commit == "baseline_commit"
        assert report.candidate_commit == "candidate_commit"
        assert report.n_baseline_runs == 10
        assert report.n_candidate_runs == 5
        assert "time_to_goal" in report.metric_results
        assert "path_length" in report.metric_results
        assert "collision_count" in report.metric_results
        assert "success" in report.metric_results

    def test_compare_runs_empty_candidates(self):
        """Test comparing with no candidate runs."""
        baseline = BaselineMetrics(
            scenario_name="test",
            metric_means={"time_to_goal": 10.0},
            metric_stds={"time_to_goal": 1.0},
            metric_ci_low={"time_to_goal": 8.5},
            metric_ci_high={"time_to_goal": 11.5},
            n_runs=10,
            commit_hash="baseline",
            thresholds=DEFAULT_THRESHOLDS,
        )

        with pytest.raises(ValueError, match="No candidate runs provided"):
            compare_runs(baseline, [])


class TestSaveLoadBaseline:
    """Tests for saving and loading baselines."""

    def test_save_and_load_baseline(self, temp_dir):
        """Test saving and loading a baseline."""
        baseline = BaselineMetrics(
            scenario_name="test_scenario",
            metric_means={"time_to_goal": 10.0, "path_length": 5.0},
            metric_stds={"time_to_goal": 1.0, "path_length": 0.5},
            metric_ci_low={"time_to_goal": 8.5, "path_length": 4.5},
            metric_ci_high={"time_to_goal": 11.5, "path_length": 5.5},
            n_runs=10,
            commit_hash="abc123",
            thresholds={
                "time_to_goal": MetricThreshold(
                    metric_name="time_to_goal",
                    regression_threshold_high=10.0,
                    improvement_threshold_low=-10.0,
                    higher_is_better=False,
                ),
            },
        )

        baseline_path = temp_dir / "test_baseline.json"
        save_baseline(baseline, baseline_path)

        assert baseline_path.exists()

        loaded = load_baseline(baseline_path)

        assert loaded.scenario_name == baseline.scenario_name
        assert loaded.n_runs == baseline.n_runs
        assert loaded.commit_hash == baseline.commit_hash
        assert loaded.metric_means == baseline.metric_means
        assert "time_to_goal" in loaded.thresholds


class TestDefaultThresholds:
    """Tests for DEFAULT_THRESHOLDS."""

    def test_default_thresholds_exist(self):
        """Test that default thresholds exist for all expected metrics."""
        expected_metrics = [
            "time_to_goal",
            "path_length",
            "collision_count",
            "min_obstacle_distance",
            "goal_reached",
            "success",
        ]

        for metric in expected_metrics:
            assert metric in DEFAULT_THRESHOLDS
            threshold = DEFAULT_THRESHOLDS[metric]
            assert isinstance(threshold, MetricThreshold)
            assert threshold.metric_name == metric

    def test_default_thresholds_values(self):
        """Test default threshold values."""
        assert DEFAULT_THRESHOLDS["time_to_goal"].regression_threshold_high == 10.0
        assert DEFAULT_THRESHOLDS["collision_count"].regression_threshold_high == 50.0
        assert DEFAULT_THRESHOLDS["min_obstacle_distance"].higher_is_better is True
        assert DEFAULT_THRESHOLDS["success"].higher_is_better is True


@pytest.mark.parametrize("metric,expected", [
    ("collision_count", ComparisonResult.REGRESSED),
    ("success", ComparisonResult.IMPROVED),
])
def test_departure_from_zero(metric, expected):
    zero = {metric: 0.0}
    baseline = BaselineMetrics(
        scenario_name="zero", metric_means=zero, metric_stds=zero,
        metric_ci_low=zero, metric_ci_high=zero, n_runs=10,
        commit_hash="test", thresholds=DEFAULT_THRESHOLDS,
    )
    result, detail = compare_metric(baseline, [1.0] * 10, metric)
    assert result == expected
    assert detail["relative_change_pct"] is None
    assert compare_metric(baseline, [0.0] * 10, metric)[0] == ComparisonResult.UNCHANGED
