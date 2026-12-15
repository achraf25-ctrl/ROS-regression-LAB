"""Baseline comparison for regression detection."""

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np


class ComparisonResult(Enum):
    """Result of comparing a metric against baseline."""
    IMPROVED = "improved"
    UNCHANGED = "unchanged"
    REGRESSED = "regressed"
    INSUFFICIENT_DATA = "insufficient_data"


@dataclass(frozen=True)
class MetricThreshold:
    """Threshold configuration for a single metric."""
    metric_name: str
    # For metrics where lower is better (time, distance, collisions)
    regression_threshold_high: float  # % increase that counts as regression
    improvement_threshold_low: float  # % decrease that counts as improvement
    # For metrics where higher is better (success rate, min distance)
    higher_is_better: bool = False
    # Minimum number of runs required
    min_runs: int = 5


@dataclass(frozen=True)
class BaselineMetrics:
    """Baseline statistics for a scenario."""
    scenario_name: str
    metric_means: dict[str, float]
    metric_stds: dict[str, float]
    metric_ci_low: dict[str, float]  # 95% CI lower bound
    metric_ci_high: dict[str, float]  # 95% CI upper bound
    n_runs: int
    commit_hash: str
    thresholds: dict[str, MetricThreshold] = field(default_factory=dict)


@dataclass(frozen=True)
class RunMetrics:
    """Metrics from a single run."""
    scenario_name: str
    seed: int
    metrics: dict[str, float]
    success: bool
    duration_sec: float
    commit_hash: str


@dataclass(frozen=True)
class ComparisonReport:
    """Report comparing candidate runs against baseline."""
    scenario_name: str
    baseline_commit: str
    candidate_commit: str
    metric_results: dict[str, ComparisonResult]
    metric_details: dict[str, dict]  # Detailed stats per metric
    overall_regression: bool
    n_baseline_runs: int
    n_candidate_runs: int


DEFAULT_THRESHOLDS = {
    "time_to_goal": MetricThreshold(
        metric_name="time_to_goal",
        regression_threshold_high=10.0,  # 10% slower
        improvement_threshold_low=-10.0,  # 10% faster
        higher_is_better=False,
    ),
    "path_length": MetricThreshold(
        metric_name="path_length",
        regression_threshold_high=15.0,  # 15% longer path
        improvement_threshold_low=-15.0,
        higher_is_better=False,
    ),
    "collision_count": MetricThreshold(
        metric_name="collision_count",
        regression_threshold_high=50.0,  # 50% more collisions
        improvement_threshold_low=-50.0,
        higher_is_better=False,
    ),
    "min_obstacle_distance": MetricThreshold(
        metric_name="min_obstacle_distance",
        regression_threshold_high=-20.0,  # 20% closer to obstacles
        improvement_threshold_low=20.0,
        higher_is_better=True,
    ),
    "goal_reached": MetricThreshold(
        metric_name="goal_reached",
        regression_threshold_high=-10.0,  # 10% drop in success rate
        improvement_threshold_low=10.0,
        higher_is_better=True,
    ),
    "success": MetricThreshold(
        metric_name="success",
        regression_threshold_high=-10.0,
        improvement_threshold_low=10.0,
        higher_is_better=True,
    ),
}


def bootstrap_ci(data: list[float], confidence: float = 0.95, n_bootstrap: int = 10000) -> tuple[float, float]:
    """
    Compute bootstrap confidence interval.

    Args:
        data: List of values
        confidence: Confidence level (default 0.95)
        n_bootstrap: Number of bootstrap samples

    Returns:
        (lower_bound, upper_bound)
    """
    if len(data) < 2:
        return (float('nan'), float('nan'))

    data = np.array(data)
    rng = np.random.default_rng(0)
    bootstrap_means = []

    for _ in range(n_bootstrap):
        sample = rng.choice(data, size=len(data), replace=True)
        bootstrap_means.append(np.mean(sample))

    bootstrap_means = np.array(bootstrap_means)
    alpha = (1 - confidence) / 2
    lower = np.percentile(bootstrap_means, alpha * 100)
    upper = np.percentile(bootstrap_means, (1 - alpha) * 100)

    return (float(lower), float(upper))


def compute_baseline(
    runs: list[RunMetrics],
    thresholds: dict[str, MetricThreshold] | None = None,
) -> BaselineMetrics:
    """
    Compute baseline statistics from a list of runs.

    Args:
        runs: List of RunMetrics from the same scenario
        thresholds: Optional custom thresholds

    Returns:
        BaselineMetrics object
    """
    if not runs:
        raise ValueError("No runs provided")

    scenario_name = runs[0].scenario_name
    commit_hash = runs[0].commit_hash
    n_runs = len(runs)

    # Collect all metric values
    metric_values: dict[str, list[float]] = {}
    for run in runs:
        for name, value in run.metrics.items():
            if name not in metric_values:
                metric_values[name] = []
            metric_values[name].append(value)

    # Compute statistics
    metric_means = {}
    metric_stds = {}
    metric_ci_low = {}
    metric_ci_high = {}

    for name, values in metric_values.items():
        metric_means[name] = float(np.mean(values))
        metric_stds[name] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        ci_low, ci_high = bootstrap_ci(values)
        metric_ci_low[name] = ci_low
        metric_ci_high[name] = ci_high

    return BaselineMetrics(
        scenario_name=scenario_name,
        metric_means=metric_means,
        metric_stds=metric_stds,
        metric_ci_low=metric_ci_low,
        metric_ci_high=metric_ci_high,
        n_runs=n_runs,
        commit_hash=commit_hash,
        thresholds=thresholds or DEFAULT_THRESHOLDS,
    )


def compare_metric(
    baseline: BaselineMetrics,
    candidate_values: list[float],
    metric_name: str,
) -> tuple[ComparisonResult, dict]:
    """
    Compare candidate runs against baseline for a single metric.

    Uses bootstrap CI overlap test: regression if candidate CI falls
    entirely outside baseline CI in the wrong direction.

    Args:
        baseline: Baseline metrics
        candidate_values: List of values from candidate runs
        metric_name: Name of the metric

    Returns:
        (ComparisonResult, detail_dict)
    """
    threshold = baseline.thresholds.get(metric_name)
    if threshold is None:
        # Default to no threshold - just check CI overlap
        threshold = MetricThreshold(
            metric_name=metric_name,
            regression_threshold_high=10.0,
            improvement_threshold_low=-10.0,
            higher_is_better=False,
        )

    if len(candidate_values) < threshold.min_runs:
        return ComparisonResult.INSUFFICIENT_DATA, {
            "error": f"Need at least {threshold.min_runs} candidate runs, got {len(candidate_values)}",
        }

    baseline_ci_low = baseline.metric_ci_low.get(metric_name, float('nan'))
    baseline_ci_high = baseline.metric_ci_high.get(metric_name, float('nan'))
    baseline_mean = baseline.metric_means.get(metric_name, float('nan'))

    candidate_ci_low, candidate_ci_high = bootstrap_ci(candidate_values)
    candidate_mean = float(np.mean(candidate_values))

    if baseline_mean == 0 and candidate_mean != 0:
        # A percentage is undefined here. Require separation from zero.
        detail = {
            "baseline_mean": baseline_mean,
            "candidate_mean": candidate_mean,
            "relative_change_pct": None,
            "baseline_ci": [baseline_ci_low, baseline_ci_high],
            "candidate_ci": [candidate_ci_low, candidate_ci_high],
        }
        if candidate_ci_low > baseline_ci_high:
            better = threshold.higher_is_better
        elif candidate_ci_high < baseline_ci_low:
            better = not threshold.higher_is_better
        else:
            return ComparisonResult.UNCHANGED, detail
        return (ComparisonResult.IMPROVED if better else ComparisonResult.REGRESSED), detail

    # For boolean metrics (goal_reached, success), treat as rates
    if metric_name in ("goal_reached", "success"):
        baseline_rate = baseline_mean
        candidate_rate = candidate_mean

        # Compute relative change
        if baseline_rate > 0:
            rel_change = (candidate_rate - baseline_rate) / baseline_rate * 100
        else:
            rel_change = 0.0 if candidate_rate == 0 else float('inf')

        detail = {
            "baseline_rate": baseline_rate,
            "candidate_rate": candidate_rate,
            "relative_change_pct": rel_change,
            "baseline_ci": [baseline_ci_low, baseline_ci_high],
            "candidate_ci": [candidate_ci_low, candidate_ci_high],
        }

        if rel_change <= threshold.regression_threshold_high:
            return ComparisonResult.REGRESSED, detail
        elif rel_change >= abs(threshold.improvement_threshold_low):
            return ComparisonResult.IMPROVED, detail
        else:
            return ComparisonResult.UNCHANGED, detail

    # For continuous metrics
    rel_change = ((candidate_mean - baseline_mean) / abs(baseline_mean) * 100
                  if baseline_mean != 0 else 0.0)

    detail = {
        "baseline_mean": baseline_mean,
        "candidate_mean": candidate_mean,
        "relative_change_pct": rel_change,
        "baseline_ci": [baseline_ci_low, baseline_ci_high],
        "candidate_ci": [candidate_ci_low, candidate_ci_high],
        "baseline_std": baseline.metric_stds.get(metric_name, float('nan')),
        "candidate_std": float(np.std(candidate_values, ddof=1)) if len(candidate_values) > 1 else 0.0,
    }

    # Determine direction based on higher_is_better
    if threshold.higher_is_better:
        # Higher is better (e.g., min_obstacle_distance)
        if candidate_ci_high < baseline_ci_low:  # Candidate entirely below baseline
            if rel_change <= threshold.regression_threshold_high:
                return ComparisonResult.REGRESSED, detail
        elif candidate_ci_low > baseline_ci_high:  # Candidate entirely above baseline
            if rel_change >= abs(threshold.improvement_threshold_low):
                return ComparisonResult.IMPROVED, detail
    else:
        # Lower is better (e.g., time_to_goal, collisions)
        if candidate_ci_low > baseline_ci_high:  # Candidate entirely above baseline
            if rel_change >= threshold.regression_threshold_high:
                return ComparisonResult.REGRESSED, detail
        elif candidate_ci_high < baseline_ci_low:  # Candidate entirely below baseline
            if rel_change <= threshold.improvement_threshold_low:
                return ComparisonResult.IMPROVED, detail

    return ComparisonResult.UNCHANGED, detail


def compare_runs(
    baseline: BaselineMetrics,
    candidate_runs: list[RunMetrics],
) -> ComparisonReport:
    """
    Compare candidate runs against baseline.

    Args:
        baseline: Baseline metrics
        candidate_runs: List of candidate RunMetrics

    Returns:
        ComparisonReport with per-metric results
    """
    if not candidate_runs:
        raise ValueError("No candidate runs provided")

    scenario_name = baseline.scenario_name
    candidate_commit = candidate_runs[0].commit_hash

    # Group candidate values by metric
    candidate_values: dict[str, list[float]] = {}
    for run in candidate_runs:
        for name, value in run.metrics.items():
            if name not in candidate_values:
                candidate_values[name] = []
            candidate_values[name].append(value)

    # Compare each metric
    metric_results = {}
    metric_details = {}

    for metric_name in baseline.metric_means.keys():
        values = candidate_values.get(metric_name, [])
        result, detail = compare_metric(baseline, values, metric_name)
        metric_results[metric_name] = result
        metric_details[metric_name] = detail

    # Overall regression if any metric regressed
    overall_regression = any(r == ComparisonResult.REGRESSED for r in metric_results.values())

    return ComparisonReport(
        scenario_name=scenario_name,
        baseline_commit=baseline.commit_hash,
        candidate_commit=candidate_commit,
        metric_results=metric_results,
        metric_details=metric_details,
        overall_regression=overall_regression,
        n_baseline_runs=baseline.n_runs,
        n_candidate_runs=len(candidate_runs),
    )


def save_baseline(baseline: BaselineMetrics, path: Path) -> None:
    """Save baseline to JSON file."""
    data = {
        "scenario_name": baseline.scenario_name,
        "metric_means": baseline.metric_means,
        "metric_stds": baseline.metric_stds,
        "metric_ci_low": baseline.metric_ci_low,
        "metric_ci_high": baseline.metric_ci_high,
        "n_runs": baseline.n_runs,
        "commit_hash": baseline.commit_hash,
        "thresholds": {
            name: {
                "metric_name": t.metric_name,
                "regression_threshold_high": t.regression_threshold_high,
                "improvement_threshold_low": t.improvement_threshold_low,
                "higher_is_better": t.higher_is_better,
                "min_runs": t.min_runs,
            }
            for name, t in baseline.thresholds.items()
        },
    }
    path.write_text(json.dumps(data, indent=2))


def load_baseline(path: Path) -> BaselineMetrics:
    """Load baseline from JSON file."""
    data = json.loads(path.read_text())
    thresholds = {
        name: MetricThreshold(**t)
        for name, t in data.get("thresholds", {}).items()
    }
    return BaselineMetrics(
        scenario_name=data["scenario_name"],
        metric_means=data["metric_means"],
        metric_stds=data["metric_stds"],
        metric_ci_low=data["metric_ci_low"],
        metric_ci_high=data["metric_ci_high"],
        n_runs=data["n_runs"],
        commit_hash=data["commit_hash"],
        thresholds=thresholds,
    )
