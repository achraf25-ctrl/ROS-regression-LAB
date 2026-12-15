"""Orchestrator for running scenario suites."""

import json
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import yaml

from adapters.base import RunResult, ScenarioConfig, SimulatorAdapter, load_scenario_config
from adapters.gazebo import GazeboAdapter
from metrics.comparator import (
    DEFAULT_THRESHOLDS,
    RunMetrics,
    compare_runs,
    compute_baseline,
    load_baseline,
    save_baseline,
)
from metrics.navigation import MetricConfig, NavigationMetrics, compute_all_navigation_metrics


@dataclass
class SuiteConfig:
    """Configuration for a test suite."""
    name: str
    scenarios: list[str]  # List of scenario YAML file paths
    seeds: list[int] = None
    adapter: str = "gazebo"
    parallel: bool = False
    max_workers: int = 2
    output_dir: str = "results"
    record_bags: bool = True
    replay_bags: bool = False
    compare_to_baseline: bool = False
    baseline_dir: str = "baselines"

    def __post_init__(self):
        if self.seeds is None:
            self.seeds = [42, 123, 456, 789, 999, 111, 222, 333, 444, 555]


@dataclass
class RunRecord:
    """Record of a single scenario run."""
    run_id: str
    scenario_name: str
    seed: int
    commit_hash: str
    timestamp: str
    success: bool
    bag_path: str | None
    metrics: dict
    duration_sec: float
    error_message: str | None = None


def get_git_commit_hash() -> str:
    """Get current git commit hash."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=Path.cwd(),
        )
        if result.returncode == 0:
            return result.stdout.strip()[:8]
    except Exception:
        pass
    return "unknown"


def create_adapter(name: str, **kwargs) -> SimulatorAdapter:
    """Factory function to create simulator adapter."""
    if name == "lightweight":
        from adapters.lightweight import LightweightAdapter
        return LightweightAdapter(**kwargs)
    if name == "gazebo":
        return GazeboAdapter(**kwargs)
    raise ValueError(f"Unknown adapter: {name}")


class SuiteRunner:
    """Runs a suite of scenarios and collects results."""

    def __init__(self, config: SuiteConfig):
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.baseline_dir = Path(config.baseline_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.baseline_dir.mkdir(parents=True, exist_ok=True)
        self.commit_hash = get_git_commit_hash()
        self.adapter = create_adapter(config.adapter)
        self.run_records: list[RunRecord] = []

    def run_scenario(
        self,
        scenario_path: Path,
        seed: int,
        run_index: int,
    ) -> RunRecord:
        """Run a single scenario with a specific seed."""
        scenario = load_scenario_config(scenario_path)
        # Override seed
        scenario = ScenarioConfig(
            **{**scenario.__dict__, "seed": seed}
        )

        run_id = f"{scenario.name}_{seed}_{run_index}_{uuid.uuid4().hex[:8]}"
        run_dir = self.output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().isoformat()

        print(f"Running {scenario.name} with seed {seed} (run {run_index})...")

        # Prepare adapter
        if not self.adapter.prepare(scenario, run_dir):
            return RunRecord(
                run_id=run_id,
                scenario_name=scenario.name,
                seed=seed,
                commit_hash=self.commit_hash,
                timestamp=timestamp,
                success=False,
                bag_path=None,
                metrics={},
                duration_sec=0.0,
                error_message="Adapter preparation failed",
            )

        # Run scenario
        result: RunResult = self.adapter.run(scenario, run_dir, use_sim_time=True)

        # Compute metrics if successful
        metrics = {}
        if result.success and self.config.adapter == "lightweight":
            metrics = json.loads(result.metrics_path.read_text())
        elif result.success and result.bag_path:
            # Get goal pose from scenario
            goal_pose = None
            if scenario.goal_pose:
                goal_pose = (
                    scenario.goal_pose.get("x", 0.0),
                    scenario.goal_pose.get("y", 0.0),
                    scenario.goal_pose.get("yaw", 0.0),
                )

            if goal_pose:
                metric_config = MetricConfig()
                nav_metrics: NavigationMetrics = compute_all_navigation_metrics(
                    result.bag_path, goal_pose, metric_config
                )
                metrics = {
                    "goal_reached": nav_metrics.goal_reached,
                    "time_to_goal": nav_metrics.time_to_goal,
                    "path_length": nav_metrics.path_length,
                    "collision_count": nav_metrics.collision_count,
                    "min_obstacle_distance": nav_metrics.min_obstacle_distance,
                    "success": nav_metrics.success,
                }

        record = RunRecord(
            run_id=run_id,
            scenario_name=scenario.name,
            seed=seed,
            commit_hash=self.commit_hash,
            timestamp=timestamp,
            success=bool(result.success and metrics.get("success",result.success)),
            bag_path=str(result.bag_path) if result.bag_path else None,
            metrics=metrics,
            duration_sec=result.duration_sec,
            error_message=result.error_message,
        )

        # Save run record
        self._save_run_record(record, run_dir)

        return record

    def _save_run_record(self, record: RunRecord, run_dir: Path) -> None:
        """Save run record to JSON."""
        record_path = run_dir / "run_record.json"
        record_path.write_text(json.dumps(asdict(record), indent=2, default=str))

        # Also save metrics separately for easy access
        if record.metrics:
            metrics_path = run_dir / "metrics.json"
            metrics_path.write_text(json.dumps(record.metrics, indent=2))

    def run_suite(self) -> list[RunRecord]:
        """Run all scenarios in the suite."""
        all_records = []

        # Load all scenarios
        scenarios = []
        for scenario_path_str in self.config.scenarios:
            scenario_path = Path(scenario_path_str)
            if not scenario_path.exists():
                print(f"Warning: Scenario not found: {scenario_path}")
                continue
            scenarios.append(scenario_path)

        if not scenarios:
            print("No valid scenarios found")
            return []

        # Prepare tasks
        tasks = []
        for i, scenario_path in enumerate(scenarios):
            for seed in self.config.seeds:
                tasks.append((scenario_path, seed, i))

        # Run tasks
        if self.config.parallel and len(tasks) > 1 and self.config.adapter != "lightweight":
            with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
                futures = {
                    executor.submit(self.run_scenario, sp, seed, idx): (sp, seed, idx)
                    for sp, seed, idx in tasks
                }
                for future in as_completed(futures):
                    record = future.result()
                    all_records.append(record)
                    self.run_records.append(record)
                    print(f"Completed: {record.scenario_name} seed={record.seed} success={record.success}")
        else:
            for scenario_path, seed, idx in tasks:
                record = self.run_scenario(scenario_path, seed, idx)
                all_records.append(record)
                self.run_records.append(record)
                print(f"Completed: {record.scenario_name} seed={record.seed} success={record.success}")

        # Save suite summary
        self._save_suite_summary(all_records)

        # Compare to baseline if requested
        if self.config.compare_to_baseline:
            self._compare_to_baselines(all_records)

        self.adapter.cleanup()
        return all_records

    def _save_suite_summary(self, records: list[RunRecord]) -> None:
        """Save suite summary."""
        summary = {
            "suite_name": self.config.name,
            "commit_hash": self.commit_hash,
            "timestamp": datetime.now().isoformat(),
            "total_runs": len(records),
            "successful_runs": sum(1 for r in records if r.success),
            "failed_runs": sum(1 for r in records if not r.success),
            "scenarios": {},
        }

        for record in records:
            if record.scenario_name not in summary["scenarios"]:
                summary["scenarios"][record.scenario_name] = {
                    "runs": 0,
                    "successes": 0,
                    "seeds": [],
                }
            summary["scenarios"][record.scenario_name]["runs"] += 1
            if record.success:
                summary["scenarios"][record.scenario_name]["successes"] += 1
            summary["scenarios"][record.scenario_name]["seeds"].append(record.seed)

        summary_path = self.output_dir / f"suite_summary_{self.config.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        summary_path.write_text(json.dumps(summary, indent=2, default=str))
        print(f"Suite summary saved to {summary_path}")

    def _compare_to_baselines(self, records: list[RunMetrics]) -> None:
        """Compare results to baselines."""
        # Group by scenario
        by_scenario: dict[str, list[RunMetrics]] = {}
        for record in records:
            if not record.metrics:
                continue
            run_metrics = RunMetrics(
                scenario_name=record.scenario_name,
                seed=record.seed,
                metrics=record.metrics,
                success=record.success,
                duration_sec=record.duration_sec,
                commit_hash=record.commit_hash,
            )
            if record.scenario_name not in by_scenario:
                by_scenario[record.scenario_name] = []
            by_scenario[record.scenario_name].append(run_metrics)

        for scenario_name, runs in by_scenario.items():
            baseline_path = self.baseline_dir / f"{scenario_name}_baseline.json"
            if not baseline_path.exists():
                print(f"No baseline found for {scenario_name}, creating one...")
                baseline = compute_baseline(runs, DEFAULT_THRESHOLDS)
                save_baseline(baseline, baseline_path)
                print(f"Baseline created at {baseline_path}")
                continue

            baseline = load_baseline(baseline_path)
            report = compare_runs(baseline, runs)

            # Save comparison report
            report_path = self.output_dir / f"comparison_{scenario_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            report_data = {
                "scenario_name": report.scenario_name,
                "baseline_commit": report.baseline_commit,
                "candidate_commit": report.candidate_commit,
                "metric_results": {k: v.value for k, v in report.metric_results.items()},
                "metric_details": report.metric_details,
                "overall_regression": report.overall_regression,
                "n_baseline_runs": report.n_baseline_runs,
                "n_candidate_runs": report.n_candidate_runs,
            }
            report_path.write_text(json.dumps(report_data, indent=2, default=str))
            print(f"Comparison report saved to {report_path}")

            if report.overall_regression:
                print(f"⚠️  REGRESSION DETECTED in {scenario_name}")
                for metric, result in report.metric_results.items():
                    if result == "regressed":
                        detail = report.metric_details[metric]
                        change = detail.get("relative_change_pct")
                        label = "n/a" if change is None else f"{change:.1f}%"
                        print(f"  - {metric}: {label} change")
            else:
                print(f"✓ No regression in {scenario_name}")


def run_suite_from_yaml(suite_path: Path) -> list[RunRecord]:
    """Run a suite from a YAML configuration file."""
    with open(suite_path) as f:
        config_data = yaml.safe_load(f)

    config = SuiteConfig(**config_data)
    runner = SuiteRunner(config)
    return runner.run_suite()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", type=Path)
    records = run_suite_from_yaml(parser.parse_args().suite)
    if not records or any(not r.success for r in records):
        raise SystemExit(1)
