"""Tests for the orchestrator module."""

from unittest.mock import Mock, patch

import pytest

from adapters.base import RunResult, ScenarioConfig, SimulatorAdapter
from orchestrator.runner import (
    RunRecord,
    SuiteConfig,
    SuiteRunner,
    create_adapter,
    get_git_commit_hash,
    run_suite_from_yaml,
)


# Mark integration tests
pytestmark = pytest.mark.integration


class TestSuiteConfig:
    """Tests for SuiteConfig dataclass."""

    def test_default_config(self):
        """Test default suite config."""
        config = SuiteConfig(
            name="test_suite",
            scenarios=["scenario1.yaml", "scenario2.yaml"],
        )
        assert config.name == "test_suite"
        assert config.scenarios == ["scenario1.yaml", "scenario2.yaml"]
        assert config.seeds == [42, 123, 456, 789, 999, 111, 222, 333, 444, 555]
        assert config.adapter == "gazebo"
        assert config.parallel is False
        assert config.max_workers == 2
        assert config.output_dir == "results"
        assert config.record_bags is True
        assert config.replay_bags is False
        assert config.compare_to_baseline is False
        assert config.baseline_dir == "baselines"

    def test_custom_config(self):
        """Test custom suite config."""
        config = SuiteConfig(
            name="custom_suite",
            scenarios=["scenario.yaml"],
            seeds=[1, 2, 3],
            adapter="gazebo",
            parallel=True,
            max_workers=4,
            output_dir="/custom/output",
            record_bags=False,
            replay_bags=True,
            compare_to_baseline=True,
            baseline_dir="/custom/baselines",
        )
        assert config.seeds == [1, 2, 3]
        assert config.parallel is True
        assert config.max_workers == 4
        assert config.output_dir == "/custom/output"
        assert config.record_bags is False
        assert config.replay_bags is True
        assert config.compare_to_baseline is True


class TestRunRecord:
    """Tests for RunRecord dataclass."""

    def test_create_run_record(self):
        """Test creating a run record."""
        record = RunRecord(
            run_id="test_42_0_abc123",
            scenario_name="test_scenario",
            seed=42,
            commit_hash="abc123",
            timestamp="2024-01-01T00:00:00",
            success=True,
            bag_path="/tmp/test.bag",
            metrics={"time_to_goal": 10.0},
            duration_sec=10.0,
        )
        assert record.run_id == "test_42_0_abc123"
        assert record.scenario_name == "test_scenario"
        assert record.seed == 42
        assert record.success is True
        assert record.bag_path == "/tmp/test.bag"
        assert record.metrics["time_to_goal"] == 10.0


class TestGetGitCommitHash:
    """Tests for get_git_commit_hash function."""

    def test_get_git_commit_hash_success(self, mock_subprocess_run):
        """Test getting git commit hash."""
        mock_subprocess_run.return_value = Mock(
            returncode=0,
            stdout="abc123def456\n",
            stderr="",
        )

        result = get_git_commit_hash()

        assert result == "abc123de"

    def test_get_git_commit_hash_failure(self, mock_subprocess_run):
        """Test getting git commit hash when git fails."""
        mock_subprocess_run.return_value = Mock(
            returncode=1,
            stdout="",
            stderr="fatal: not a git repo",
        )

        result = get_git_commit_hash()

        assert result == "unknown"

    def test_get_git_commit_hash_exception(self, mock_subprocess_run):
        """Test getting git commit hash when exception occurs."""
        mock_subprocess_run.side_effect = FileNotFoundError()

        result = get_git_commit_hash()

        assert result == "unknown"


class TestCreateAdapter:
    """Tests for create_adapter factory function."""

    def test_create_gazebo_adapter(self):
        """Test creating Gazebo adapter."""
        adapter = create_adapter("gazebo", ros_distro="humble")
        assert adapter.name == "gazebo"

    def test_create_unknown_adapter(self):
        """Test creating unknown adapter raises error."""
        with pytest.raises(ValueError, match="Unknown adapter: unknown"):
            create_adapter("unknown")


class MockAdapter(SimulatorAdapter):
    """Mock adapter for testing."""

    name = "mock"

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.prepare_called = False
        self.run_called = False
        self.cleanup_called = False

    def prepare(self, scenario, output_dir):
        self.prepare_called = True
        return True

    def run(self, scenario, output_dir, use_sim_time=True):
        self.run_called = True
        # Return a bag path that won't be used (metrics are mocked in tests)
        bag_path = output_dir / "test.bag"
        return RunResult(
            success=True,
            bag_path=bag_path,
            metrics_path=output_dir / "test_metrics.json",
            duration_sec=10.0,
            seed=scenario.seed,
        )

    def cleanup(self):
        self.cleanup_called = True

    def is_available(self):
        return True


class TestSuiteRunner:
    """Tests for SuiteRunner class."""

    @pytest.fixture
    def mock_adapter(self):
        """Create a mock adapter."""
        return MockAdapter()

    @pytest.fixture
    def runner(self, temp_dir, mock_adapter, scenario_file):
        """Create a SuiteRunner with mock adapter."""
        config = SuiteConfig(
            name="test_suite",
            scenarios=[str(scenario_file)],
            seeds=[42, 123],
            output_dir=str(temp_dir),
            baseline_dir=str(temp_dir / "baselines"),
        )

        with patch("orchestrator.runner.create_adapter", return_value=mock_adapter):
            runner = SuiteRunner(config)
            runner.adapter = mock_adapter
            return runner

    @pytest.fixture
    def scenario_file(self, temp_dir):
        """Create a test scenario file."""
        from adapters.base import save_scenario_config
        scenario = ScenarioConfig(
            name="test_scenario",
            world="empty_world",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.01, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            goal_pose={"x": 5.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        )
        scenario_path = temp_dir / "scenario1.yaml"
        save_scenario_config(scenario, scenario_path)
        return scenario_path

    def test_run_scenario_success(self, runner, scenario_file, temp_dir):
        """Test running a successful scenario."""
        # Mock compute_all_navigation_metrics to avoid needing a real bag
        with patch("orchestrator.runner.compute_all_navigation_metrics") as mock_compute:
            from metrics.navigation import NavigationMetrics
            mock_compute.return_value = NavigationMetrics(
                goal_reached=True,
                time_to_goal=10.0,
                path_length=5.0,
                collision_count=0,
                min_obstacle_distance=1.0,
                success=True,
            )
            record = runner.run_scenario(scenario_file, 42, 0)

        assert record.success is True
        assert record.scenario_name == "test_scenario"
        assert record.seed == 42
        assert record.bag_path is not None
        assert runner.adapter.prepare_called
        assert runner.adapter.run_called

    def test_run_scenario_prepare_fails(self, runner, scenario_file, temp_dir):
        """Test running scenario when prepare fails."""
        runner.adapter.prepare = Mock(return_value=False)

        record = runner.run_scenario(scenario_file, 42, 0)

        assert record.success is False
        assert record.error_message == "Adapter preparation failed"
        assert not runner.adapter.run_called

    def test_run_scenario_with_metrics(self, runner, scenario_file, temp_dir):
        """Test running scenario computes metrics."""
        # Mock compute_all_navigation_metrics
        with patch("orchestrator.runner.compute_all_navigation_metrics") as mock_compute:
            from metrics.navigation import NavigationMetrics
            mock_compute.return_value = NavigationMetrics(
                goal_reached=True,
                time_to_goal=10.0,
                path_length=5.0,
                collision_count=0,
                min_obstacle_distance=1.0,
                success=True,
            )

            record = runner.run_scenario(scenario_file, 42, 0)

        assert record.success is True
        assert "goal_reached" in record.metrics
        assert "time_to_goal" in record.metrics
        assert record.metrics["goal_reached"] is True
        assert record.metrics["time_to_goal"] == 10.0

    def test_save_run_record(self, runner, temp_dir):
        """Test saving run record."""
        record = RunRecord(
            run_id="test_42_0_abc123",
            scenario_name="test_scenario",
            seed=42,
            commit_hash="abc123",
            timestamp="2024-01-01T00:00:00",
            success=True,
            bag_path="/tmp/test.bag",
            metrics={"time_to_goal": 10.0},
            duration_sec=10.0,
        )

        run_dir = temp_dir / "test_run"
        run_dir.mkdir()

        runner._save_run_record(record, run_dir)

        record_file = run_dir / "run_record.json"
        metrics_file = run_dir / "metrics.json"

        assert record_file.exists()
        assert metrics_file.exists()

        import json
        with open(record_file) as f:
            saved = json.load(f)
        assert saved["run_id"] == record.run_id
        assert saved["scenario_name"] == record.scenario_name

    def test_run_suite(self, runner, scenario_file):
        """Test running a full suite."""
        with patch("orchestrator.runner.compute_all_navigation_metrics") as mock_compute:
            from metrics.navigation import NavigationMetrics
            mock_compute.return_value = NavigationMetrics(
                goal_reached=True,
                time_to_goal=10.0,
                path_length=5.0,
                collision_count=0,
                min_obstacle_distance=1.0,
                success=True,
            )

            records = runner.run_suite()

        assert len(records) == 2  # 2 seeds
        assert all(r.success for r in records)
        assert runner.adapter.cleanup_called

    def test_run_suite_no_scenarios(self, temp_dir):
        """Test running suite with no valid scenarios."""
        config = SuiteConfig(
            name="empty_suite",
            scenarios=["nonexistent.yaml"],
            seeds=[42],
            output_dir=str(temp_dir),
        )

        with patch("orchestrator.runner.create_adapter", return_value=MockAdapter()):
            runner = SuiteRunner(config)
            records = runner.run_suite()

        assert records == []


class TestRunSuiteFromYaml:
    """Tests for run_suite_from_yaml function."""

    def test_run_suite_from_yaml(self, temp_dir):
        """Test running suite from YAML config."""
        from adapters.base import save_scenario_config

        # Create scenario
        scenario = ScenarioConfig(
            name="yaml_scenario",
            world="empty_world",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.01, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            goal_pose={"x": 5.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        )
        scenario_path = temp_dir / "yaml_scenario.yaml"
        save_scenario_config(scenario, scenario_path)

        # Create suite config
        suite_config = {
            "name": "yaml_suite",
            "scenarios": [str(scenario_path)],
            "seeds": [42],
            "output_dir": str(temp_dir / "results"),
            "baseline_dir": str(temp_dir / "baselines"),
        }
        suite_path = temp_dir / "suite.yaml"
        import yaml
        with open(suite_path, "w") as f:
            yaml.dump(suite_config, f)

        with patch("orchestrator.runner.create_adapter") as mock_create:
            mock_adapter = MockAdapter()
            mock_create.return_value = mock_adapter

            with patch("orchestrator.runner.compute_all_navigation_metrics") as mock_compute:
                from metrics.navigation import NavigationMetrics
                mock_compute.return_value = NavigationMetrics(
                    goal_reached=True,
                    time_to_goal=10.0,
                    path_length=5.0,
                    collision_count=0,
                    min_obstacle_distance=1.0,
                    success=True,
                )

                records = run_suite_from_yaml(suite_path)

        assert len(records) == 1
        assert records[0].scenario_name == "yaml_scenario"
