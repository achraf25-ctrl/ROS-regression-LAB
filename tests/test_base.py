"""Tests for the base adapter module."""

from pathlib import Path

import pytest

from adapters.base import RunResult, ScenarioConfig, load_scenario_config, save_scenario_config


class TestScenarioConfig:
    """Tests for ScenarioConfig dataclass."""

    def test_create_minimal_config(self):
        """Test creating a minimal scenario config."""
        config = ScenarioConfig(
            name="test",
            world="empty",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.01, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        )
        assert config.name == "test"
        assert config.world == "empty"
        assert config.robot_model == "turtlebot3_burger"
        assert config.obstacles == []
        assert config.extra_params == {}
        assert config.max_duration_sec == 300.0
        assert config.seed == 42

    def test_create_full_config(self):
        """Test creating a full scenario config with all fields."""
        config = ScenarioConfig(
            name="test",
            world="empty",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.01, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            goal_pose={"x": 5.0, "y": 5.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 1.57},
            obstacles=[{"type": "box", "pose": {"x": 2.0, "y": 0.0, "z": 0.5}, "size": {"x": 1.0, "y": 1.0, "z": 1.0}}],
            max_duration_sec=120.0,
            seed=123,
            extra_params={"custom": "value"},
        )
        assert config.goal_pose is not None
        assert config.goal_pose["x"] == 5.0
        assert len(config.obstacles) == 1
        assert config.max_duration_sec == 120.0
        assert config.seed == 123
        assert config.extra_params["custom"] == "value"


class TestRunResult:
    """Tests for RunResult dataclass."""

    def test_create_successful_result(self):
        """Test creating a successful run result."""
        result = RunResult(
            success=True,
            bag_path=Path("/tmp/test.bag"),
            metrics_path=Path("/tmp/test_metrics.json"),
            duration_sec=30.0,
            seed=42,
        )
        assert result.success is True
        assert result.bag_path == Path("/tmp/test.bag")
        assert result.metrics_path == Path("/tmp/test_metrics.json")
        assert result.error_message is None
        assert result.duration_sec == 30.0

    def test_create_failed_result(self):
        """Test creating a failed run result."""
        result = RunResult(
            success=False,
            bag_path=None,
            metrics_path=None,
            error_message="Simulation timeout",
            duration_sec=300.0,
            seed=42,
        )
        assert result.success is False
        assert result.bag_path is None
        assert result.error_message == "Simulation timeout"


class TestScenarioConfigIO:
    """Tests for scenario config YAML I/O."""

    def test_save_and_load_config(self, temp_dir):
        """Test saving and loading a scenario config."""
        config = ScenarioConfig(
            name="test_scenario",
            world="test_world",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 1.0, "y": 2.0, "z": 0.01, "roll": 0.0, "pitch": 0.0, "yaw": 0.785},
            goal_pose={"x": 5.0, "y": 5.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            obstacles=[{"type": "box", "pose": {"x": 2.0, "y": 0.0, "z": 0.5}, "size": {"x": 1.0, "y": 1.0, "z": 1.0}}],
            max_duration_sec=120.0,
            seed=42,
        )

        config_path = temp_dir / "test_scenario.yaml"
        save_scenario_config(config, config_path)

        assert config_path.exists()

        loaded_config = load_scenario_config(config_path)

        assert loaded_config.name == config.name
        assert loaded_config.world == config.world
        assert loaded_config.robot_model == config.robot_model
        assert loaded_config.initial_pose == config.initial_pose
        assert loaded_config.goal_pose == config.goal_pose
        assert loaded_config.obstacles == config.obstacles
        assert loaded_config.max_duration_sec == config.max_duration_sec
        assert loaded_config.seed == config.seed

    def test_load_config_missing_file(self):
        """Test loading a non-existent config file."""
        with pytest.raises(FileNotFoundError):
            load_scenario_config(Path("/nonexistent/path.yaml"))
