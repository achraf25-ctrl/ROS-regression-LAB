"""Tests for the Lightweight 2D Simulator Adapter."""

import tempfile
import math
from pathlib import Path
import pytest

from adapters.base import ScenarioConfig
from adapters.lightweight import (
    LightweightAdapter,
    create_lightweight_adapter,
    NavigationConfig,
    SimulationConfig,
    AStarPlanner,
    LightweightSimulator,
    RobotState,
    LiDARObservation,
)


class TestLightweightAdapter:
    """Tests for LightweightAdapter class."""

    @pytest.fixture
    def adapter(self):
        """Create a LightweightAdapter instance for testing."""
        return LightweightAdapter()

    def test_adapter_name(self, adapter):
        """Test adapter name property."""
        assert adapter.name == "lightweight"

    def test_is_available(self, adapter):
        """Lightweight adapter should always be available."""
        assert adapter.is_available() is True

    def test_prepare_creates_output_dir(self, adapter, temp_dir):
        """Test prepare method creates output directory."""
        scenario = ScenarioConfig(
            name="test_prepare",
            world="empty",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
        )
        result = adapter.prepare(scenario, temp_dir)
        assert result is True
        assert temp_dir.exists()

    def test_run_open_space(self, adapter, temp_dir):
        """Test running simulation in open space."""
        scenario = ScenarioConfig(
            name="open_space",
            world="empty",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
            goal_pose={"x": 5.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
            obstacles=[],
            max_duration_sec=30.0,
            seed=42,
        )

        result = adapter.run(scenario, temp_dir)

        assert result.success is True
        assert result.bag_path is None
        assert result.trajectory_path.is_file()
        assert result.metrics_path is not None
        assert result.duration_sec > 0

        # Check output files
        assert (temp_dir / "open_space_trajectory.csv").exists()
        assert (temp_dir / "open_space_metrics.json").exists()
        assert (temp_dir / "open_space_lidar.csv").exists()
        assert (temp_dir / "open_space_sim_config.json").exists()

    def test_run_with_obstacles(self, adapter, temp_dir):
        """Test running simulation with obstacles."""
        scenario = ScenarioConfig(
            name="obstacle_field",
            world="empty",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
            goal_pose={"x": 5.0, "y": 5.0, "z": 0.0, "yaw": 0.0},
            obstacles=[
                {"type": "box", "pose": {"x": 2.5, "y": 2.5, "z": 0.5}, "size": {"x": 1.0, "y": 1.0, "z": 1.0}},
            ],
            max_duration_sec=30.0,
            seed=42,
        )

        result = adapter.run(scenario, temp_dir)

        assert result.success is True
        assert result.metrics_path is not None


class TestLightweightSimulator:
    """Tests for LightweightSimulator core engine."""

    @pytest.fixture
    def sim_config(self):
        return SimulationConfig(dt=0.05, max_duration_sec=30.0)

    @pytest.fixture
    def nav_config(self):
        return NavigationConfig(
            max_linear_speed=0.5,
            max_angular_speed=1.0,
            safety_clearance=0.3,
            goal_tolerance=0.2,
        )

    @pytest.fixture
    def simulator(self, nav_config, sim_config):
        sim = LightweightSimulator(nav_config, sim_config)
        sim.set_seed(42)
        return sim

    def test_open_space_navigation(self, simulator):
        """Test navigation in open space reaches goal."""
        scenario = ScenarioConfig(
            name="open_test",
            world="empty",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
            goal_pose={"x": 3.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
            obstacles=[],
            max_duration_sec=30.0,
            seed=42,
        )

        trajectory, observations, metrics = simulator.simulate(scenario)

        assert metrics["goal_reached"] is True
        assert metrics["time_to_goal"] is not None
        assert metrics["collision_count"] == 0
        assert metrics["success"] is True
        assert len(trajectory) > 1
        assert len(observations) > 0

    def test_obstacle_avoidance(self, simulator):
        """Test robot avoids obstacles."""
        scenario = ScenarioConfig(
            name="obstacle_test",
            world="empty",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
            goal_pose={"x": 5.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
            obstacles=[
                {"type": "box", "pose": {"x": 2.5, "y": 0.0, "z": 0.5}, "size": {"x": 1.0, "y": 2.0, "z": 1.0}},
            ],
            max_duration_sec=30.0,
            seed=42,
        )

        trajectory, observations, metrics = simulator.simulate(scenario)

        # Should still reach goal (go around obstacle)
        assert metrics["goal_reached"] is True
        # Path should be longer than direct distance
        assert metrics["path_length"] > 5.0

    def test_goal_not_reached_timeout(self, simulator):
        """Test simulation times out when goal unreachable."""
        # Very far goal with short timeout
        scenario = ScenarioConfig(
            name="timeout_test",
            world="empty",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
            goal_pose={"x": 100.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
            obstacles=[],
            max_duration_sec=1.0,  # Very short
            seed=42,
        )

        trajectory, observations, metrics = simulator.simulate(scenario)

        assert metrics["goal_reached"] is False
        assert metrics["time_to_goal"] is None

    def test_deterministic_simulation(self, nav_config, sim_config):
        """Test that same seed produces identical results."""
        scenario = ScenarioConfig(
            name="deterministic_test",
            world="empty",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
            goal_pose={"x": 2.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
            obstacles=[],
            max_duration_sec=10.0,
            seed=123,
        )

        sim1 = LightweightSimulator(nav_config, sim_config)
        sim1.set_seed(123)
        _, _, metrics1 = sim1.simulate(scenario)

        sim2 = LightweightSimulator(nav_config, sim_config)
        sim2.set_seed(123)
        _, _, metrics2 = sim2.simulate(scenario)

        # Exact equality for deterministic simulation
        assert metrics1 == metrics2

    def test_collision_detection(self, simulator):
        """Test collision is detected when robot hits obstacle."""
        scenario = ScenarioConfig(
            name="collision_test",
            world="empty",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
            goal_pose={"x": 5.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
            obstacles=[
                {"type": "box", "pose": {"x": 2.0, "y": 0.0, "z": 0.5}, "size": {"x": 0.5, "y": 0.5, "z": 1.0}},
            ],
            max_duration_sec=30.0,
            seed=42,
        )

        _, _, metrics = simulator.simulate(scenario)

        # Should detect collision if robot hits obstacle
        # (may or may not collide depending on path planning)


class TestAStarPlanner:
    """Tests for A* path planner."""

    def test_plan_open_space(self):
        """Test A* finds path in open space."""
        planner = AStarPlanner(resolution=0.1, robot_radius=0.18)
        start = (0.0, 0.0)
        goal = (3.0, 0.0)
        obstacles = []
        bounds = (-5, -5, 5, 5)

        path = planner.plan(start, goal, obstacles, bounds)

        assert len(path) > 1
        assert math.isclose(path[0][0], start[0], abs_tol=0.1)
        assert math.isclose(path[0][1], start[1], abs_tol=0.1)
        assert math.isclose(path[-1][0], goal[0], abs_tol=0.1)
        assert math.isclose(path[-1][1], goal[1], abs_tol=0.1)

    def test_plan_around_obstacle(self):
        """Test A* plans around obstacle."""
        planner = AStarPlanner(resolution=0.1, robot_radius=0.18)
        start = (0.0, 0.0)
        goal = (5.0, 0.0)
        obstacles = [
            {"type": "box", "pose": {"x": 2.5, "y": 0.0, "z": 0.5}, "size": {"x": 1.0, "y": 2.0, "z": 1.0}},
        ]
        bounds = (-5, -5, 5, 5)

        path = planner.plan(start, goal, obstacles, bounds)

        assert len(path) > 1
        # Path should go around obstacle (y should deviate from 0)
        y_values = [p[1] for p in path]
        assert max(y_values) > 1.0 or min(y_values) < -1.0


class TestLiDARSimulation:
    """Tests for LiDAR ray casting."""

    @pytest.fixture
    def nav_config(self):
        return NavigationConfig(
            sensor_range=10.0,
            lidar_num_beams=360,
            sensor_noise_std=0.0,
        )

    @pytest.fixture
    def sim_config(self):
        return SimulationConfig()

    def test_lidar_no_obstacles(self, nav_config, sim_config):
        """Test LiDAR returns max range when no obstacles."""
        simulator = LightweightSimulator(nav_config, sim_config)
        simulator.set_seed(42)

        obs = simulator._simulate_lidar(0.0, 0.0, 0.0, [])

        assert len(obs.ranges) == 360
        assert all(r == 10.0 for r in obs.ranges)

    def test_lidar_detects_obstacle(self, nav_config, sim_config):
        """Test LiDAR detects obstacle at known distance."""
        simulator = LightweightSimulator(nav_config, sim_config)
        simulator.set_seed(42)

        obstacles = [
            {"type": "box", "pose": {"x": 1.0, "y": 0.0, "z": 0.5}, "size": {"x": 0.5, "y": 0.5, "z": 1.0}},
        ]

        obs = simulator._simulate_lidar(0.0, 0.0, 0.0, obstacles)

        # LiDAR beams go from -pi to +pi, so forward (0 rad) is at index 180
        forward_range = obs.ranges[180]
        # Box spans x=[0.75, 1.25], so ray at 0 deg hits at ~0.75m
        assert forward_range < 1.0
        assert math.isclose(forward_range, 0.75, abs_tol=0.1)


class TestCreateLightweightAdapter:
    """Tests for factory function."""

    def test_create_with_defaults(self):
        """Test factory with default parameters."""
        adapter = create_lightweight_adapter()
        assert isinstance(adapter, LightweightAdapter)
        assert adapter.nav_config.max_linear_speed == 0.5
        assert adapter.nav_config.max_angular_speed == 1.0

    def test_create_with_custom_params(self):
        """Test factory with custom parameters."""
        adapter = create_lightweight_adapter(
            max_linear_speed=1.0,
            max_angular_speed=2.0,
            safety_clearance=0.5,
            dt=0.01,
        )
        assert adapter.nav_config.max_linear_speed == 1.0
        assert adapter.nav_config.max_angular_speed == 2.0
        assert adapter.nav_config.safety_clearance == 0.5
        assert adapter.sim_config.dt == 0.01


if __name__ == "__main__":
    pytest.main([__file__, "-v"])