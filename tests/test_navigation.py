"""Tests for the navigation metrics module."""

from pathlib import Path
from unittest.mock import patch

import pytest

from metrics.navigation import (
    MetricConfig,
    NavigationMetrics,
    compute_all_navigation_metrics,
    compute_collision_count,
    compute_goal_reached,
    compute_min_obstacle_distance,
    compute_path_length,
    compute_time_to_goal,
    create_synthetic_odom_messages,
    create_synthetic_scan_messages,
)

# Unit tests - no ROS/Gazebo required
pytestmark = pytest.mark.unit


class TestMetricConfig:
    """Tests for MetricConfig dataclass."""

    def test_default_config(self):
        """Test default metric config."""
        config = MetricConfig()
        assert config.goal_tolerance == 0.5
        assert config.collision_distance == 0.3
        assert config.goal_topic == "/goal_pose"
        assert config.odom_topic == "/odom"
        assert config.scan_topic == "/scan"
        assert config.cmd_vel_topic == "/cmd_vel"

    def test_custom_config(self):
        """Test custom metric config."""
        config = MetricConfig(
            goal_tolerance=0.3,
            collision_distance=0.2,
            goal_topic="/custom_goal",
            odom_topic="/custom_odom",
            scan_topic="/custom_scan",
            cmd_vel_topic="/custom_cmd_vel",
        )
        assert config.goal_tolerance == 0.3
        assert config.collision_distance == 0.2
        assert config.goal_topic == "/custom_goal"


class TestNavigationMetrics:
    """Tests for NavigationMetrics dataclass."""

    def test_create_metrics(self):
        """Test creating navigation metrics."""
        metrics = NavigationMetrics(
            goal_reached=True,
            time_to_goal=25.5,
            path_length=5.2,
            collision_count=0,
            min_obstacle_distance=0.8,
            success=True,
        )
        assert metrics.goal_reached is True
        assert metrics.time_to_goal == 25.5
        assert metrics.path_length == 5.2
        assert metrics.collision_count == 0
        assert metrics.min_obstacle_distance == 0.8
        assert metrics.success is True


class TestComputeGoalReached:
    """Tests for compute_goal_reached function."""

    def test_goal_reached(self, synthetic_odom_data):
        """Test goal reached detection."""
        positions, timestamps = synthetic_odom_data
        # Goal at (5, 0) with tolerance 0.5 - last position is (5, 0)
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch("metrics.navigation.iterate_messages", return_value=messages):
            result = compute_goal_reached(Path("/fake.bag"), (5.0, 0.0, 0.0))

        assert result is True

    def test_goal_not_reached(self, synthetic_odom_data):
        """Test goal not reached."""
        positions, timestamps = synthetic_odom_data
        # Goal at (10, 0) - robot only goes to (5, 0)
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch("metrics.navigation.iterate_messages", return_value=messages):
            result = compute_goal_reached(Path("/fake.bag"), (10.0, 0.0, 0.0))

        assert result is False

    def test_goal_reached_with_yaw_tolerance(self):
        """Test goal reached with yaw consideration."""
        positions = [(0.0, 0.0), (4.9, 0.1)]  # Close to goal
        timestamps = [0, 1000000000]
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch("metrics.navigation.iterate_messages", return_value=messages):
            config = MetricConfig(goal_tolerance=0.5)
            result = compute_goal_reached(Path("/fake.bag"), (5.0, 0.0, 0.0), config)

        assert result is True


class TestComputeTimeToGoal:
    """Tests for compute_time_to_goal function."""

    def test_time_to_goal(self, synthetic_odom_data):
        """Test time to goal computation."""
        positions, timestamps = synthetic_odom_data
        # Positions go from 0 to 5 over 5 seconds
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch("metrics.navigation.iterate_messages", return_value=messages):
            result = compute_time_to_goal(Path("/fake.bag"), (5.0, 0.0, 0.0))

        # Should be 5 seconds (index 5 at timestamp 5e9, start at 0)
        assert result == pytest.approx(5.0, rel=0.1)

    def test_time_to_goal_not_reached(self):
        """Test time to goal when goal not reached."""
        positions = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
        timestamps = [0, 1000000000, 2000000000]
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch("metrics.navigation.iterate_messages", return_value=messages):
            result = compute_time_to_goal(Path("/fake.bag"), (5.0, 0.0, 0.0))

        assert result is None


class TestComputePathLength:
    """Tests for compute_path_length function."""

    def test_path_length_straight_line(self):
        """Test path length for straight line movement."""
        positions = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (5.0, 0.0)]
        timestamps = [i * 1000000000 for i in range(len(positions))]
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch("metrics.navigation.iterate_messages", return_value=messages):
            result = compute_path_length(Path("/fake.bag"))

        # Should be 5.0 meters (5 segments of 1m each)
        assert result == pytest.approx(5.0, rel=0.01)

    def test_path_length_diagonal(self):
        """Test path length for diagonal movement."""
        positions = [(0.0, 0.0), (3.0, 4.0)]  # 3-4-5 triangle
        timestamps = [0, 1000000000]
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch("metrics.navigation.iterate_messages", return_value=messages):
            result = compute_path_length(Path("/fake.bag"))

        # Should be 5.0 meters
        assert result == pytest.approx(5.0, rel=0.01)

    def test_path_length_empty(self):
        """Test path length with no messages."""
        with patch("metrics.navigation.iterate_messages", return_value=[]):
            result = compute_path_length(Path("/fake.bag"))

        assert result == 0.0


class TestComputeCollisionCount:
    """Tests for compute_collision_count function."""

    def test_no_collisions(self, synthetic_scan_data):
        """Test collision count with no collisions."""
        ranges_list, timestamps = synthetic_scan_data
        # All ranges are 10.0 (no obstacles)
        ranges_list = [[10.0] * 360 for _ in range(5)]
        messages = create_synthetic_scan_messages(ranges_list, timestamps)

        with patch("metrics.navigation.iterate_messages", return_value=messages):
            config = MetricConfig(collision_distance=0.3)
            result = compute_collision_count(Path("/fake.bag"), config)

        assert result == 0

    def test_single_collision(self, synthetic_scan_data):
        """Test collision count with one collision."""
        ranges_list, timestamps = synthetic_scan_data
        # One scan has a range of 0.1 (collision)
        ranges_list[2] = [0.1] + [10.0] * 359
        messages = create_synthetic_scan_messages(ranges_list, timestamps)

        with patch("metrics.navigation.iterate_messages", return_value=messages):
            config = MetricConfig(collision_distance=0.3)
            result = compute_collision_count(Path("/fake.bag"), config)

        assert result == 1

    def test_multiple_collisions_separated(self, synthetic_scan_data):
        """Test collision count with multiple separated collisions."""
        ranges_list, timestamps = synthetic_scan_data
        # Two separate collision events
        ranges_list[1] = [0.1] + [10.0] * 359
        ranges_list[3] = [0.1] + [10.0] * 359
        messages = create_synthetic_scan_messages(ranges_list, timestamps)

        with patch("metrics.navigation.iterate_messages", return_value=messages):
            config = MetricConfig(collision_distance=0.3)
            result = compute_collision_count(Path("/fake.bag"), config)

        assert result == 2

    def test_consecutive_collisions_counted_as_one(self, synthetic_scan_data):
        """Test consecutive collisions counted as one event."""
        ranges_list, timestamps = synthetic_scan_data
        # Three consecutive scans with collision
        ranges_list[1] = [0.1] + [10.0] * 359
        ranges_list[2] = [0.1] + [10.0] * 359
        ranges_list[3] = [0.1] + [10.0] * 359
        messages = create_synthetic_scan_messages(ranges_list, timestamps)

        with patch("metrics.navigation.iterate_messages", return_value=messages):
            config = MetricConfig(collision_distance=0.3)
            result = compute_collision_count(Path("/fake.bag"), config)

        # Should count as 1 collision event (transition from non-collision to collision)
        assert result == 1


class TestComputeMinObstacleDistance:
    """Tests for compute_min_obstacle_distance function."""

    def test_min_obstacle_distance(self, synthetic_scan_data):
        """Test minimum obstacle distance."""
        ranges_list, timestamps = synthetic_scan_data
        # Set some close obstacles
        ranges_list[0] = [0.5] + [10.0] * 359
        ranges_list[1] = [2.0] + [10.0] * 359
        ranges_list[2] = [0.3] + [10.0] * 359
        messages = create_synthetic_scan_messages(ranges_list, timestamps)

        with patch("metrics.navigation.iterate_messages", return_value=messages):
            result = compute_min_obstacle_distance(Path("/fake.bag"))

        assert result == pytest.approx(0.3, rel=0.01)

    def test_min_obstacle_distance_no_scans(self):
        """Test minimum obstacle distance with no scan data."""
        with patch("metrics.navigation.iterate_messages", return_value=[]):
            result = compute_min_obstacle_distance(Path("/fake.bag"))

        assert result == float('inf')

    def test_min_obstacle_distance_invalid_ranges(self, synthetic_scan_data):
        """Test minimum obstacle distance with invalid ranges (inf, nan)."""
        ranges_list, timestamps = synthetic_scan_data
        # Include inf and nan values
        ranges_list[0] = [float('inf'), float('nan'), 0.5, 10.0] + [10.0] * 356
        messages = create_synthetic_scan_messages(ranges_list, timestamps)

        with patch("metrics.navigation.iterate_messages", return_value=messages):
            result = compute_min_obstacle_distance(Path("/fake.bag"))

        assert result == pytest.approx(0.5, rel=0.01)


class TestComputeAllNavigationMetrics:
    """Tests for compute_all_navigation_metrics function."""

    def test_all_metrics_success(self, synthetic_odom_data, synthetic_scan_data):
        """Test computing all metrics for a successful run."""
        positions, timestamps = synthetic_odom_data
        odom_messages = create_synthetic_odom_messages(positions, timestamps)

        ranges_list, timestamps = synthetic_scan_data
        ranges_list = [[10.0] * 360 for _ in range(5)]
        scan_messages = create_synthetic_scan_messages(ranges_list, timestamps)

        all_messages = odom_messages + scan_messages

        with patch("metrics.navigation.iterate_messages") as mock_iterate:
            # Return different messages based on topic
            def side_effect(bag_path, topics=None):
                if topics and "/odom" in topics:
                    return odom_messages
                elif topics and "/scan" in topics:
                    return scan_messages
                return all_messages
            mock_iterate.side_effect = side_effect

            result = compute_all_navigation_metrics(
                Path("/fake.bag"),
                (5.0, 0.0, 0.0),
            )

        assert result.goal_reached is True
        assert result.time_to_goal is not None
        assert result.path_length > 0
        assert result.collision_count == 0
        assert result.min_obstacle_distance == 10.0
        assert result.success is True

    def test_all_metrics_failure_collision(self, synthetic_odom_data):
        """Test computing all metrics with collision."""
        positions, timestamps = synthetic_odom_data
        odom_messages = create_synthetic_odom_messages(positions, timestamps)

        ranges_list = [[0.1] + [10.0] * 359 for _ in range(5)]
        scan_messages = create_synthetic_scan_messages(ranges_list, timestamps)

        with patch("metrics.navigation.iterate_messages") as mock_iterate:
            def side_effect(bag_path, topics=None):
                if topics and "/odom" in topics:
                    return odom_messages
                elif topics and "/scan" in topics:
                    return scan_messages
                return odom_messages + scan_messages
            mock_iterate.side_effect = side_effect

            result = compute_all_navigation_metrics(
                Path("/fake.bag"),
                (5.0, 0.0, 0.0),
            )

        assert result.goal_reached is True
        assert result.collision_count > 0
        assert result.success is False  # Failed due to collision


class TestSyntheticDataGenerators:
    """Tests for synthetic data generator functions."""

    def test_create_synthetic_odom_messages(self):
        """Test creating synthetic odometry messages."""
        positions = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
        timestamps = [0, 1000000000, 2000000000]
        messages = create_synthetic_odom_messages(positions, timestamps)

        assert len(messages) == 3
        for msg in messages:
            assert msg[0] == "/odom"
            # msg[1] is MockOdometry with .pose = MockPoseWithCovariance
            # MockPoseWithCovariance has .pose = MockPose with .position
            assert hasattr(msg[1], "pose")
            assert hasattr(msg[1].pose, "pose")
            assert hasattr(msg[1].pose.pose, "position")

    def test_create_synthetic_scan_messages(self):
        """Test creating synthetic scan messages."""
        ranges_list = [[10.0] * 360, [10.0] * 360]
        timestamps = [0, 1000000000]
        messages = create_synthetic_scan_messages(ranges_list, timestamps)

        assert len(messages) == 2
        for msg in messages:
            assert msg[0] == "/scan"
            assert hasattr(msg[1], "ranges")
            assert len(msg[1].ranges) == 360
