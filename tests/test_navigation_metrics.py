"""Unit tests for navigation metrics with hand-computed expected values."""

import math
from pathlib import Path
from unittest.mock import patch

import pytest

from metrics.navigation import (
    MetricConfig,
    compute_all_navigation_metrics,
    compute_collision_count,
    compute_goal_reached,
    compute_min_obstacle_distance,
    compute_path_length,
    compute_time_to_goal,
    create_synthetic_odom_messages,
    create_synthetic_scan_messages,
)


class TestGoalReached:
    """Tests for goal_reached metric."""

    def test_goal_reached_within_tolerance(self):
        """Robot reaches goal within tolerance."""
        # Positions: start at (0,0), move to (2,0), goal at (2.5, 0), tolerance 0.5
        positions = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (2.5, 0.0)]
        timestamps = [0, 1_000_000_000, 2_000_000_000, 3_000_000_000]
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_goal_reached(
                Path("/fake/bag"),
                goal_pose=(2.5, 0.0, 0.0),
                config=MetricConfig(goal_tolerance=0.5),
            )
            assert result is True

    def test_goal_not_reached_outside_tolerance(self):
        """Robot stays outside tolerance."""
        positions = [(0.0, 0.0), (1.0, 0.0), (1.5, 0.0)]
        timestamps = [0, 1_000_000_000, 2_000_000_000]
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_goal_reached(
                Path("/fake/bag"),
                goal_pose=(2.5, 0.0, 0.0),
                config=MetricConfig(goal_tolerance=0.5),
            )
            assert result is False

    def test_goal_reached_exactly_at_tolerance(self):
        """Robot reaches exactly at tolerance boundary."""
        positions = [(0.0, 0.0), (2.0, 0.0)]  # Distance to (2.5, 0) = 0.5
        timestamps = [0, 1_000_000_000]
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_goal_reached(
                Path("/fake/bag"),
                goal_pose=(2.5, 0.0, 0.0),
                config=MetricConfig(goal_tolerance=0.5),
            )
            assert result is True


class TestTimeToGoal:
    """Tests for time_to_goal metric."""

    def test_time_to_goal_basic(self):
        """Time to goal computed correctly."""
        positions = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
        timestamps = [0, 1_000_000_000, 2_000_000_000]  # 0s, 1s, 2s
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_time_to_goal(
                Path("/fake/bag"),
                goal_pose=(2.0, 0.0, 0.0),
                config=MetricConfig(goal_tolerance=0.5),
            )
            # Goal at (2,0), tolerance 0.5. At t=2s, pos=(2,0), dist=0 <= 0.5
            # Start at t=0s, so time_to_goal = 2.0s
            assert result == 2.0

    def test_time_to_goal_not_reached(self):
        """Returns None when goal not reached."""
        positions = [(0.0, 0.0), (1.0, 0.0)]
        timestamps = [0, 1_000_000_000]
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_time_to_goal(
                Path("/fake/bag"),
                goal_pose=(5.0, 0.0, 0.0),
                config=MetricConfig(goal_tolerance=0.5),
            )
            assert result is None

    def test_time_to_goal_first_message(self):
        """Goal reached at first odometry message."""
        positions = [(1.0, 0.0)]
        timestamps = [0]
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_time_to_goal(
                Path("/fake/bag"),
                goal_pose=(1.0, 0.0, 0.0),
                config=MetricConfig(goal_tolerance=0.5),
            )
            assert result == 0.0


class TestPathLength:
    """Tests for path_length metric."""

    def test_path_length_straight_line(self):
        """Path length on straight line."""
        positions = [(0.0, 0.0), (3.0, 0.0), (3.0, 4.0)]
        timestamps = [0, 1_000_000_000, 2_000_000_000]
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_path_length(Path("/fake/bag"))
            # (0,0) -> (3,0) = 3.0, (3,0) -> (3,4) = 4.0, total = 7.0
            assert math.isclose(result, 7.0, rel_tol=1e-9)

    def test_path_length_single_point(self):
        """Single point gives zero length."""
        positions = [(1.0, 2.0)]
        timestamps = [0]
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_path_length(Path("/fake/bag"))
            assert result == 0.0

    def test_path_length_empty(self):
        """No messages gives zero length."""
        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter([])
            result = compute_path_length(Path("/fake/bag"))
            assert result == 0.0

    def test_path_length_diagonal(self):
        """Path length with diagonal movement."""
        positions = [(0.0, 0.0), (1.0, 1.0)]
        timestamps = [0, 1_000_000_000]
        messages = create_synthetic_odom_messages(positions, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_path_length(Path("/fake/bag"))
            # sqrt(2) ≈ 1.414
            assert math.isclose(result, math.sqrt(2), rel_tol=1e-9)


class TestCollisionCount:
    """Tests for collision_count metric."""

    def test_single_collision_event(self):
        """Single collision entry/exit counts as 1."""
        # min_ranges: [1.0, 0.5, 0.2, 0.2, 0.5, 1.0], threshold=0.3
        ranges_list = [
            [1.0, 1.0, 1.0],      # t=0: no collision
            [0.5, 0.5, 0.5],      # t=1: no collision
            [0.2, 0.2, 0.2],      # t=2: COLLISION START
            [0.2, 0.2, 0.2],      # t=3: still in collision
            [0.5, 0.5, 0.5],      # t=4: COLLISION END
            [1.0, 1.0, 1.0],      # t=5: no collision
        ]
        timestamps = [i * 100_000_000 for i in range(6)]
        messages = create_synthetic_scan_messages(ranges_list, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_collision_count(
                Path("/fake/bag"),
                config=MetricConfig(collision_distance=0.3),
            )
            assert result == 1

    def test_multiple_collision_events(self):
        """Multiple separate collisions counted correctly."""
        ranges_list = [
            [1.0, 1.0],           # no collision
            [0.2, 0.2],           # collision 1 start
            [0.2, 0.2],           # collision 1
            [1.0, 1.0],           # collision 1 end
            [0.2, 0.2],           # collision 2 start
            [1.0, 1.0],           # collision 2 end
        ]
        timestamps = [i * 100_000_000 for i in range(6)]
        messages = create_synthetic_scan_messages(ranges_list, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_collision_count(
                Path("/fake/bag"),
                config=MetricConfig(collision_distance=0.3),
            )
            assert result == 2

    def test_no_collision(self):
        """No collision when all ranges > threshold."""
        ranges_list = [
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
            [0.4, 0.4, 0.4],
        ]
        timestamps = [i * 100_000_000 for i in range(3)]
        messages = create_synthetic_scan_messages(ranges_list, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_collision_count(
                Path("/fake/bag"),
                config=MetricConfig(collision_distance=0.3),
            )
            assert result == 0

    def test_invalid_ranges_filtered(self):
        """Inf, NaN, and negative ranges filtered out."""
        ranges_list = [
            [float('inf'), float('nan'), -1.0, 0.2],  # Only 0.2 is valid
        ]
        timestamps = [0]
        messages = create_synthetic_scan_messages(ranges_list, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_collision_count(
                Path("/fake/bag"),
                config=MetricConfig(collision_distance=0.3),
            )
            assert result == 1  # 0.2 < 0.3


class TestMinObstacleDistance:
    """Tests for min_obstacle_distance metric."""

    def test_min_distance_basic(self):
        """Minimum distance across all scans."""
        ranges_list = [
            [1.0, 2.0, 0.5],
            [0.3, 1.5, float('inf'), float('nan')],
            [0.8, 0.9],
        ]
        timestamps = [i * 100_000_000 for i in range(3)]
        messages = create_synthetic_scan_messages(ranges_list, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_min_obstacle_distance(Path("/fake/bag"))
            # Valid: 1.0, 2.0, 0.5, 0.3, 1.5, 0.8, 0.9
            # Min = 0.3
            assert math.isclose(result, 0.3, rel_tol=1e-9)

    def test_no_valid_scans(self):
        """Returns inf when no valid scan data."""
        ranges_list = [
            [float('inf'), float('nan'), -1.0],
            [float('inf')],
        ]
        timestamps = [0, 100_000_000]
        messages = create_synthetic_scan_messages(ranges_list, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_min_obstacle_distance(Path("/fake/bag"))
            assert math.isinf(result)

    def test_single_scan(self):
        """Single scan works correctly."""
        ranges_list = [[0.5, 1.0, 1.5]]
        timestamps = [0]
        messages = create_synthetic_scan_messages(ranges_list, timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter(messages)
            result = compute_min_obstacle_distance(Path("/fake/bag"))
            assert math.isclose(result, 0.5, rel_tol=1e-9)


class TestCompositeMetrics:
    """Tests for compute_all_navigation_metrics."""

    def test_success_true_when_goal_reached_no_collision(self):
        """Success when goal reached and no collisions."""
        odom_positions = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
        odom_timestamps = [0, 1_000_000_000, 2_000_000_000]
        odom_messages = create_synthetic_odom_messages(odom_positions, odom_timestamps)

        scan_ranges = [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
        scan_timestamps = [0, 1_000_000_000, 2_000_000_000]
        scan_messages = create_synthetic_scan_messages(scan_ranges, scan_timestamps)

        all_messages = odom_messages + scan_messages

        def mock_iter(bag_path, topics=None):
            if topics == ["/odom"]:
                return iter(odom_messages)
            elif topics == ["/scan"]:
                return iter(scan_messages)
            return iter([])

        with patch('metrics.navigation.iterate_messages', side_effect=mock_iter):
            result = compute_all_navigation_metrics(
                Path("/fake/bag"),
                goal_pose=(2.0, 0.0, 0.0),
                config=MetricConfig(goal_tolerance=0.5, collision_distance=0.3),
            )
            assert result.goal_reached is True
            assert result.collision_count == 0
            assert result.success is True

    def test_success_false_when_collision(self):
        """Failure when collision occurs even if goal reached."""
        odom_positions = [(0.0, 0.0), (2.0, 0.0)]
        odom_timestamps = [0, 1_000_000_000]
        odom_messages = create_synthetic_odom_messages(odom_positions, odom_timestamps)

        scan_ranges = [[1.0, 1.0], [0.2, 0.2]]
        scan_timestamps = [0, 1_000_000_000]
        scan_messages = create_synthetic_scan_messages(scan_ranges, scan_timestamps)

        def mock_iter(bag_path, topics=None):
            if topics == ["/odom"]:
                return iter(odom_messages)
            elif topics == ["/scan"]:
                return iter(scan_messages)
            return iter([])

        with patch('metrics.navigation.iterate_messages', side_effect=mock_iter):
            result = compute_all_navigation_metrics(
                Path("/fake/bag"),
                goal_pose=(2.0, 0.0, 0.0),
                config=MetricConfig(goal_tolerance=0.5, collision_distance=0.3),
            )
            assert result.goal_reached is True
            assert result.collision_count == 1
            assert result.success is False


class TestEdgeCases:
    """Edge case tests."""

    def test_empty_bag(self):
        """All metrics handle empty bag."""
        with patch('metrics.navigation.iterate_messages') as mock_iter:
            mock_iter.return_value = iter([])

            assert compute_goal_reached(Path("/fake/bag"), (0, 0, 0)) is False
            assert compute_time_to_goal(Path("/fake/bag"), (0, 0, 0)) is None
            assert compute_path_length(Path("/fake/bag")) == 0.0
            assert compute_collision_count(Path("/fake/bag")) == 0
            assert math.isinf(compute_min_obstacle_distance(Path("/fake/bag")))

    def test_no_odom_topic(self):
        """Missing odom topic handled gracefully."""
        scan_ranges = [[1.0, 1.0]]
        scan_timestamps = [0]
        scan_messages = create_synthetic_scan_messages(scan_ranges, scan_timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            # Return only scan messages when odom topic is requested
            def filter_by_topic(bag_path, topics=None):
                if topics == ["/odom"]:
                    return iter([])
                elif topics == ["/scan"]:
                    return iter(scan_messages)
                return iter([])
            mock_iter.side_effect = filter_by_topic

            assert compute_goal_reached(Path("/fake/bag"), (0, 0, 0)) is False
            assert compute_time_to_goal(Path("/fake/bag"), (0, 0, 0)) is None
            assert compute_path_length(Path("/fake/bag")) == 0.0

    def test_no_scan_topic(self):
        """Missing scan topic handled gracefully."""
        odom_positions = [(0.0, 0.0), (1.0, 0.0)]
        odom_timestamps = [0, 1_000_000_000]
        odom_messages = create_synthetic_odom_messages(odom_positions, odom_timestamps)

        with patch('metrics.navigation.iterate_messages') as mock_iter:
            # Return only odom messages when scan topic is requested
            def filter_by_topic(bag_path, topics=None):
                if topics == ["/odom"]:
                    return iter(odom_messages)
                elif topics == ["/scan"]:
                    return iter([])
                return iter([])
            mock_iter.side_effect = filter_by_topic

            assert compute_collision_count(Path("/fake/bag")) == 0
            assert math.isinf(compute_min_obstacle_distance(Path("/fake/bag")))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
