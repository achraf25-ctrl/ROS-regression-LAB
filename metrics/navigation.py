"""Navigation metrics for regression testing.

Each metric is a pure function: bag/dataframe in, number out.
All metrics have unit tests with hand-computed expected values.
"""

import math
from dataclasses import dataclass
from pathlib import Path

from recording.replayer import iterate_messages


@dataclass(frozen=True)
class NavigationMetrics:
    """Container for all navigation metrics."""
    goal_reached: bool
    time_to_goal: float | None  # seconds
    path_length: float  # meters
    collision_count: int
    min_obstacle_distance: float  # meters
    success: bool  # Overall success (goal reached without collision)


@dataclass(frozen=True)
class MetricConfig:
    """Configuration for metric computation."""
    goal_tolerance: float = 0.5  # meters
    collision_distance: float = 0.3  # meters - distance to consider a collision
    goal_topic: str = "/goal_pose"
    odom_topic: str = "/odom"
    scan_topic: str = "/scan"
    cmd_vel_topic: str = "/cmd_vel"


def compute_goal_reached(
    bag_path: Path,
    goal_pose: tuple[float, float, float],
    config: MetricConfig | None = None,
) -> bool:
    """
    Check if the robot reached the goal within tolerance.

    Args:
        bag_path: Path to the ROS 2 bag
        goal_pose: (x, y, yaw) of the goal
        config: Metric configuration

    Returns:
        True if goal was reached within tolerance
    """
    config = config or MetricConfig()
    goal_x, goal_y, goal_yaw = goal_pose
    tolerance = config.goal_tolerance

    min_dist = float('inf')

    for topic, msg, timestamp in iterate_messages(bag_path, topics=[config.odom_topic]):
        # Extract position from odometry message
        # nav_msgs/msg/Odometry
        pos = msg.pose.pose.position
        dist = math.hypot(pos.x - goal_x, pos.y - goal_y)
        min_dist = min(min_dist, dist)

        if dist <= tolerance:
            return True

    return False


def compute_time_to_goal(
    bag_path: Path,
    goal_pose: tuple[float, float, float],
    config: MetricConfig | None = None,
) -> float | None:
    """
    Compute time to reach goal in seconds.

    Args:
        bag_path: Path to the ROS 2 bag
        goal_pose: (x, y, yaw) of the goal
        config: Metric configuration

    Returns:
        Time to goal in seconds, or None if goal not reached
    """
    config = config or MetricConfig()
    goal_x, goal_y, goal_yaw = goal_pose
    tolerance = config.goal_tolerance

    start_time_ns = None

    for topic, msg, timestamp in iterate_messages(bag_path, topics=[config.odom_topic]):
        if start_time_ns is None:
            start_time_ns = timestamp

        pos = msg.pose.pose.position
        dist = math.hypot(pos.x - goal_x, pos.y - goal_y)

        if dist <= tolerance:
            return (timestamp - start_time_ns) / 1e9

    return None


def compute_path_length(
    bag_path: Path,
    config: MetricConfig | None = None,
) -> float:
    """
    Compute total path length traveled in meters.

    Args:
        bag_path: Path to the ROS 2 bag
        config: Metric configuration

    Returns:
        Path length in meters
    """
    config = config or MetricConfig()

    prev_pos = None
    total_length = 0.0

    for topic, msg, timestamp in iterate_messages(bag_path, topics=[config.odom_topic]):
        pos = msg.pose.pose.position
        curr_pos = (pos.x, pos.y)

        if prev_pos is not None:
            dx = curr_pos[0] - prev_pos[0]
            dy = curr_pos[1] - prev_pos[1]
            total_length += math.hypot(dx, dy)

        prev_pos = curr_pos

    return total_length


def compute_collision_count(
    bag_path: Path,
    config: MetricConfig | None = None,
) -> int:
    """
    Count collisions based on laser scan data.

    A collision is detected when any laser range reading is below
    the collision_distance threshold.

    Args:
        bag_path: Path to the ROS 2 bag
        config: Metric configuration

    Returns:
        Number of collisions detected
    """
    config = config or MetricConfig()
    threshold = config.collision_distance

    collision_count = 0
    in_collision = False

    for topic, msg, timestamp in iterate_messages(bag_path, topics=[config.scan_topic]):
        # sensor_msgs/msg/LaserScan
        ranges = msg.ranges
        if ranges is None or len(ranges) == 0:
            continue

        # Filter out inf and nan
        valid_ranges = [r for r in ranges if r > 0 and r < float('inf') and not math.isnan(r)]
        if not valid_ranges:
            continue

        min_range = min(valid_ranges)
        currently_colliding = min_range < threshold

        # Count transition from non-collision to collision
        if currently_colliding and not in_collision:
            collision_count += 1
            in_collision = True
        elif not currently_colliding:
            in_collision = False

    return collision_count


def compute_min_obstacle_distance(
    bag_path: Path,
    config: MetricConfig | None = None,
) -> float:
    """
    Compute minimum distance to any obstacle during the run.

    Args:
        bag_path: Path to the ROS 2 bag
        config: Metric configuration

    Returns:
        Minimum obstacle distance in meters (inf if no scan data)
    """
    config = config or MetricConfig()

    min_dist = float('inf')

    for topic, msg, timestamp in iterate_messages(bag_path, topics=[config.scan_topic]):
        ranges = msg.ranges
        if ranges is None or len(ranges) == 0:
            continue

        valid_ranges = [r for r in ranges if r > 0 and r < float('inf') and not math.isnan(r)]
        if not valid_ranges:
            continue

        min_dist = min(min_dist, min(valid_ranges))

    return min_dist


def compute_all_navigation_metrics(
    bag_path: Path,
    goal_pose: tuple[float, float, float],
    config: MetricConfig | None = None,
) -> NavigationMetrics:
    """
    Compute all navigation metrics for a bag.

    Args:
        bag_path: Path to the ROS 2 bag
        goal_pose: (x, y, yaw) of the goal
        config: Metric configuration

    Returns:
        NavigationMetrics object with all computed metrics
    """
    config = config or MetricConfig()

    goal_reached = compute_goal_reached(bag_path, goal_pose, config)
    time_to_goal = compute_time_to_goal(bag_path, goal_pose, config)
    path_length = compute_path_length(bag_path, config)
    collision_count = compute_collision_count(bag_path, config)
    min_obstacle_distance = compute_min_obstacle_distance(bag_path, config)

    success = goal_reached and collision_count == 0

    return NavigationMetrics(
        goal_reached=goal_reached,
        time_to_goal=time_to_goal,
        path_length=path_length,
        collision_count=collision_count,
        min_obstacle_distance=min_obstacle_distance,
        success=success,
    )


# --- Synthetic data generators for unit tests ---

def create_synthetic_odom_messages(
    positions: list[tuple[float, float]],
    timestamps: list[int],
) -> list[tuple[str, any, int]]:
    """Create synthetic odometry messages for testing."""
    messages = []
    for (x, y), ts in zip(positions, timestamps, strict=False):
        # Create a simple message-like object matching nav_msgs/msg/Odometry structure
        # msg.pose.pose.position.x/y/z
        class MockPoseWithCovariance:
            class Pose:
                class Position:
                    def __init__(self, x, y):
                        self.x = x
                        self.y = y
                        self.z = 0.0

                def __init__(self, x, y):
                    self.position = self.Position(x, y)

            def __init__(self, x, y):
                self.pose = self.Pose(x, y)

        class MockHeader:
            def __init__(self, stamp):
                self.stamp = stamp
                self.frame_id = "odom"

        class MockOdometry:
            def __init__(self, x, y, ts):
                self.header = MockHeader(ts)
                self.child_frame_id = "base_link"
                self.pose = MockPoseWithCovariance(x, y)

        msg = MockOdometry(x, y, ts)
        messages.append(("/odom", msg, ts))

    return messages


def create_synthetic_scan_messages(
    ranges_list: list[list[float]],
    timestamps: list[int],
) -> list[tuple[str, any, int]]:
    """Create synthetic laser scan messages for testing."""

    messages = []
    for ranges, ts in zip(ranges_list, timestamps):
        class MockScan:
            def __init__(self, ranges, ts):
                self.ranges = ranges
                self.angle_min = -math.pi
                self.angle_max = math.pi
                self.angle_increment = 2 * math.pi / len(ranges)
                self.time_increment = 0.0
                self.scan_time = 0.1
                self.range_min = 0.1
                self.range_max = 30.0

        msg = MockScan(ranges, ts)
        messages.append(("/scan", msg, ts))

    return messages
