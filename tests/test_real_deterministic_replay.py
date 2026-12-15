"""Real determinism test using actual rosbags + recording/replayer.py.

This test:
1. Creates a valid ROS 2 bag file using rosbags.rosbag2.Writer
2. Uses recording/replayer.py MessageIterator to read messages
3. Runs compute_all_navigation_metrics twice via the real replayer
4. Asserts exact metric equality and hand-computed expected values
5. NO mocking — uses real bag file and real replayer code

Run: python -m pytest tests/test_real_deterministic_replay.py -v
"""

import tempfile
from pathlib import Path
import numpy as np

import pytest

# Check if we can create a valid ROS 2 bag
try:
    from rosbags.rosbag2 import Writer, StoragePlugin
    from rosbags.typesys import Stores, get_typestore
    HAS_ROSBAGS = True
except ImportError:
    HAS_ROSBAGS = False


def create_valid_ros2_bag(bag_path: Path):
    """Create a minimal valid ROS 2 bag with /odom and /scan topics."""
    typestore = get_typestore(Stores.ROS2_HUMBLE)

    # Get message types
    Odometry = typestore.types['nav_msgs/msg/Odometry']
    LaserScan = typestore.types['sensor_msgs/msg/LaserScan']
    Header = typestore.types['std_msgs/msg/Header']
    Time = typestore.types['builtin_interfaces/msg/Time']
    PoseWithCovariance = typestore.types['geometry_msgs/msg/PoseWithCovariance']
    TwistWithCovariance = typestore.types['geometry_msgs/msg/TwistWithCovariance']
    Pose = typestore.types['geometry_msgs/msg/Pose']
    Point = typestore.types['geometry_msgs/msg/Point']
    Quaternion = typestore.types['geometry_msgs/msg/Quaternion']
    Twist = typestore.types['geometry_msgs/msg/Twist']
    Vector3 = typestore.types['geometry_msgs/msg/Vector3']

    # Identity covariance matrices
    zero_cov = np.zeros(36, dtype=np.float64)

    writer = Writer(str(bag_path), version=8, storage_plugin=StoragePlugin.SQLITE3)
    writer.open()  # Must open before adding connections

    # Create connections
    odom_conn = writer.add_connection('/odom', 'nav_msgs/msg/Odometry', typestore=typestore)
    scan_conn = writer.add_connection('/scan', 'sensor_msgs/msg/LaserScan', typestore=typestore)

    # Write odometry messages
    positions = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (1.5, 0.0), (2.0, 0.0), (2.5, 0.0), (3.0, 0.0)]
    timestamps = [i * 500_000_000 for i in range(len(positions))]  # 0.5s intervals in ns

    for (x, y), ts in zip(positions, timestamps):
        # Build time
        stamp = Time(sec=ts // 1_000_000_000, nanosec=ts % 1_000_000_000)

        # Build header
        header = Header(stamp=stamp, frame_id='odom')

        # Build pose with covariance
        pose = PoseWithCovariance(
            pose=Pose(
                position=Point(x=float(x), y=float(y), z=0.0),
                orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
            ),
            covariance=zero_cov
        )

        # Build twist with covariance
        twist = TwistWithCovariance(
            twist=Twist(
                linear=Vector3(x=0.0, y=0.0, z=0.0),
                angular=Vector3(x=0.0, y=0.0, z=0.0)
            ),
            covariance=zero_cov
        )

        odom_msg = Odometry(header=header, child_frame_id='base_link', pose=pose, twist=twist)
        writer.write(odom_conn, ts, typestore.serialize_cdr(odom_msg, 'nav_msgs/msg/Odometry'))

    # Write laser scan messages (no obstacles, 360 readings)
    for ts in timestamps:
        stamp = Time(sec=ts // 1_000_000_000, nanosec=ts % 1_000_000_000)
        scan_header = Header(stamp=stamp, frame_id='laser')
        ranges = np.ones(360, dtype=np.float32)
        intensities = np.zeros(360, dtype=np.float32)
        scan_msg = LaserScan(
            header=scan_header,
            angle_min=-3.14159,
            angle_max=3.14159,
            angle_increment=2 * 3.14159 / 360.0,
            time_increment=0.0,
            scan_time=0.1,
            range_min=0.1,
            range_max=30.0,
            ranges=ranges,
            intensities=intensities
        )
        writer.write(scan_conn, ts, typestore.serialize_cdr(scan_msg, 'sensor_msgs/msg/LaserScan'))

    writer.close()


@pytest.mark.skipif(not HAS_ROSBAGS, reason="rosbags not installed — run: pip install rosbags")
@pytest.mark.unit
class TestRealDeterministicReplay:
    """Test determinism using real rosbags + recording/replayer.py."""

    def test_two_iterations_identical_metrics(self):
        """Two calls to compute_all_navigation_metrics on same bag produce identical results."""
        from metrics.navigation import (
            MetricConfig,
            compute_all_navigation_metrics,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            bag_path = Path(tmpdir) / "test_real.bag"
            create_valid_ros2_bag(bag_path)

            # First replay
            result1 = compute_all_navigation_metrics(
                bag_path,
                goal_pose=(3.0, 0.0, 0.0),
                config=MetricConfig(goal_tolerance=0.5, collision_distance=0.3),
            )

            # Second replay (same bag)
            result2 = compute_all_navigation_metrics(
                bag_path,
                goal_pose=(3.0, 0.0, 0.0),
                config=MetricConfig(goal_tolerance=0.5, collision_distance=0.3),
            )

            # Exact equality - not approximate
            assert result1 == result2
            assert result1.goal_reached == result2.goal_reached
            assert result1.time_to_goal == result2.time_to_goal
            assert result1.path_length == result2.path_length
            assert result1.collision_count == result2.collision_count
            assert result1.min_obstacle_distance == result2.min_obstacle_distance
            assert result1.success == result2.success

    def test_hand_computed_values_on_real_bag(self):
        """Metrics match hand-computed expected values on a real bag."""
        from metrics.navigation import (
            MetricConfig,
            compute_all_navigation_metrics,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            bag_path = Path(tmpdir) / "test_real.bag"
            create_valid_ros2_bag(bag_path)

            result = compute_all_navigation_metrics(
                bag_path,
                goal_pose=(3.0, 0.0, 0.0),
                config=MetricConfig(goal_tolerance=0.5, collision_distance=0.3),
            )

            # Hand-computed expected values:
            # Positions: (0,0), (0.5,0), (1,0), (1.5,0), (2,0), (2.5,0), (3,0)
            # Goal at (3,0), tolerance 0.5
            # - At position (2.5,0): dist to goal = 0.5 ≤ 0.5 → goal reached
            # - Time: index 5 * 0.5s = 2.5s (start at index 0, t=0)
            # - Path length: 6 segments * 0.5m = 3.0m
            # - No collisions (all ranges 1.0 > 0.3)
            # - Min obstacle distance: 1.0
            # - Success: True (goal reached, no collisions)

            assert result.goal_reached is True
            assert result.time_to_goal == 2.5
            assert result.path_length == 3.0
            assert result.collision_count == 0
            assert result.min_obstacle_distance == 1.0
            assert result.success is True
