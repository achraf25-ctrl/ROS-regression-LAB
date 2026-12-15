"""Tests for the Gazebo adapter module."""

from unittest.mock import Mock, patch

import pytest

from adapters.base import ScenarioConfig
from adapters.gazebo import GazeboAdapter

# Unit tests - no ROS/Gazebo required
pytestmark = pytest.mark.unit


class TestGazeboAdapter:
    """Tests for GazeboAdapter."""

    @pytest.fixture
    def adapter(self):
        """Create a GazeboAdapter instance for testing."""
        with patch("adapters.gazebo.os.path.exists", return_value=False):
            adapter = GazeboAdapter(ros_distro="humble", gazebo_version="11", headless=True)
            return adapter

    def test_adapter_name(self, adapter):
        """Test adapter name property."""
        assert adapter.name == "gazebo"

    def test_is_available_no_ros(self, adapter):
        """Test is_available when ROS is not installed."""
        with patch("adapters.gazebo.subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError()
            assert adapter.is_available() is False

    def test_is_available_ros_but_no_gazebo(self, adapter):
        """Test is_available when ROS exists but Gazebo doesn't."""
        with patch("adapters.gazebo.subprocess.run") as mock_run:
            # First call (ros2 --version) succeeds
            # Second call (gz sim --versions) fails
            mock_run.side_effect = [
                Mock(returncode=0, stdout=b"humble"),
                Mock(returncode=1, stderr=b"command not found"),
            ]
            assert adapter.is_available() is False

    def test_is_available_both_present(self, adapter):
        """Test is_available when both ROS and Gazebo are present."""
        with patch("adapters.gazebo.subprocess.run") as mock_run:
            mock_run.side_effect = [
                Mock(returncode=0, stdout=b"humble"),
                Mock(returncode=0, stdout=b"11.0.0"),
            ]
            assert adapter.is_available() is True

    def test_generate_world_basic(self, adapter, temp_dir):
        """Test world file generation."""
        scenario = ScenarioConfig(
            name="test_world",
            world="empty_world",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.01, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        )

        world_path = adapter._generate_world(scenario, temp_dir)
        assert world_path is not None
        assert world_path.exists()
        assert world_path.suffix == ".sdf"

        content = world_path.read_text()
        assert "test_world" in content
        assert "ground_plane" in content
        assert "sun" in content
        assert "physics" in content

    def test_generate_world_with_obstacles(self, adapter, temp_dir):
        """Test world file generation with obstacles."""
        scenario = ScenarioConfig(
            name="test_obstacles",
            world="empty_world",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.01, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            obstacles=[
                {"type": "box", "pose": {"x": 1.0, "y": 2.0, "z": 0.5}, "size": {"x": 1.0, "y": 1.0, "z": 1.0}},
                {"type": "cylinder", "pose": {"x": 3.0, "y": 4.0, "z": 0.5}, "size": {"radius": 0.5, "length": 1.0}},
            ],
        )

        world_path = adapter._generate_world(scenario, temp_dir)
        assert world_path is not None

        content = world_path.read_text()
        assert "obstacle_0" in content
        assert "obstacle_1" in content
        assert "box" in content
        assert "cylinder" in content

    def test_generate_launch_turtlebot3(self, adapter, temp_dir):
        """Test launch file generation for TurtleBot3."""
        scenario = ScenarioConfig(
            name="test_launch",
            world="empty_world",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 1.0, "y": 2.0, "z": 0.01, "roll": 0.0, "pitch": 0.0, "yaw": 1.57},
            goal_pose={"x": 5.0, "y": 5.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        )

        world_path = temp_dir / "test_launch.sdf"
        world_path.write_text("<sdf version='1.6'><world name='test_launch'></world></sdf>")

        launch_path = adapter._generate_launch(scenario, world_path, temp_dir)
        assert launch_path is not None
        assert launch_path.exists()
        assert launch_path.suffix == ".py"

        content = launch_path.read_text()
        assert "turtlebot3_gazebo" in content
        assert "spawn_turtlebot3.launch.py" in content
        assert "nav2_bringup" in content
        assert "navigation_launch.py" in content
        assert "goal_publisher" in content

    def test_generate_launch_custom_robot(self, adapter, temp_dir):
        """Test launch file generation for custom robot."""
        scenario = ScenarioConfig(
            name="test_custom",
            world="empty_world",
            robot_model="custom_robot",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.01, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        )

        world_path = temp_dir / "test_custom.sdf"
        world_path.write_text("<sdf version='1.6'><world name='test_custom'></world></sdf>")

        launch_path = adapter._generate_launch(scenario, world_path, temp_dir)
        assert launch_path is not None

        content = launch_path.read_text()
        assert "ros_gz_sim" in content
        assert "create" in content
        assert "[urdf_path]" in content  # Placeholder for custom robot

    def test_prepare_creates_files(self, adapter, temp_dir):
        """Test prepare method creates world and launch files."""
        scenario = ScenarioConfig(
            name="test_prepare",
            world="empty_world",
            robot_model="turtlebot3_burger",
            initial_pose={"x": 0.0, "y": 0.0, "z": 0.01, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        )

        result = adapter.prepare(scenario, temp_dir)
        assert result is True
        assert hasattr(adapter, "_world_path")
        assert hasattr(adapter, "_launch_path")
        assert adapter._world_path.exists()
        assert adapter._launch_path.exists()

    def test_cleanup(self, adapter):
        """Test cleanup method."""
        # Should not raise any errors
        adapter.cleanup()
        assert adapter._processes == []


class TestGazeboAdapterRun:
    """Tests for the run method (requires mocking subprocess)."""

    @pytest.fixture
    def adapter(self, mock_subprocess_popen):
        """Create adapter with mocked subprocess."""
        with patch("adapters.gazebo.os.path.exists", return_value=False):
            adapter = GazeboAdapter(ros_distro="humble", gazebo_version="11", headless=True)
            adapter._ros_setup = "/opt/ros/humble/setup.bash"
            adapter._env = {}
            return adapter

    @pytest.mark.integration
    def test_run_calls_prepare_if_needed(self, adapter, temp_dir, mock_subprocess_popen):
        """Test run calls prepare if not already prepared (integration test)."""
        # This test requires actual Gazebo/ROS environment - skip in unit tests
        pytest.skip("Requires Gazebo/ROS environment - run as integration test")
