"""Pytest configuration and fixtures for ROS Regression Lab tests."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mock_scenario_config():
    """Create a mock scenario configuration for testing."""
    from adapters.base import ScenarioConfig
    return ScenarioConfig(
        name="test_scenario",
        world="empty_world",
        robot_model="turtlebot3_burger",
        initial_pose={"x": 0.0, "y": 0.0, "z": 0.01, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        goal_pose={"x": 5.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        obstacles=[],
        max_duration_sec=60.0,
        seed=42,
        extra_params={},
    )


@pytest.fixture
def mock_run_result():
    """Create a mock run result for testing."""
    from adapters.base import RunResult
    return RunResult(
        success=True,
        bag_path=Path("/tmp/test.bag"),
        metrics_path=Path("/tmp/test_metrics.json"),
        duration_sec=30.0,
        seed=42,
    )


@pytest.fixture(autouse=True)
def mock_ros_env(monkeypatch):
    """Mock ROS environment for tests that don't need real ROS."""
    # Mock ROS setup file
    monkeypatch.setenv("ROS_DISTRO", "humble")
    monkeypatch.setenv("GAZEBO_VERSION", "11")


@pytest.fixture
def mock_subprocess_run():
    """Mock subprocess.run for testing without external commands."""
    with patch("subprocess.run") as mock_run:
        mock_result = Mock()
        mock_result.returncode = 0
        mock_result.stdout = b""
        mock_result.stderr = b""
        mock_run.return_value = mock_result
        yield mock_run


@pytest.fixture
def mock_subprocess_popen():
    """Mock subprocess.Popen for testing without external commands."""
    with patch("subprocess.Popen") as mock_popen:
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.returncode = 0
        mock_proc.communicate.return_value = (b"", b"")
        mock_proc.wait.return_value = 0
        mock_proc.pid = 12345
        mock_popen.return_value = mock_proc
        # A mocked PID must never be passed to the system process group API.
        import os
        if hasattr(os, "killpg"):
            with patch("os.getpgid",return_value=12345), patch("os.killpg"):
                yield mock_popen
        else:
            yield mock_popen


# Test data generators
@pytest.fixture
def synthetic_odom_data():
    """Generate synthetic odometry data for testing metrics."""
    positions = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (5.0, 0.0)]
    timestamps = [i * 1000000000 for i in range(len(positions))]  # 1 second intervals in ns
    return positions, timestamps


@pytest.fixture
def synthetic_scan_data():
    """Generate synthetic laser scan data for testing metrics."""
    ranges_list = [
        [10.0] * 360,  # No obstacles
        [10.0] * 360,
        [0.5] + [10.0] * 359,  # Collision at index 0
        [10.0] * 360,
        [10.0] * 360,
    ]
    timestamps = [i * 1000000000 for i in range(len(ranges_list))]
    return ranges_list, timestamps
