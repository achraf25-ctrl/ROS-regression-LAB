"""Tests for the replayer module."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from recording.replayer import (
    DeterministicReplayer,
    MessageIterator,
    ReplayerConfig,
    get_time_range,
    iterate_messages,
)

# Unit tests - no ROS/Gazebo required
pytestmark = pytest.mark.unit


class TestReplayerConfig:
    """Tests for ReplayerConfig dataclass."""

    def test_default_config(self):
        """Test default replayer config."""
        config = ReplayerConfig()
        assert config.rate == 1.0
        assert config.start_offset == 0.0
        assert config.duration is None
        assert config.topics is None
        assert config.publish_clock is True
        assert config.clock_publish_rate == 100.0
        assert config.wait_for_subscribers is True
        assert config.loop is False

    def test_custom_config(self):
        """Test custom replayer config."""
        config = ReplayerConfig(
            rate=2.0,
            start_offset=5.0,
            duration=30.0,
            topics=["/odom", "/scan"],
            publish_clock=True,
            clock_publish_rate=50.0,
            wait_for_subscribers=False,
            loop=True,
        )
        assert config.rate == 2.0
        assert config.start_offset == 5.0
        assert config.duration == 30.0
        assert config.topics == ["/odom", "/scan"]
        assert config.publish_clock is True
        assert config.clock_publish_rate == 50.0
        assert config.wait_for_subscribers is False
        assert config.loop is True


class TestDeterministicReplayer:
    """Tests for DeterministicReplayer class."""

    @pytest.fixture
    def replayer(self, temp_dir):
        """Create a DeterministicReplayer instance for testing."""
        bag_path = temp_dir / "test.bag"
        bag_path.mkdir()  # Create as directory
        (bag_path / "metadata.yaml").write_text("bag_info: test")
        config = ReplayerConfig(rate=1.0)
        return DeterministicReplayer(bag_path=bag_path, config=config, ros_setup="/fake/setup.bash")

    def test_find_bag_file_directory_with_metadata(self, replayer):
        """Test finding bag file when path is directory with metadata.yaml."""
        bag_file = replayer._find_bag_file()
        assert bag_file is not None
        assert bag_file.name == "metadata.yaml"

    def test_find_bag_file_not_found(self, temp_dir):
        """Test finding bag file when not found."""
        bag_path = temp_dir / "nonexistent"
        config = ReplayerConfig()
        replayer = DeterministicReplayer(bag_path=bag_path, config=config)
        bag_file = replayer._find_bag_file()
        assert bag_file is None

    def test_build_ros2_play_command(self, replayer):
        """Test building ros2 bag play command."""
        bag_file = Path("/fake/test.bag")
        cmd = replayer._build_ros2_play_command(bag_file)

        assert cmd[0] == "bash"
        assert cmd[1] == "-c"
        cmd_str = cmd[2]
        assert "ros2 bag play" in cmd_str
        # On Windows paths use backslashes, on Unix forward slashes
        bag_path_in_cmd = "/fake/test.bag" if "/" in cmd_str.replace("\\", "/") else "\\\\fake\\\\test.bag"
        assert bag_path_in_cmd.replace("\\", "/") in cmd_str.replace("\\", "/")
        assert "--use-sim-time" in cmd_str
        assert "--clock" in cmd_str

    def test_build_ros2_play_command_custom_rate(self, temp_dir):
        """Test building command with custom rate."""
        bag_path = temp_dir / "test.bag"
        bag_path.mkdir()
        (bag_path / "metadata.yaml").write_text("test")
        config = ReplayerConfig(rate=2.5, start_offset=10.0, duration=30.0, topics=["/odom"])
        replayer = DeterministicReplayer(bag_path=bag_path, config=config)
        cmd = replayer._build_ros2_play_command(bag_path / "metadata.yaml")

        cmd_str = cmd[2]
        assert "--rate 2.5" in cmd_str
        assert "--start-offset 10.0" in cmd_str
        assert "--duration 30.0" in cmd_str
        assert "--topics /odom" in cmd_str

    def test_build_ros2_play_command_no_clock(self, temp_dir):
        """Test building command without clock."""
        bag_path = temp_dir / "test.bag"
        bag_path.mkdir()
        (bag_path / "metadata.yaml").write_text("test")
        config = ReplayerConfig(publish_clock=False)
        replayer = DeterministicReplayer(bag_path=bag_path, config=config)
        cmd = replayer._build_ros2_play_command(bag_path / "metadata.yaml")

        cmd_str = cmd[2]
        assert "--clock" not in cmd_str

    def test_start_stop_replayer(self, replayer, mock_subprocess_popen):
        """Test starting and stopping replayer."""
        with patch("recording.replayer.time.sleep"):
            result = replayer.start()
        assert result is True
        assert replayer.is_running() is True

        result = replayer.stop()
        assert result is True
        assert replayer.is_running() is False

    def test_replay_context_manager(self, replayer, mock_subprocess_popen):
        """Test replay context manager."""
        with patch("recording.replayer.time.sleep"), replayer.replay() as r:
            assert r.is_running()
            # Should have stopped after context
        assert not replayer.is_running()


class TestMessageIterator:
    """Tests for MessageIterator class."""

    def test_init(self, temp_dir):
        """Test MessageIterator initialization."""
        bag_path = temp_dir / "test.bag"
        bag_path.mkdir()
        (bag_path / "test.db3").write_text("fake db3")

        iterator = MessageIterator(bag_path, topics=["/odom"])
        assert iterator.bag_path == bag_path
        assert iterator.topics == ["/odom"]
        assert iterator._initialized is False

    def test_iterate_messages_function(self, temp_dir):
        """Test iterate_messages convenience function - mock the reader."""
        bag_path = temp_dir / "test.bag"
        bag_path.mkdir()
        (bag_path / "test.db3").write_text("fake db3")

        # Mock the AnyReader to avoid opening fake db3
        with patch("recording.replayer.MessageIterator._init") as mock_init:
            mock_reader = MagicMock()
            mock_reader.connections = []
            mock_reader.messages.return_value = iter([])
            mock_reader.deserialize = MagicMock(return_value=None)
            mock_reader.close = MagicMock()

            iterator_instance = MagicMock()
            iterator_instance.__enter__ = MagicMock(return_value=iterator_instance)
            iterator_instance.__exit__ = MagicMock(return_value=False)
            iterator_instance.__iter__ = MagicMock(return_value=iter([]))

            with patch("recording.replayer.MessageIterator", return_value=iterator_instance):
                # Should not raise even if bag is not readable
                count = 0
                for topic, msg, timestamp in iterate_messages(bag_path, topics=["/odom"]):
                    count += 1
                assert count == 0  # No actual messages in fake bag


class TestGetTimeRange:
    """Tests for get_time_range function."""

    def test_get_time_range(self, temp_dir):
        """Test getting time range from bag - mock the reader."""
        bag_path = temp_dir / "test.bag"
        bag_path.mkdir()
        (bag_path / "test.db3").write_text("fake db3")

        # Mock AnyReader in the get_time_range function
        # The function imports AnyReader locally from rosbags.highlevel.anyreader
        with patch("rosbags.highlevel.anyreader.AnyReader") as mock_reader_class:
            mock_reader = MagicMock()
            mock_reader.__enter__ = MagicMock(return_value=mock_reader)
            mock_reader.__exit__ = MagicMock(return_value=False)
            mock_reader.start_time = 0
            mock_reader.duration = 0
            mock_reader_class.return_value = mock_reader

            start, end = get_time_range(bag_path)
            assert isinstance(start, (int, float))
            assert isinstance(end, (int, float))
