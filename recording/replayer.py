"""Deterministic ROS 2 bag replayer that publishes /clock."""

import os
import signal
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ReplayerConfig:
    """Configuration for deterministic replay."""
    rate: float = 1.0  # Playback rate (1.0 = real-time)
    start_offset: float = 0.0  # Start offset in seconds
    duration: float | None = None  # Duration to play, None = full bag
    topics: list[str] | None = None  # Topics to replay, None = all
    publish_clock: bool = True  # Publish /clock topic
    clock_publish_rate: float = 100.0  # Hz for /clock publishing
    wait_for_subscribers: bool = True  # Wait for subscribers before publishing
    loop: bool = False  # Loop playback


class DeterministicReplayer:
    """
    Deterministic bag replayer that publishes /clock.

    This replayer reads messages from a ROS 2 bag and publishes them in
    timestamp order while also publishing /clock to simulate time.
    All nodes should use use_sim_time:=true.
    """

    def __init__(
        self,
        bag_path: Path,
        config: ReplayerConfig | None = None,
        ros_setup: str = "/opt/ros/humble/setup.bash",
    ):
        self.bag_path = Path(bag_path)
        self.config = config or ReplayerConfig()
        self.ros_setup = ros_setup
        self._process: subprocess.Popen | None = None
        self._clock_process: subprocess.Popen | None = None
        self._running = False
        self._start_time: float | None = None
        self._bag_start_time: int | None = None  # nanoseconds
        self._lock = threading.Lock()

    def _find_bag_file(self) -> Path | None:
        """Find the actual bag file (metadata.yaml or .db3)."""
        if self.bag_path.is_file():
            return self.bag_path
        if self.bag_path.is_dir():
            # Look for metadata.yaml
            meta = self.bag_path / "metadata.yaml"
            if meta.exists():
                return meta
            # Look for .db3 files
            db3_files = list(self.bag_path.glob("*.db3"))
            if db3_files:
                return db3_files[0]
        return None

    def get_bag_info(self) -> dict:
        """Get information about the bag."""
        bag_file = self._find_bag_file()
        if not bag_file:
            return {}

        try:
            from rosbags.highlevel.anyreader import AnyReader
            with AnyReader([bag_file]) as reader:
                info = {
                    "path": str(bag_file),
                    "duration_ns": reader.duration,
                    "start_time_ns": reader.start_time,
                    "end_time_ns": reader.start_time + reader.duration,
                    "message_count": reader.message_count,
                    "topics": {},
                }
                for topic, metadata in reader.topics.items():
                    info["topics"][topic] = {
                        "msgtype": metadata.msgtype,
                        "count": metadata.msgcount,
                        "frequency": metadata.frequency,
                    }
                return info
        except Exception as e:
            print(f"Failed to read bag info: {e}")
            return {}

    def _build_ros2_play_command(self, bag_file: Path) -> list[str]:
        """Build the ros2 bag play command."""
        cmd_parts = [
            f"source {self.ros_setup} && ",
            f"ros2 bag play {bag_file}",
        ]

        # Rate
        if self.config.rate != 1.0:
            cmd_parts.append(f" --rate {self.config.rate}")

        # Start offset
        if self.config.start_offset > 0:
            cmd_parts.append(f" --start-offset {self.config.start_offset}")

        # Duration
        if self.config.duration is not None:
            cmd_parts.append(f" --duration {self.config.duration}")

        # Topics
        if self.config.topics:
            cmd_parts.append(f" --topics {' '.join(self.config.topics)}")

        # Clock
        if self.config.publish_clock:
            cmd_parts.append(" --clock")
            if self.config.clock_publish_rate != 100.0:
                cmd_parts.append(f" --clock-publish-rate {self.config.clock_publish_rate}")

        # Wait for subscribers
        if self.config.wait_for_subscribers:
            cmd_parts.append(" --wait-for-all-acked")

        # Loop
        if self.config.loop:
            cmd_parts.append(" --loop")

        # Use sim time
        cmd_parts.append(" --use-sim-time")

        return ["bash", "-c", "".join(cmd_parts)]

    def start(self) -> bool:
        """Start replay. Returns True if started successfully."""
        with self._lock:
            if self._running:
                return True

            bag_file = self._find_bag_file()
            if not bag_file:
                print(f"Bag file not found: {self.bag_path}")
                return False

            cmd = self._build_ros2_play_command(bag_file)

            try:
                # On Windows, os.setsid is not available
                preexec = os.setsid if hasattr(os, 'setsid') else None
                self._process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    preexec_fn=preexec,
                )
                self._running = True
                self._start_time = time.time()
                return True
            except Exception as e:
                print(f"Failed to start replayer: {e}")
                return False

    def stop(self, timeout: float = 10.0) -> bool:
        """Stop replay. Returns True if stopped cleanly."""
        with self._lock:
            if not self._running or self._process is None:
                return True

            try:
                # On Windows, use terminate/kill instead of killpg
                if hasattr(os, 'killpg'):
                    os.killpg(os.getpgid(self._process.pid), signal.SIGINT)
                else:
                    self._process.terminate()
                self._process.wait(timeout=timeout)
                self._running = False
                return True
            except subprocess.TimeoutExpired:
                try:
                    if hasattr(os, 'killpg'):
                        os.killpg(os.getpgid(self._process.pid), signal.SIGKILL)
                    else:
                        self._process.kill()
                    self._process.wait(timeout=2)
                except Exception:
                    pass
                self._running = False
                return False
            except Exception:
                self._running = False
                return False
            finally:
                self._process = None

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for replay to complete. Returns True if completed."""
        if self._process is None:
            return True

        try:
            self._process.wait(timeout=timeout)
            with self._lock:
                self._running = False
            return True
        except subprocess.TimeoutExpired:
            return False

    def is_running(self) -> bool:
        """Check if replay is running."""
        with self._lock:
            if not self._running or self._process is None:
                return False
            return self._process.poll() is None

    @contextmanager
    def replay(self):
        """Context manager for replay."""
        success = self.start()
        if not success:
            raise RuntimeError(f"Failed to start replay of {self.bag_path}")
        try:
            yield self
        finally:
            self.stop()


class MessageIterator:
    """
    Iterator over bag messages in timestamp order.
    Useful for programmatic access to bag messages without ROS 2 playback.
    """

    def __init__(self, bag_path: Path, topics: list[str] | None = None):
        self.bag_path = Path(bag_path)
        self.topics = topics
        self._reader: AnyReader | None = None
        self._connections = []
        self._initialized = False

    def _init(self):
        """Initialize the reader."""
        if self._initialized:
            return

        from rosbags.highlevel.anyreader import AnyReader

        bag_file = self.bag_path
        if bag_file.is_dir():
            # Prefer .db3 files over metadata.yaml for reading
            db3_files = list(bag_file.glob("*.db3"))
            if db3_files:
                bag_file = db3_files[0]
            else:
                meta = bag_file / "metadata.yaml"
                if meta.exists():
                    bag_file = meta

        self._reader = AnyReader([bag_file])
        self._reader.open()

        # Filter connections by topic
        self._connections = [
            conn for conn in self._reader.connections
            if self.topics is None or conn.topic in self.topics
        ]
        self._initialized = True

    def __iter__(self) -> Iterator[tuple[str, any, int]]:
        """Iterate over (topic, message, timestamp_ns) tuples."""
        self._init()
        if not self._reader:
            return

        for connection, timestamp, rawdata in self._reader.messages(connections=self._connections):
            msg = self._reader.deserialize(rawdata, connection.msgtype)
            yield connection.topic, msg, timestamp

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        """Close the reader."""
        if self._reader:
            self._reader.close()
            self._reader = None
            self._initialized = False


def iterate_messages(
    bag_path: Path,
    topics: list[str] | None = None,
    start_time_ns: int | None = None,
    end_time_ns: int | None = None,
) -> Iterator[tuple[str, any, int]]:
    """
    Iterate over messages in a bag with optional time filtering.

    Yields: (topic, message, timestamp_ns)
    """
    with MessageIterator(bag_path, topics) as iterator:
        for topic, msg, timestamp in iterator:
            if start_time_ns is not None and timestamp < start_time_ns:
                continue
            if end_time_ns is not None and timestamp > end_time_ns:
                continue
            yield topic, msg, timestamp


def get_time_range(bag_path: Path) -> tuple[int, int]:
    """Get the start and end time of a bag in nanoseconds."""
    bag_file = bag_path
    if bag_file.is_dir():
        # Prefer .db3 files over metadata.yaml for reading
        db3_files = list(bag_file.glob("*.db3"))
        if db3_files:
            bag_file = db3_files[0]
        else:
            meta = bag_file / "metadata.yaml"
            if meta.exists():
                bag_file = meta

    from rosbags.highlevel.anyreader import AnyReader
    with AnyReader([bag_file]) as reader:
        return reader.start_time, reader.start_time + reader.duration
