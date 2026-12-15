"""ROS 2 bag recorder wrapper."""

import os
import signal
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RecorderConfig:
    """Configuration for bag recording."""
    topics: list[str] | None = None  # None means all topics (-a)
    storage: str = "sqlite3"
    compression: str = ""  # e.g., "zstd"
    max_bag_size: int = 0  # bytes, 0 = unlimited
    max_bag_duration: int = 0  # seconds, 0 = unlimited
    use_sim_time: bool = True


class BagRecorder:
    """Wrapper around `ros2 bag record`."""

    def __init__(
        self,
        output_dir: Path,
        config: RecorderConfig | None = None,
        ros_setup: str = "/opt/ros/humble/setup.bash",
    ):
        self.output_dir = Path(output_dir)
        self.config = config or RecorderConfig()
        self.ros_setup = ros_setup
        self._process: subprocess.Popen | None = None
        self._bag_path: Path | None = None

    @property
    def bag_path(self) -> Path | None:
        """Return the path to the recorded bag."""
        return self._bag_path

    def _build_command(self, bag_name: str) -> list[str]:
        """Build the ros2 bag record command."""
        cmd = [
            "bash", "-c",
            f"source {self.ros_setup} && "
            f"cd {self.output_dir} && "
            f"ros2 bag record"
        ]

        # Topics
        if self.config.topics:
            cmd[2] += f" {' '.join(self.config.topics)}"
        else:
            cmd[2] += " -a"

        # Storage
        cmd[2] += f" --storage {self.config.storage}"

        # Compression
        if self.config.compression:
            cmd[2] += f" --compression {self.config.compression}"

        # Size limit
        if self.config.max_bag_size > 0:
            cmd[2] += f" --max-bag-size {self.config.max_bag_size}"

        # Duration limit
        if self.config.max_bag_duration > 0:
            cmd[2] += f" --max-bag-duration {self.config.max_bag_duration}"

        # Output
        cmd[2] += f" -o {bag_name}"

        # Use sim time
        if self.config.use_sim_time:
            cmd[2] += " --use-sim-time"

        return cmd

    def start(self, bag_name: str) -> bool:
        """Start recording. Returns True if started successfully."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        cmd = self._build_command(bag_name)

        try:
            # On Windows, os.setsid is not available
            preexec = os.setsid if hasattr(os, 'setsid') else None
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=preexec,
            )
            # Give it a moment to start
            time.sleep(1)

            # Check if process is still alive
            if self._process.poll() is not None:
                stderr = self._process.stderr.read().decode() if self._process.stderr else ""
                print(f"Recorder failed to start: {stderr}")
                return False

            # Determine bag path
            self._bag_path = self.output_dir / bag_name
            return True

        except Exception as e:
            print(f"Failed to start recorder: {e}")
            return False

    def stop(self, timeout: float = 10.0) -> bool:
        """Stop recording. Returns True if stopped cleanly."""
        if self._process is None:
            return True

        try:
            # On Windows, use terminate/kill instead of killpg
            if hasattr(os, 'killpg'):
                os.killpg(os.getpgid(self._process.pid), signal.SIGINT)
            else:
                self._process.terminate()
            self._process.wait(timeout=timeout)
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
            return False
        except Exception:
            return False
        finally:
            self._process = None

    def is_recording(self) -> bool:
        """Check if currently recording."""
        return self._process is not None and self._process.poll() is None

    @contextmanager
    def record(self, bag_name: str):
        """Context manager for recording."""
        success = self.start(bag_name)
        if not success:
            raise RuntimeError(f"Failed to start recording to {bag_name}")
        try:
            yield self
        finally:
            self.stop()


def record_bag(
    output_dir: Path,
    bag_name: str,
    duration_sec: float,
    topics: list[str] | None = None,
    ros_setup: str = "/opt/ros/humble/setup.bash",
) -> Path | None:
    """
    Convenience function to record a bag for a fixed duration.
    Returns the bag path on success, None on failure.
    """
    config = RecorderConfig(topics=topics, max_bag_duration=int(duration_sec))
    recorder = BagRecorder(output_dir, config, ros_setup)

    with recorder.record(bag_name):
        import time
        time.sleep(duration_sec + 1)  # Extra second for buffer

    # Find the actual bag file (could be .db3 or directory)
    bag_path = recorder.bag_path
    if bag_path and bag_path.exists():
        return bag_path
    if bag_path:
        db3_files = list(bag_path.parent.glob(f"{bag_path.name}*/*.db3"))
        if db3_files:
            return db3_files[0]
    return None
