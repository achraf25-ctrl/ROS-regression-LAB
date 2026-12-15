"""Base adapter interface for simulator-agnostic scenario execution."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ScenarioConfig:
    """Configuration for a simulation scenario."""
    name: str
    world: str
    robot_model: str
    initial_pose: dict[str, float]  # x, y, z, roll, pitch, yaw
    goal_pose: dict[str, float] | None = None
    obstacles: list[dict[str, Any]] | None = None
    max_duration_sec: float = 300.0
    seed: int = 42
    extra_params: dict[str, Any] | None = None

    def __post_init__(self):
        if self.obstacles is None:
            object.__setattr__(self, "obstacles", [])
        if self.extra_params is None:
            object.__setattr__(self, "extra_params", {})


@dataclass(frozen=True)
class RunResult:
    """Result of a scenario run."""
    success: bool
    bag_path: Path | None
    metrics_path: Path | None
    error_message: str | None = None
    duration_sec: float = 0.0
    seed: int = 42
    trajectory_path: Path | None = None


class SimulatorAdapter(ABC):
    """Abstract base class for simulator adapters."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this adapter."""
        ...

    @abstractmethod
    def prepare(self, scenario: ScenarioConfig, output_dir: Path) -> bool:
        """
        Prepare the simulator for a scenario run.
        Returns True if preparation succeeded.
        """
        ...

    @abstractmethod
    def run(self, scenario: ScenarioConfig, output_dir: Path, use_sim_time: bool = True) -> RunResult:
        """
        Run a scenario and return the result.
        The bag file should be written to output_dir / f"{scenario.name}.bag"
        Metrics should be written to output_dir / f"{scenario.name}_metrics.json"
        """
        ...

    @abstractmethod
    def cleanup(self) -> None:
        """Clean up simulator processes and temporary files."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the simulator is installed and available."""
        ...


def load_scenario_config(path: Path) -> ScenarioConfig:
    """Load a scenario configuration from a YAML file."""
    import yaml
    with path.open() as f:
        data = yaml.safe_load(f)
    return ScenarioConfig(**data)


def save_scenario_config(config: ScenarioConfig, path: Path) -> None:
    """Save a scenario configuration to a YAML file."""
    import yaml
    with path.open("w") as f:
        yaml.safe_dump(config.__dict__, f, sort_keys=False)
