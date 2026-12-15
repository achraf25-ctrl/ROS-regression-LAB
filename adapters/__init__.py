"""Simulator adapters for ROS Regression Lab."""

from adapters.base import (
    ScenarioConfig,
    RunResult,
    SimulatorAdapter,
    load_scenario_config,
    save_scenario_config,
)

from adapters.gazebo import GazeboAdapter
from adapters.lightweight import LightweightAdapter, create_lightweight_adapter

__all__ = [
    "ScenarioConfig",
    "RunResult",
    "SimulatorAdapter",
    "load_scenario_config",
    "save_scenario_config",
    "GazeboAdapter",
    "LightweightAdapter",
    "create_lightweight_adapter",
]