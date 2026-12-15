"""Feature extraction for ML models (optional dependency)."""

from __future__ import annotations

try:
    import numpy as np
    import pandas as pd
except ImportError:
    np = None
    pd = None

from dataclasses import dataclass
from pathlib import Path

from recording.replayer import iterate_messages


@dataclass
class RunFeatures:
    """Feature vector for a single run."""
    run_id: str
    scenario_name: str
    seed: int
    features: dict[str, float]
    label: str | None = None  # e.g., "success", "collision", "timeout"


def extract_navigation_features(
    bag_path: Path,
    goal_pose: tuple[float, float, float],
) -> dict[str, float]:
    """
    Extract hand-crafted features from a navigation run.

    Returns a flat feature vector suitable for ML models.
    """
    from metrics.navigation import (
        MetricConfig,
        compute_collision_count,
        compute_goal_reached,
        compute_min_obstacle_distance,
        compute_path_length,
        compute_time_to_goal,
    )

    config = MetricConfig()
    features = {}

    # Basic navigation metrics
    features["goal_reached"] = float(compute_goal_reached(bag_path, goal_pose, config))
    time_to_goal = compute_time_to_goal(bag_path, goal_pose, config)
    features["time_to_goal"] = time_to_goal if time_to_goal is not None else -1.0
    features["path_length"] = compute_path_length(bag_path, config)
    features["collision_count"] = float(compute_collision_count(bag_path, config))
    features["min_obstacle_distance"] = compute_min_obstacle_distance(bag_path, config)

    # Time-series features from odometry
    odom_positions = []
    odom_velocities = []
    timestamps = []

    for topic, msg, ts in iterate_messages(bag_path, topics=["/odom"]):
        pos = msg.pose.pose.position
        odom_positions.append((pos.x, pos.y))
        timestamps.append(ts)

        # Extract velocity if available
        try:
            vel = msg.twist.twist.linear
            odom_velocities.append(math.hypot(vel.x, vel.y))
        except AttributeError:
            pass

    if len(odom_positions) >= 2:
        # Path smoothness: sum of angle changes
        angles = []
        for i in range(1, len(odom_positions) - 1):
            p1 = odom_positions[i - 1]
            p2 = odom_positions[i]
            p3 = odom_positions[i + 1]
            v1 = (p2[0] - p1[0], p2[1] - p1[1])
            v2 = (p3[0] - p2[0], p3[1] - p2[1])
            dot = v1[0] * v2[0] + v1[1] * v2[1]
            norm1 = math.hypot(*v1)
            norm2 = math.hypot(*v2)
            if norm1 > 0 and norm2 > 0:
                cos_angle = max(-1, min(1, dot / (norm1 * norm2)))
                angles.append(math.acos(cos_angle))

        features["path_curvature_mean"] = float(np.mean(angles)) if angles else 0.0
        features["path_curvature_max"] = float(np.max(angles)) if angles else 0.0
        features["path_curvature_sum"] = float(np.sum(angles)) if angles else 0.0

        # Velocity statistics
        if odom_velocities:
            features["velocity_mean"] = float(np.mean(odom_velocities))
            features["velocity_std"] = float(np.std(odom_velocities))
            features["velocity_max"] = float(np.max(odom_velocities))
            features["velocity_min"] = float(np.min(odom_velocities))
            # Time spent at low velocity (< 0.1 m/s)
            features["low_velocity_ratio"] = float(sum(1 for v in odom_velocities if v < 0.1) / len(odom_velocities))
        else:
            features["velocity_mean"] = 0.0
            features["velocity_std"] = 0.0
            features["velocity_max"] = 0.0
            features["velocity_min"] = 0.0
            features["low_velocity_ratio"] = 0.0

        # Total time
        if len(timestamps) >= 2:
            features["total_time"] = (timestamps[-1] - timestamps[0]) / 1e9
        else:
            features["total_time"] = 0.0
    else:
        features["path_curvature_mean"] = 0.0
        features["path_curvature_max"] = 0.0
        features["path_curvature_sum"] = 0.0
        features["velocity_mean"] = 0.0
        features["velocity_std"] = 0.0
        features["velocity_max"] = 0.0
        features["velocity_min"] = 0.0
        features["low_velocity_ratio"] = 0.0
        features["total_time"] = 0.0

    # Laser scan features
    scan_ranges = []
    for topic, msg, ts in iterate_messages(bag_path, topics=["/scan"]):
        ranges = [r for r in msg.ranges if r > 0 and r < float('inf') and not math.isnan(r)]
        if ranges:
            scan_ranges.extend(ranges)

    if scan_ranges:
        features["scan_min"] = float(np.min(scan_ranges))
        features["scan_mean"] = float(np.mean(scan_ranges))
        features["scan_std"] = float(np.std(scan_ranges))
        features["scan_median"] = float(np.median(scan_ranges))
        # Time spent close to obstacles
        features["close_obstacle_ratio"] = float(sum(1 for r in scan_ranges if r < 0.5) / len(scan_ranges))
        features["very_close_obstacle_ratio"] = float(sum(1 for r in scan_ranges if r < 0.2) / len(scan_ranges))
    else:
        features["scan_min"] = float('inf')
        features["scan_mean"] = float('inf')
        features["scan_std"] = 0.0
        features["scan_median"] = float('inf')
        features["close_obstacle_ratio"] = 0.0
        features["very_close_obstacle_ratio"] = 0.0

    return features


import math  # noqa: E402


def extract_time_series_features(
    bag_path: Path,
    topics: list[str],
    window_size: int = 100,
) -> dict[str, np.ndarray]:
    """
    Extract time-series features for sequence models.

    Returns dictionary of topic -> (n_windows, window_size, n_features) arrays.
    """
    if np is None:
        raise ImportError("numpy required for time series features")

    result = {}

    for topic in topics:
        data = []
        for _, msg, ts in iterate_messages(bag_path, topics=[topic]):
            # Extract numeric features from message
            # This is a placeholder - implement per message type
            pass

        if data:
            arr = np.array(data)
            # Create sliding windows
            n_windows = len(arr) - window_size + 1
            if n_windows > 0:
                windows = np.lib.stride_tricks.sliding_window_view(
                    arr, (window_size, arr.shape[1])
                ).squeeze(1)
                result[topic] = windows

    return result


def load_run_features(features_dir: Path) -> list[RunFeatures]:
    """Load features from a directory of JSON files."""
    features_list = []
    for json_file in features_dir.glob("*.json"):
        import json
        data = json.loads(json_file.read_text())
        features_list.append(RunFeatures(**data))
    return features_list


def save_run_features(features: RunFeatures, output_dir: Path) -> None:
    """Save features to JSON file."""
    import json
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{features.run_id}_features.json"
    path.write_text(json.dumps({
        "run_id": features.run_id,
        "scenario_name": features.scenario_name,
        "seed": features.seed,
        "features": features.features,
        "label": features.label,
    }, indent=2))
