"""Scenario generation with active learning (Phase 5 - optional ML dependency)."""

from __future__ import annotations

try:
    import numpy as np
    import optuna
except ImportError:
    np = None
    optuna = None

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ScenarioParams:
    """Parameters defining a scenario."""
    obstacle_positions: list[tuple[float, float]]  # (x, y) for each obstacle
    obstacle_sizes: list[tuple[float, float]]  # (width, height)
    start_pose: tuple[float, float, float]  # (x, y, yaw)
    goal_pose: tuple[float, float, float]  # (x, y, yaw)
    world_name: str = "empty"


@dataclass
class SearchResult:
    """Result of a scenario search."""
    params: ScenarioParams
    metrics: dict[str, float]
    success: bool
    is_failure: bool
    is_novel: bool  # Different from previously found failures


def scenario_to_yaml(params: ScenarioParams, output_path: Path) -> None:
    """Convert scenario params to YAML file."""
    import yaml

    obstacles = []
    for i, (pos, size) in enumerate(zip(params.obstacle_positions, params.obstacle_sizes)):
        obstacles.append({
            "type": "box",
            "pose": {
                "x": pos[0], "y": pos[1], "z": size[1] / 2,
                "roll": 0, "pitch": 0, "yaw": 0,
            },
            "size": {"x": size[0], "y": size[1], "z": size[1]},
        })

    data = {
        "name": f"generated_{params.world_name}",
        "world": params.world_name,
        "robot_model": "turtlebot3_burger",
        "initial_pose": {
            "x": params.start_pose[0], "y": params.start_pose[1], "z": 0.01,
            "roll": 0, "pitch": 0, "yaw": params.start_pose[2],
        },
        "goal_pose": {
            "x": params.goal_pose[0], "y": params.goal_pose[1], "z": 0.0,
            "roll": 0, "pitch": 0, "yaw": params.goal_pose[2],
        },
        "obstacles": obstacles,
        "max_duration_sec": 300.0,
        "seed": 42,
    }

    output_path.write_text(yaml.safe_dump(data, sort_keys=False))


def random_search(
    param_space: dict,
    objective_fn: Callable[[ScenarioParams], SearchResult],
    n_trials: int = 100,
    seed: int = 42,
) -> list[SearchResult]:
    """
    Baseline random search for failure scenarios.

    Args:
        param_space: Dictionary defining parameter ranges
        objective_fn: Function that runs a scenario and returns SearchResult
        n_trials: Number of random trials
        seed: Random seed

    Returns:
        List of SearchResult
    """
    if np is None:
        raise ImportError("numpy required")

    np.random.seed(seed)
    results = []

    for _ in range(n_trials):
        # Sample random parameters
        params = ScenarioParams(
            obstacle_positions=[
                (np.random.uniform(-5, 5), np.random.uniform(-5, 5))
                for _ in range(np.random.randint(0, 5))
            ],
            obstacle_sizes=[
                (np.random.uniform(0.5, 2), np.random.uniform(0.5, 2))
                for _ in range(np.random.randint(0, 5))
            ],
            start_pose=(
                np.random.uniform(-4, 4), np.random.uniform(-4, 4),
                np.random.uniform(-np.pi, np.pi)
            ),
            goal_pose=(
                np.random.uniform(-4, 4), np.random.uniform(-4, 4),
                np.random.uniform(-np.pi, np.pi)
            ),
        )

        result = objective_fn(params)
        results.append(result)

    return results


def bayesian_optimization_search(
    param_space: dict,
    objective_fn: Callable[[ScenarioParams], SearchResult],
    n_trials: int = 100,
    seed: int = 42,
    failure_weight: float = 10.0,
    novelty_weight: float = 5.0,
) -> list[SearchResult]:
    """
    Bayesian optimization search for failure scenarios using Optuna.

    Objective: maximize failure rate * failure_weight + novelty * novelty_weight

    Args:
        param_space: Parameter space definition
        objective_fn: Function to evaluate a scenario
        n_trials: Number of trials
        seed: Random seed
        failure_weight: Weight for finding failures
        novelty_weight: Weight for finding novel failures

    Returns:
        List of SearchResult
    """
    if optuna is None:
        raise ImportError("Optuna required for Bayesian optimization")

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    # Track previously found failures for novelty
    found_failures: list[ScenarioParams] = []

    def optuna_objective(trial: optuna.Trial) -> float:
        # Sample parameters
        n_obstacles = trial.suggest_int("n_obstacles", 0, 5)
        obstacle_positions = []
        obstacle_sizes = []
        for i in range(n_obstacles):
            obstacle_positions.append((
                trial.suggest_float(f"obs_{i}_x", -5, 5),
                trial.suggest_float(f"obs_{i}_y", -5, 5),
            ))
            obstacle_sizes.append((
                trial.suggest_float(f"obs_{i}_w", 0.5, 2),
                trial.suggest_float(f"obs_{i}_h", 0.5, 2),
            ))

        params = ScenarioParams(
            obstacle_positions=obstacle_positions,
            obstacle_sizes=obstacle_sizes,
            start_pose=(
                trial.suggest_float("start_x", -4, 4),
                trial.suggest_float("start_y", -4, 4),
                trial.suggest_float("start_yaw", -np.pi, np.pi),
            ),
            goal_pose=(
                trial.suggest_float("goal_x", -4, 4),
                trial.suggest_float("goal_y", -4, 4),
                trial.suggest_float("goal_yaw", -np.pi, np.pi),
            ),
        )

        result = objective_fn(params)

        # Compute objective value
        score = 0.0
        if result.is_failure:
            score += failure_weight

            # Novelty: distance to nearest previous failure
            if found_failures:
                min_dist = min(
                    scenario_distance(params, prev)
                    for prev in found_failures
                )
                score += novelty_weight * min(min_dist / 10.0, 1.0)  # Normalize
            else:
                score += novelty_weight  # First failure is maximally novel

            found_failures.append(params)

        return score

    study.optimize(optuna_objective, n_trials=n_trials)

    # Return all evaluated results (would need to store them)
    return []


def scenario_distance(p1: ScenarioParams, p2: ScenarioParams) -> float:
    """Compute distance between two scenarios."""
    if np is None:
        raise ImportError("numpy required")

    # Simple distance based on obstacle positions and start/goal
    dist = 0.0

    # Start/goal distance
    dist += np.linalg.norm(np.array(p1.start_pose[:2]) - np.array(p2.start_pose[:2]))
    dist += np.linalg.norm(np.array(p1.goal_pose[:2]) - np.array(p2.goal_pose[:2]))

    # Obstacle distance (match closest pairs)
    for pos1 in p1.obstacle_positions:
        if p2.obstacle_positions:
            dists = [np.linalg.norm(np.array(pos1) - np.array(pos2))
                     for pos2 in p2.obstacle_positions]
            dist += min(dists)

    return dist


def shrink_scenario(
    params: ScenarioParams,
    test_fn: Callable[[ScenarioParams], bool],  # Returns True if failure persists
) -> ScenarioParams:
    """
    Shrink a failing scenario to minimal reproducer.

    Removes obstacles one at a time, keeping the failure.
    """
    # Try removing each obstacle
    minimal_obstacles = list(params.obstacle_positions)
    minimal_sizes = list(params.obstacle_sizes)

    for i in range(len(minimal_obstacles) - 1, -1, -1):
        test_params = ScenarioParams(
            obstacle_positions=minimal_obstacles[:i] + minimal_obstacles[i+1:],
            obstacle_sizes=minimal_sizes[:i] + minimal_sizes[i+1:],
            start_pose=params.start_pose,
            goal_pose=params.goal_pose,
        )

        if test_fn(test_params):
            # Failure persists without this obstacle
            minimal_obstacles = test_params.obstacle_positions
            minimal_sizes = test_params.obstacle_sizes

    return ScenarioParams(
        obstacle_positions=minimal_obstacles,
        obstacle_sizes=minimal_sizes,
        start_pose=params.start_pose,
        goal_pose=params.goal_pose,
    )
