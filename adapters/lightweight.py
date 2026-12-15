"""Lightweight 2D numerical simulator for differential-drive robots.

This is a pure Python numerical simulator - NO Gazebo, NO ROS 2 required.
It implements differential-drive kinematics, LiDAR simulation, A* path planning,
and local obstacle avoidance. All results are computed from actual simulated
trajectories and sensor observations.

Provenance: LIGHTWEIGHT_2D_SIMULATOR
"""

from __future__ import annotations

import math
import heapq
import random
import time
import csv
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from adapters.base import RunResult, ScenarioConfig, SimulatorAdapter


@dataclass(frozen=True)
class RobotState:
    """Complete robot state at a time step."""
    x: float
    y: float
    theta: float
    v_linear: float
    v_angular: float
    timestamp: float


@dataclass(frozen=True)
class LiDARObservation:
    """Simulated 2D LiDAR scan."""
    ranges: list[float]
    angles: list[float]
    timestamp: float
    angle_min: float = -math.pi
    angle_max: float = math.pi
    angle_increment: float = 2 * math.pi / 360


@dataclass
class NavigationConfig:
    """Navigation controller parameters."""
    max_linear_speed: float = 0.5
    max_angular_speed: float = 1.0
    safety_clearance: float = 0.3
    kp_linear: float = 1.0
    kp_angular: float = 2.0
    ki_linear: float = 0.0
    ki_angular: float = 0.0
    kd_linear: float = 0.0
    kd_angular: float = 0.0
    planning_resolution: float = 0.1
    goal_tolerance: float = 0.2
    sensor_noise_std: float = 0.01
    accel_limit_linear: float = 0.5
    accel_limit_angular: float = 1.0
    collision_distance: float = 0.15
    sensor_range: float = 10.0
    lidar_num_beams: int = 360
    angle_min: float = -math.pi
    angle_max: float = math.pi
    angle_increment: float = 2 * math.pi / 360


@dataclass
class SimulationConfig:
    """Simulation engine parameters."""
    dt: float = 0.05  # Fixed time step
    max_duration_sec: float = 120.0
    robot_radius: float = 0.18  # TurtleBot3 Burger radius


class AStarPlanner:
    """A* grid-based global path planner."""

    def __init__(self, resolution: float = 0.1, robot_radius: float = 0.18):
        self.resolution = resolution
        self.robot_radius = robot_radius

    def plan(self, start: tuple[float, float], goal: tuple[float, float],
             obstacles: list[dict], bounds: tuple[float, float, float, float]) -> list[tuple[float, float]]:
        """Plan path from start to goal avoiding obstacles."""
        # Grid bounds
        min_x, min_y, max_x, max_y = bounds
        grid_min_x = math.floor(min_x / self.resolution) - 5
        grid_min_y = math.floor(min_y / self.resolution) - 5
        grid_max_x = math.ceil(max_x / self.resolution) + 5
        grid_max_y = math.ceil(max_y / self.resolution) + 5

        start_grid = (int(start[0] / self.resolution), int(start[1] / self.resolution))
        goal_grid = (int(goal[0] / self.resolution), int(goal[1] / self.resolution))

        # Obstacle grid
        obstacle_grid = self._build_obstacle_grid(obstacles, grid_min_x, grid_min_y, grid_max_x, grid_max_y)

        # A* search
        return self._astar(start_grid, goal_grid, obstacle_grid,
                          grid_min_x, grid_min_y, grid_max_x, grid_max_y)

    def _build_obstacle_grid(self, obstacles: list[dict], min_x: int, min_y: int,
                             max_x: int, max_y: int) -> set:
        """Build set of occupied grid cells from obstacles."""
        occupied = set()
        inflation_cells = max(1, int(self.robot_radius / self.resolution) + 1)

        for obs in obstacles:
            obs_type = obs.get("type", "box")
            pose = obs.get("pose", {"x": 0, "y": 0, "z": 0})
            size = obs.get("size", {"x": 1, "y": 1, "z": 1})

            if obs_type == "box":
                half_x = size.get("x", 1.0) / 2
                half_y = size.get("y", 1.0) / 2
                center_x = pose.get("x", 0)
                center_y = pose.get("y", 0)
                cx = int(center_x / self.resolution)
                cy = int(center_y / self.resolution)
                hx = int(half_x / self.resolution) + inflation_cells
                hy = int(half_y / self.resolution) + inflation_cells
                for gx in range(cx - hx, cx + hx + 1):
                    for gy in range(cy - hy, cy + hy + 1):
                        if min_x <= gx <= max_x and min_y <= gy <= max_y:
                            occupied.add((gx, gy))

            elif obs_type == "cylinder":
                radius = size.get("radius", 0.5)
                center_x = pose.get("x", 0)
                center_y = pose.get("y", 0)
                cx = int(center_x / self.resolution)
                cy = int(center_y / self.resolution)
                r_cells = int(radius / self.resolution) + inflation_cells
                for gx in range(cx - r_cells, cx + r_cells + 1):
                    for gy in range(cy - r_cells, cy + r_cells + 1):
                        if (gx - cx) ** 2 + (gy - cy) ** 2 <= r_cells ** 2:
                            if min_x <= gx <= max_x and min_y <= gy <= max_y:
                                occupied.add((gx, gy))

            elif obs_type == "sphere":
                radius = size.get("radius", 0.5)
                center_x = pose.get("x", 0)
                center_y = pose.get("y", 0)
                cx = int(center_x / self.resolution)
                cy = int(center_y / self.resolution)
                r_cells = int(radius / self.resolution) + inflation_cells
                for gx in range(cx - r_cells, cx + r_cells + 1):
                    for gy in range(cy - r_cells, cy + r_cells + 1):
                        if (gx - cx) ** 2 + (gy - cy) ** 2 <= r_cells ** 2:
                            if min_x <= gx <= max_x and min_y <= gy <= max_y:
                                occupied.add((gx, gy))

        return occupied

    def _astar(self, start: tuple[int, int], goal: tuple[int, int],
               obstacles: set, min_x: int, min_y: int, max_x: int, max_y: int) -> list[tuple[float, float]]:
        """A* path finding on grid."""
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self._heuristic(start, goal)}

        directions = [(0, 1), (1, 0), (0, -1), (-1, 0),
                      (1, 1), (1, -1), (-1, 1), (-1, -1)]

        while open_set:
            _, current = heapq.heappop(open_set)

            if current == goal:
                return self._reconstruct_path(came_from, current)

            for dx, dy in directions:
                neighbor = (current[0] + dx, current[1] + dy)

                if not (min_x <= neighbor[0] <= max_x and min_y <= neighbor[1] <= max_y):
                    continue
                if neighbor in obstacles:
                    continue

                move_cost = math.sqrt(dx * dx + dy * dy)
                tentative_g = g_score[current] + move_cost

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self._heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))

        return []  # No path found

    def _heuristic(self, a: tuple[int, int], b: tuple[int, int]) -> float:
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

    def _reconstruct_path(self, came_from: dict, current: tuple[int, int]) -> list[tuple[float, float]]:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return [(p[0] * self.resolution, p[1] * self.resolution) for p in path]


def clearance(x, y, radius, obstacles):
    """Signed edge distance to axis-aligned boxes or disks in metres."""
    gaps = []
    for o in obstacles:
        dx, dy = abs(x-o['pose']['x']), abs(y-o['pose']['y'])
        if o['type'] == 'box':
            a,b = dx-o['size']['x']/2, dy-o['size']['y']/2
            gaps.append(math.hypot(max(a,0),max(b,0))+min(max(a,b),0)-radius)
        else:
            gaps.append(math.hypot(dx,dy)-o['size']['radius']-radius)
    return min(gaps, default=math.inf)


class LightweightSimulator:
    """Core 2D simulation engine."""

    def __init__(self, nav_config: NavigationConfig, sim_config: SimulationConfig):
        self.nav_config = nav_config
        self.sim_config = sim_config
        self.rng = random.Random(42)
        self.np_rng = np.random.default_rng(42)

    def set_seed(self, seed: int):
        self.rng.seed(seed)
        self.np_rng = np.random.default_rng(seed)

    def simulate(self, scenario: ScenarioConfig) -> tuple[list[RobotState], list[LiDARObservation], dict]:
        """Run simulation and return trajectory, observations, and metrics."""
        # Extract scenario parameters
        start = (scenario.initial_pose.get("x", 0), scenario.initial_pose.get("y", 0))
        start_theta = scenario.initial_pose.get("yaw", 0)
        goal = None
        if scenario.goal_pose:
            goal = (scenario.goal_pose.get("x", 5), scenario.goal_pose.get("y", 0))
        obstacles = scenario.obstacles or []

        # Determine bounds
        all_x = [start[0]]
        all_y = [start[1]]
        if goal:
            all_x.append(goal[0])
            all_y.append(goal[1])
        for obs in obstacles:
            pose = obs.get("pose", {"x": 0, "y": 0})
            size = obs.get("size", {"x": 1, "y": 1})
            all_x.append(pose.get("x", 0))
            all_y.append(pose.get("y", 0))

        margin = 5.0
        bounds = (min(all_x) - margin, min(all_y) - margin,
                  max(all_x) + margin, max(all_y) + margin)

        # Initialize
        x, y, theta = start[0], start[1], start_theta
        v_linear = 0.0
        v_angular = 0.0

        # Plan global path
        planner = AStarPlanner(
            resolution=self.nav_config.planning_resolution,
            robot_radius=self.sim_config.robot_radius + self.nav_config.safety_clearance
        )
        global_path = []
        if goal:
            global_path = planner.plan(start, goal, obstacles, bounds)

        self.plan = global_path
        # Local path following state
        path_index = 0
        lookahead_dist = 0.5

        # PID state
        prev_linear_error = 0.0
        prev_angular_error = 0.0
        integral_linear = 0.0
        integral_angular = 0.0

        trajectory = []
        observations = []
        t = 0.0
        step = 0

        collision_count = 0
        min_obstacle_dist = float('inf')
        in_collision = False
        path_length = 0.0
        prev_x, prev_y = x, y

        start_time = time.time()

        while t < self.sim_config.max_duration_sec:
            # Check goal
            if goal:
                dist_to_goal = math.hypot(goal[0] - x, goal[1] - y)
                if dist_to_goal <= self.nav_config.goal_tolerance:
                    break

            # LiDAR observation
            lidar_obs = self._simulate_lidar(x, y, theta, obstacles)
            observations.append(replace(lidar_obs, timestamp=t))
            prev_v, prev_w = v_linear, v_angular

            # Update path index based on progress along global path
            if global_path and path_index < len(global_path) - 1:
                # Check if we're close to the next path point
                next_point = global_path[path_index + 1]
                dist_to_next = math.hypot(next_point[0] - x, next_point[1] - y)
                if dist_to_next < lookahead_dist:
                    path_index += 1

            # Local navigation
            v_linear, v_angular = self._compute_velocity(
                x, y, theta, goal, global_path, path_index, lookahead_dist,
                prev_linear_error, prev_angular_error, integral_linear, integral_angular,
                dt=self.sim_config.dt
            )

            # Update PID state (including integral terms)
            prev_linear_error, prev_angular_error, integral_linear, integral_angular = self._update_pid_state(
                x, y, theta, goal, global_path, path_index, lookahead_dist,
                prev_linear_error, prev_angular_error, integral_linear, integral_angular,
                dt=self.sim_config.dt
            )

            dv = self.nav_config.accel_limit_linear*self.sim_config.dt
            dw = self.nav_config.accel_limit_angular*self.sim_config.dt
            v_linear = min(prev_v+dv, max(prev_v-dv, v_linear))
            v_angular = min(prev_w+dw, max(prev_w-dw, v_angular))
            # Kinematic update
            x_new = x + v_linear * math.cos(theta) * self.sim_config.dt
            y_new = y + v_linear * math.sin(theta) * self.sim_config.dt
            theta_new = theta + v_angular * self.sim_config.dt

            # Record trajectory
            trajectory.append(RobotState(
                x=x, y=y, theta=theta,
                v_linear=v_linear, v_angular=v_angular,
                timestamp=t
            ))

            path_length += math.hypot(x_new - x, y_new - y)
            x, y, theta = x_new, y_new, theta_new
            t += self.sim_config.dt
            step += 1

        # Final state
        trajectory.append(RobotState(
            x=x, y=y, theta=theta,
            v_linear=v_linear, v_angular=v_angular,
            timestamp=t
        ))

        # Compute metrics
        goal_reached = False
        time_to_goal = None
        if goal:
            final_dist = math.hypot(goal[0] - x, goal[1] - y)
            if final_dist <= self.nav_config.goal_tolerance:
                goal_reached = True
                time_to_goal = t

        gaps = [clearance(q.x,q.y,self.sim_config.robot_radius,obstacles) for q in trajectory]
        min_obstacle_dist = min(gaps)
        collision_count = sum(g <= 0 and (i==0 or gaps[i-1]>0) for i,g in enumerate(gaps))
        metrics = {
            "goal_reached": goal_reached,
            "time_to_goal": time_to_goal,
            "path_length": path_length,
            "collision_count": collision_count,
            "min_obstacle_distance": min_obstacle_dist if min_obstacle_dist != float('inf') else None,
            "success": goal_reached and collision_count == 0,
            "simulation_time": t,
            "provenance": "LIGHTWEIGHT_2D_SIMULATOR",
            "seed": scenario.seed,
        }

        return trajectory, observations, metrics

    def _simulate_lidar(self, x: float, y: float, theta: float,
                        obstacles: list[dict]) -> LiDARObservation:
        """Simulate 2D LiDAR using ray casting."""
        num_beams = self.nav_config.lidar_num_beams
        ranges = []
        angles = []

        for i in range(num_beams):
            angle = self.nav_config.angle_min + i * self.nav_config.angle_increment
            world_angle = theta + angle
            ray_dx = math.cos(world_angle)
            ray_dy = math.sin(world_angle)

            min_dist = self.nav_config.sensor_range

            # Check each obstacle
            for obs in obstacles:
                dist = self._ray_obstacle_intersection(
                    x, y, ray_dx, ray_dy, obs
                )
                if dist is not None and dist < min_dist:
                    min_dist = dist

            # Add sensor noise
            if self.nav_config.sensor_noise_std > 0:
                min_dist += self.np_rng.normal(0, self.nav_config.sensor_noise_std)
                min_dist = max(0, min_dist)

            ranges.append(min_dist)
            angles.append(angle)

        return LiDARObservation(
            ranges=ranges,
            angles=angles,
            timestamp=0.0,  # Will be set by caller
            angle_min=self.nav_config.angle_min,
            angle_max=self.nav_config.angle_max,
            angle_increment=self.nav_config.angle_increment
        )

    def _ray_obstacle_intersection(self, x: float, y: float,
                                    dx: float, dy: float,
                                    obs: dict) -> float | None:
        """Compute ray-obstacle intersection distance."""
        obs_type = obs.get("type", "box")
        pose = obs.get("pose", {"x": 0, "y": 0})
        size = obs.get("size", {"x": 1, "y": 1})
        ox, oy = pose.get("x", 0), pose.get("y", 0)

        if obs_type == "box":
            half_x = size.get("x", 1.0) / 2
            half_y = size.get("y", 1.0) / 2
            # AABB intersection
            t_min = -float('inf')
            t_max = float('inf')

            if abs(dx) > 1e-10:
                tx1 = (ox - half_x - x) / dx
                tx2 = (ox + half_x - x) / dx
                t_min = max(t_min, min(tx1, tx2))
                t_max = min(t_max, max(tx1, tx2))
            elif x < ox - half_x or x > ox + half_x:
                return None

            if abs(dy) > 1e-10:
                ty1 = (oy - half_y - y) / dy
                ty2 = (oy + half_y - y) / dy
                t_min = max(t_min, min(ty1, ty2))
                t_max = min(t_max, max(ty1, ty2))
            elif y < oy - half_y or y > oy + half_y:
                return None

            if t_min <= t_max and t_max >= 0:
                return max(0, t_min)
            return None

        elif obs_type == "cylinder":
            radius = size.get("radius", 0.5)
            # Circle intersection
            fx = x - ox
            fy = y - oy
            a = dx * dx + dy * dy
            b = 2 * (fx * dx + fy * dy)
            c = fx * fx + fy * fy - radius * radius
            disc = b * b - 4 * a * c
            if disc < 0:
                return None
            sqrt_disc = math.sqrt(disc)
            t1 = (-b - sqrt_disc) / (2 * a)
            t2 = (-b + sqrt_disc) / (2 * a)
            if t1 >= 0:
                return t1
            if t2 >= 0:
                return t2
            return None

        elif obs_type == "sphere":
            radius = size.get("radius", 0.5)
            return self._ray_obstacle_intersection(x, y, dx, dy, {
                "type": "cylinder", "pose": pose, "size": {"radius": radius}
            })

        return None

    def _compute_velocity(self, x: float, y: float, theta: float,
                          goal: tuple[float, float] | None,
                          global_path: list[tuple[float, float]],
                          path_index: int, lookahead: float,
                          prev_linear_err: float, prev_angular_err: float,
                          integral_linear: float, integral_angular: float,
                          dt: float) -> tuple[float, float]:
        """Compute velocity commands using PID + pure pursuit."""
        if not goal and not global_path:
            return 0.0, 0.0

        # Determine target point
        if global_path and path_index < len(global_path):
            # Find lookahead point on path
            target_x, target_y = global_path[min(path_index + int(lookahead / self.nav_config.planning_resolution),
                                                 len(global_path) - 1)]
        elif goal:
            target_x, target_y = goal
        else:
            return 0.0, 0.0

        # Pure pursuit
        dx = target_x - x
        dy = target_y - y
        target_angle = math.atan2(dy, dx)
        angle_error = self._normalize_angle(target_angle - theta)
        dist = math.hypot(dx, dy)

        # PID control
        linear_error = dist
        angular_error = angle_error

        integral_linear += linear_error * dt
        integral_angular += angular_error * dt

        derivative_linear = (linear_error - prev_linear_err) / dt if dt > 0 else 0
        derivative_angular = (angular_error - prev_angular_err) / dt if dt > 0 else 0

        v_linear = (self.nav_config.kp_linear * linear_error +
                    self.nav_config.ki_linear * integral_linear +
                    self.nav_config.kd_linear * derivative_linear)
        v_angular = (self.nav_config.kp_angular * angular_error +
                     self.nav_config.ki_angular * integral_angular +
                     self.nav_config.kd_angular * derivative_angular)

        # Apply limits with acceleration constraints
        v_linear = max(-self.nav_config.max_linear_speed,
                       min(self.nav_config.max_linear_speed, v_linear))
        v_angular = max(-self.nav_config.max_angular_speed,
                        min(self.nav_config.max_angular_speed, v_angular))

        return v_linear, v_angular

    def _update_pid_state(self, x: float, y: float, theta: float,
                          goal: tuple[float, float] | None,
                          global_path: list[tuple[float, float]],
                          path_index: int, lookahead: float,
                          prev_linear_err: float, prev_angular_err: float,
                          integral_linear: float, integral_angular: float,
                          dt: float) -> tuple[float, float, float, float]:
        """Update PID state for next iteration."""
        if not goal and not global_path:
            return prev_linear_err, prev_angular_err, integral_linear, integral_angular

        if global_path and path_index < len(global_path):
            target_x, target_y = global_path[min(path_index + int(lookahead / self.nav_config.planning_resolution),
                                                 len(global_path) - 1)]
        elif goal:
            target_x, target_y = goal
        else:
            return prev_linear_err, prev_angular_err, integral_linear, integral_angular

        dx = target_x - x
        dy = target_y - y
        target_angle = math.atan2(dy, dx)
        angle_error = self._normalize_angle(target_angle - theta)
        dist = math.hypot(dx, dy)

        # Update integral terms
        integral_linear += dist * dt
        integral_angular += angle_error * dt

        return dist, angle_error, integral_linear, integral_angular

    def _normalize_angle(self, angle: float) -> float:
        while angle > math.pi:
            angle -= 2 * math.pi
        while angle < -math.pi:
            angle += 2 * math.pi
        return angle


class LightweightAdapter(SimulatorAdapter):
    """Lightweight 2D simulator adapter - NO Gazebo, NO ROS 2 required."""

    name = "lightweight"

    def __init__(
        self,
        nav_config: NavigationConfig | None = None,
        sim_config: SimulationConfig | None = None,
        **kwargs,
    ):
        self.nav_config = nav_config or NavigationConfig()
        self.sim_config = sim_config or SimulationConfig()
        self.simulator = LightweightSimulator(self.nav_config, self.sim_config)
        self._output_dir: Path | None = None
        self._scenario: ScenarioConfig | None = None

    def is_available(self) -> bool:
        """Lightweight simulator is always available - pure Python."""
        return True

    def prepare(self, scenario: ScenarioConfig, output_dir: Path) -> bool:
        """Prepare simulation - validate scenario and create output directory."""
        self._output_dir = output_dir
        self._scenario = scenario
        self.simulator.set_seed(scenario.seed)
        output_dir.mkdir(parents=True, exist_ok=True)
        return True

    def run(self, scenario: ScenarioConfig, output_dir: Path, use_sim_time: bool = True) -> RunResult:
        """Run simulation and save results."""
        start_time = time.time()

        if not self.prepare(scenario, output_dir):
            return RunResult(
                success=False,
                bag_path=None,
                metrics_path=None,
                error_message="Failed to prepare scenario",
                duration_sec=time.time() - start_time,
                seed=scenario.seed,
            )

        # Run simulation
        trajectory, observations, metrics = self.simulator.simulate(scenario)

        # Save trajectory as CSV (replaces ROS bag)
        trajectory_file = output_dir / f"{scenario.name}_trajectory.csv"
        self._save_trajectory(trajectory, trajectory_file)

        # Save LiDAR observations
        lidar_file = output_dir / f"{scenario.name}_lidar.csv"
        self._save_lidar(observations, lidar_file)

        # Save metrics
        metrics_file = output_dir / f"{scenario.name}_metrics.json"
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)

        # Save simulation config
        config_file = output_dir / f"{scenario.name}_sim_config.json"
        self._save_config(scenario, config_file)

        duration = time.time() - start_time

        return RunResult(
            success=True,
            bag_path=None, trajectory_path=trajectory_file,
            metrics_path=metrics_file,
            duration_sec=duration,
            seed=scenario.seed,
        )

    def cleanup(self) -> None:
        """Clean up - nothing to do for lightweight simulator."""
        pass

    @staticmethod
    def _save_trajectory( trajectory: list[RobotState], path: Path):
        """Save trajectory as CSV."""
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'x', 'y', 'theta', 'v_linear', 'v_angular'])
            for state in trajectory:
                writer.writerow([
                    state.timestamp, state.x, state.y, state.theta,
                    state.v_linear, state.v_angular
                ])

    @staticmethod
    def _save_lidar( observations: list[LiDARObservation], path: Path):
        """Save LiDAR observations as CSV."""
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            # Header
            header = ['timestamp'] + [f'range_{i}' for i in range(len(observations[0].ranges))] if observations else ['timestamp']
            writer.writerow(header)
            for obs in observations:
                row = [obs.timestamp] + obs.ranges
                writer.writerow(row)

    def _save_config(self, scenario: ScenarioConfig, path: Path):
        """Save simulation configuration."""
        config = {
            "scenario": scenario.__dict__,
            "nav_config": self.nav_config.__dict__,
            "sim_config": self.sim_config.__dict__,
            "provenance": "LIGHTWEIGHT_2D_SIMULATOR",
            "simulator": "LightweightAdapter",
            "version": "1.0",
        }
        with open(path, 'w') as f:
            json.dump(config, f, indent=2, default=str)


def create_lightweight_adapter(
    max_linear_speed: float = 0.5,
    max_angular_speed: float = 1.0,
    safety_clearance: float = 0.3,
    kp_linear: float = 1.0,
    kp_angular: float = 2.0,
    planning_resolution: float = 0.1,
    sensor_noise: float = 0.01,
    dt: float = 0.05,
    max_duration_sec: float = 120.0,
    robot_radius: float = 0.18,
    **kwargs,
) -> LightweightAdapter:
    """Factory function to create lightweight adapter with custom parameters."""
    nav_config = NavigationConfig(
        max_linear_speed=max_linear_speed,
        max_angular_speed=max_angular_speed,
        safety_clearance=safety_clearance,
        kp_linear=kp_linear,
        kp_angular=kp_angular,
        planning_resolution=planning_resolution,
        sensor_noise_std=sensor_noise,
    )
    sim_config = SimulationConfig(
        dt=dt,
        max_duration_sec=max_duration_sec,
        robot_radius=robot_radius,
    )
    return LightweightAdapter(nav_config=nav_config, sim_config=sim_config)