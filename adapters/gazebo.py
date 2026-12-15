"""Gazebo simulator adapter for ROS 2."""

import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from adapters.base import RunResult, ScenarioConfig, SimulatorAdapter


class GazeboAdapter(SimulatorAdapter):
    """Gazebo adapter using ROS 2 Gazebo integration."""

    name = "gazebo"

    def __init__(
        self,
        ros_distro: str = "humble",
        gazebo_version: str = "11",  # Gazebo 11 is the default for ROS 2 Humble
        headless: bool = True,
        timeout_sec: float = 300.0,
    ):
        self.ros_distro = ros_distro
        self.gazebo_version = gazebo_version
        self.headless = headless
        self.timeout_sec = timeout_sec
        self._processes: list[subprocess.Popen] = []
        self._setup_env()

    def _setup_env(self) -> None:
        """Set up ROS 2 and Gazebo environment variables."""
        # Source ROS 2 setup
        ros_setup = f"/opt/ros/{self.ros_distro}/setup.bash"
        if os.path.exists(ros_setup):
            self._ros_setup = ros_setup
        else:
            # Try common Windows paths in WSL
            self._ros_setup = None

        # Gazebo environment
        self._env = os.environ.copy()
        self._env["GAZEBO_VERSION"] = self.gazebo_version
        if self.headless:
            self._env["GAZEBO_HEADLESS"] = "1"
            self._env["IGNITION_RENDERING_HEADLESS"] = "1"

    def is_available(self) -> bool:
        """Check if Gazebo and ROS 2 are available."""
        try:
            # Check ROS 2
            result = subprocess.run(
                ["bash", "-c", f"source {self._ros_setup} && ros2 --version"],
                capture_output=True,
                env=self._env,
                timeout=10,
            )
            if result.returncode != 0:
                return False

            # Check Gazebo
            result = subprocess.run(
                ["bash", "-c", "gz sim --versions"],
                capture_output=True,
                env=self._env,
                timeout=10,
            )
            return result.returncode == 0
        except Exception:
            return False

    def prepare(self, scenario: ScenarioConfig, output_dir: Path) -> bool:
        """Prepare Gazebo world and launch files for the scenario."""
        output_dir.mkdir(parents=True, exist_ok=True)

        # Generate world file if needed
        world_path = self._generate_world(scenario, output_dir)
        if world_path is None:
            return False

        # Generate launch file
        launch_path = self._generate_launch(scenario, world_path, output_dir)
        if launch_path is None:
            return False

        self._world_path = world_path
        self._launch_path = launch_path
        self._output_dir = output_dir
        return True

    def _generate_world(self, scenario: ScenarioConfig, output_dir: Path) -> Path | None:
        """Generate a Gazebo world SDF file from scenario config."""
        world_path = output_dir / f"{scenario.name}.sdf"

        # Basic world template with TurtleBot3 support
        world_content = f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <world name="{scenario.name}">
    <physics name="1ms" type="ode">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>1000</real_time_update_rate>
      <gravity>0 0 -9.81</gravity>
      <ode>
        <solver>
          <type>quick</type>
          <iters>50</iters>
          <sor>1.3</sor>
        </solver>
        <constraints>
          <cfm>0.0</cfm>
          <erp>0.2</erp>
          <contact_max_correcting_vel>100.0</contact_max_correcting_vel>
          <contact_surface_layer>0.001</contact_surface_layer>
        </constraints>
      </ode>
    </physics>

    <!-- Ground plane -->
    <include>
      <uri>model://ground_plane</uri>
    </include>

    <!-- Sun -->
    <include>
      <uri>model://sun</uri>
    </include>

    <!-- Robot spawn will be handled by ROS 2 launch -->
"""
        # Add custom obstacles if specified
        if scenario.obstacles:
            for i, obs in enumerate(scenario.obstacles):
                world_content += self._generate_obstacle_sdf(i, obs)

        world_content += "  </world>\n</sdf>"

        try:
            world_path.write_text(world_content)
            return world_path
        except Exception as e:
            print(f"Failed to generate world file: {e}")
            return None

    def _generate_obstacle_sdf(self, index: int, obstacle: dict[str, Any]) -> str:
        """Generate SDF for an obstacle."""
        obs_type = obstacle.get("type", "box")
        pose = obstacle.get("pose", {"x": 0, "y": 0, "z": 0.5, "roll": 0, "pitch": 0, "yaw": 0})
        size = obstacle.get("size", {"x": 1, "y": 1, "z": 1})

        if obs_type == "box":
            geom = f"""<box>
        <size>{size['x']} {size['y']} {size['z']}</size>
      </box>"""
        elif obs_type == "cylinder":
            geom = f"""<cylinder>
        <radius>{size.get('radius', 0.5)}</radius>
        <length>{size.get('length', 1.0)}</length>
      </cylinder>"""
        elif obs_type == "sphere":
            geom = f"""<sphere>
        <radius>{size.get('radius', 0.5)}</radius>
      </sphere>"""
        else:
            geom = """<box>
        <size>1 1 1</size>
      </box>"""

        # Provide defaults for missing pose components
        roll = pose.get('roll', 0)
        pitch = pose.get('pitch', 0)
        yaw = pose.get('yaw', 0)

        return f"""    <model name="obstacle_{index}">
      <static>true</static>
      <pose>{pose['x']} {pose['y']} {pose['z']} {roll} {pitch} {yaw}</pose>
      <link name="link">
        <collision name="collision">
          {geom}
        </collision>
        <visual name="visual">
          {geom}
        </visual>
      </link>
    </model>
"""

    def _generate_launch(self, scenario: ScenarioConfig, world_path: Path, output_dir: Path) -> Path | None:
        """Generate a ROS 2 launch file for the scenario."""
        launch_path = output_dir / f"{scenario.name}.launch.py"

        # Get initial pose
        init = scenario.initial_pose
        x, y, z = init.get("x", 0), init.get("y", 0), init.get("z", 0.01)
        roll, pitch, yaw = init.get("roll", 0), init.get("pitch", 0), init.get("yaw", 0)

        launch_content = f'''from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, ExecuteProcess, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
import os

def generate_launch_description():
    # Use sim time
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')

    # Gazebo launch
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('ros_gz_sim'),
                'launch',
                'gz_sim.launch.py'
            ])
        ]),
        launch_arguments={{
            'gz_args': ['-r -v 4 ', '{world_path}'],
            'on_exit_shutdown': 'true'
        }}.items()
    )

    # Robot spawn (TurtleBot3 example)
    robot_model = '{scenario.robot_model}'
    if robot_model == 'turtlebot3_burger':
        robot_launch = IncludeLaunchDescription(
            PythonLaunchDescriptionSource([
                PathJoinSubstitution([
                    FindPackageShare('turtlebot3_gazebo'),
                    'launch',
                    'spawn_turtlebot3.launch.py'
                ])
            ]),
            launch_arguments={{
                'x_pose': str({x}),
                'y_pose': str({y}),
                'z_pose': str({z}),
                'roll': str({roll}),
                'pitch': str({pitch}),
                'yaw': str({yaw}),
            }}.items()
        )
    else:
        robot_launch = Node(
            package='ros_gz_sim',
            executable='create',
            arguments=[
                '-world', '{scenario.name}',
                '-file', '[urdf_path]',
                '-x', str({x}),
                '-y', str({y}),
                '-z', str({z}),
                '-R', str({roll}),
                '-P', str({pitch}),
                '-Y', str({yaw}),
                '-name', 'robot'
            ],
            output='screen'
        )

    # Navigation stack (Nav2)
    nav2_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('nav2_bringup'),
                'launch',
                'navigation_launch.py'
            ])
        ]),
        launch_arguments={{
            'use_sim_time': use_sim_time,
            'params_file': '[nav2_params_path]',
        }}.items()
    )

    # Goal pose publisher if specified
    goal_nodes = []
    if {scenario.goal_pose is not None}:
        goal = {scenario.goal_pose}
        goal_nodes.append(Node(
            package='ros_regression_lab',
            executable='goal_publisher',
            name='goal_publisher',
            parameters=[{{
                'goal_x': goal.get('x', 0.0),
                'goal_y': goal.get('y', 0.0),
                'goal_z': goal.get('z', 0.0),
            }}],
            output='screen'
        ))

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true', description='Use simulation time'),
        gz_sim,
        TimerAction(period=2.0, actions=[robot_launch]),
        TimerAction(period=5.0, actions=[nav2_launch]),
        *goal_nodes,
    ])
'''

        try:
            launch_path.write_text(launch_content)
            return launch_path
        except Exception as e:
            print(f"Failed to generate launch file: {e}")
            return None

    def run(self, scenario: ScenarioConfig, output_dir: Path, use_sim_time: bool = True) -> RunResult:
        """Run the scenario in Gazebo."""
        start_time = time.time()
        bag_path = output_dir / f"{scenario.name}.bag"
        metrics_path = output_dir / f"{scenario.name}_metrics.json"

        # Prepare if not already done
        if not hasattr(self, '_launch_path') or not self._launch_path.exists():
            if not self.prepare(scenario, output_dir):
                return RunResult(
                    success=False,
                    bag_path=None,
                    metrics_path=None,
                    error_message="Failed to prepare scenario",
                    duration_sec=time.time() - start_time,
                    seed=scenario.seed,
                )

        # Build the command to run Gazebo with ROS 2
        cmd = [
            "bash", "-c",
            f"source {self._ros_setup} && "
            f"export PYTHONPATH={output_dir}:$PYTHONPATH && "
            f"cd {output_dir} && "
            f"ros2 launch {self._launch_path} "
            f"use_sim_time:={str(use_sim_time).lower()}"
        ]

        # Start ros2 bag record in background
        bag_cmd = [
            "bash", "-c",
            f"source {self._ros_setup} && "
            f"cd {output_dir} && "
            f"ros2 bag record -a -o {bag_path} --storage sqlite3"
        ]

        try:
            # Start bag recording
            bag_proc = subprocess.Popen(bag_cmd, env=self._env, preexec_fn=os.setsid)
            self._processes.append(bag_proc)

            # Give recorder time to start
            time.sleep(2)

            # Run the simulation
            sim_proc = subprocess.Popen(
                cmd,
                env=self._env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid,
            )
            self._processes.append(sim_proc)

            # Wait for completion or timeout
            try:
                stdout, stderr = sim_proc.communicate(timeout=scenario.max_duration_sec)
                sim_returncode = sim_proc.returncode
            except subprocess.TimeoutExpired:
                sim_proc.kill()
                stdout, stderr = sim_proc.communicate()
                sim_returncode = -1

            # Stop bag recording
            bag_proc.terminate()
            try:
                bag_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                bag_proc.kill()
                bag_proc.wait()

            duration = time.time() - start_time

            # Check if bag was created
            bag_exists = bag_path.exists() or (bag_path.with_suffix('.db3')).exists() or any(bag_path.parent.glob(f"{scenario.name}*/*.db3"))

            if sim_returncode == 0 and bag_exists:
                return RunResult(
                    success=True,
                    bag_path=bag_path if bag_path.exists() else list(bag_path.parent.glob(f"{scenario.name}*/*.db3"))[0],
                    metrics_path=metrics_path if metrics_path.exists() else None,
                    duration_sec=duration,
                    seed=scenario.seed,
                )
            else:
                error_msg = f"Simulation failed (exit code {sim_returncode})"
                if stderr:
                    error_msg += f": {stderr.decode()[:500]}"
                return RunResult(
                    success=False,
                    bag_path=None,
                    metrics_path=None,
                    error_message=error_msg,
                    duration_sec=duration,
                    seed=scenario.seed,
                )

        except Exception as e:
            self.cleanup()
            return RunResult(
                success=False,
                bag_path=None,
                metrics_path=None,
                error_message=str(e),
                duration_sec=time.time() - start_time,
                seed=scenario.seed,
            )

    def cleanup(self) -> None:
        """Clean up Gazebo processes."""
        for proc in self._processes:
            try:
                if proc.poll() is None:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._processes.clear()

        # Also kill any remaining gz processes
        try:
            subprocess.run(["pkill", "-f", "gz sim"], capture_output=True)
            subprocess.run(["pkill", "-f", "ign gazebo"], capture_output=True)
        except Exception:
            pass
