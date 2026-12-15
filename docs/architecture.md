# Architecture Documentation

## Overview

The ROS Regression Lab is a simulator-agnostic platform for regression testing of robot navigation stacks. It records and replays ROS 2 bags deterministically, computes metrics, compares against baselines, and reports regressions in CI.

## Core Design Principles

1. **Deterministic Replay First**: All timing uses `/clock` published by the replayer. All nodes run with `use_sim_time:=true`. Fixed seeds everywhere.
2. **Simulator Agnostic**: Adapters implement `SimulatorAdapter` ABC. Gazebo is the only MVP adapter.
3. **Pure Function Metrics**: Each metric is `bag_or_dataframe_in -> number_out`. Unit tests with hand-computed expected values.
4. **Optional ML**: Core runs without PyTorch. ML code under `ml/` behind `pip install -e .[ml]`.
5. **Honest Baselines**: Every ML component has a non-ML baseline. Results reported honestly in `docs/ml_results.md`.

## Component Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        Suite Runner                              │
│  (orchestrator/runner.py)                                        │
└─────────────────────────────────────────────────────────────────┘
          │                    │                    │
          ▼                    ▼                    ▼
┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐
│  Gazebo Adapter  │ │  Adapter ABC     │ │  Future Adapter  │
│  (adapters/      │ │  (adapters/      │ │  (e.g., Webots,  │
│   gazebo.py)     │ │   base.py)       │ │   Isaac Sim)     │
└────────┬─────────┘ └──────────────────┘ └──────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Recording Layer                               │
│  ┌──────────────────┐           ┌────────────────────────────┐  │
│  │    Recorder      │           │      Replayer              │  │
│  │ (recording/      │           │  (recording/               │  │
│  │  recorder.py)    │           │   replayer.py)             │  │
│  └──────────────────┘           └────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
         │                                    │
         ▼                                    ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Metrics Layer                               │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────┐  │
│  │ Navigation       │  │ Perception       │  │ Comparator   │  │
│  │ (metrics/        │  │ (metrics/        │  │ (metrics/    │  │
│  │  navigation.py)  │  │  perception.py)  │  │  comparator.py)│
│  └──────────────────┘  └──────────────────┘  └──────────────┘  │
└─────────────────────────────────────────────────────────────────┘
         │                                    │
         ▼                                    ▼
┌─────────────────────────────────────────────────────────────────┐
│                        ML Layer (Optional)                       │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌────────┐ │
│  │ Features     │ │ Clustering   │ │ Anomaly      │ │ Flaky  │ │
│  │ (ml/         │ │ (ml/         │ │ (ml/         │ │ (ml/   │ │
│  │  features.py)│ │  clustering) │ │  anomaly.py) │ │flakiness)│
│  └──────────────┘ └──────────────┘ └──────────────┘ └────────┘ │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Reporting Layer                              │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────┐  │
│  │ CLI Report       │  │ PR Comment       │  │ Dashboard    │  │
│  │ (reporting/      │  │ (reporting/      │  │ (dashboard/  │  │
│  │  cli_report.py)  │  │  pr_comment.py)  │  │  app.py)     │  │
│  └──────────────────┘  └──────────────────┘  └──────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## Data Flow

### Scenario Execution
1. Suite Runner loads YAML scenario configs
2. For each scenario × seed:
   - Adapter prepares world/launch files
   - Adapter runs simulation (Gazebo + ROS 2 + Nav2)
   - Recorder captures all topics to bag
   - Navigation metrics computed from bag
   - Run record saved to `results/<run_id>/`

### Deterministic Replay
1. Replayer reads bag messages in timestamp order
2. Publishes `/clock` at configured rate (default 100 Hz)
3. Publishes messages with original timestamps
4. All nodes use `use_sim_time:=true`
5. Metrics computed from replay = metrics from original run (exact equality)

### Regression Comparison
1. Baseline established from N runs on base commit
2. Candidate runs on new commit
3. Per-metric bootstrap 95% CI computed
4. Regression if candidate CI falls entirely outside baseline CI in wrong direction
5. Report generated as JSON + Markdown for PR comment

## Configuration

### Scenario YAML
```yaml
name: "corridor_navigation"
world: "corridor"
robot_model: "turtlebot3_burger"
initial_pose:
  x: -4.0
  y: 0.0
  z: 0.01
  roll: 0.0
  pitch: 0.0
  yaw: 0.0
goal_pose:
  x: 4.0
  y: 0.0
  z: 0.0
  roll: 0.0
  pitch: 0.0
  yaw: 0.0
obstacles: []
max_duration_sec: 300.0
seed: 42
```

### Suite YAML
```yaml
name: "navigation_suite"
scenarios:
  - "scenarios/corridor.yaml"
  - "scenarios/obstacle_field.yaml"
seeds: [42, 123, 456, 789, 999, 111, 222, 333, 444, 555]
adapter: "gazebo"
parallel: false
output_dir: "results"
compare_to_baseline: true
baseline_dir: "baselines"
```

## Deterministic Replay Guarantees

The replayer provides the following guarantees:

1. **Message Order**: Messages published in exact recorded timestamp order
2. **Clock Synchronization**: `/clock` published at 100 Hz matching message timestamps
3. **Sim Time**: All nodes use `use_sim_time:=true`, wall clock ignored
4. **Seed Control**: Scenario seeds control world generation, robot spawn noise
5. **Metric Equality**: Two replays of same bag produce identical metric outputs (tested in Phase 1)

## Extending with New Adapters

To add a new simulator (e.g., Webots, Isaac Sim):

1. Create `adapters/<name>.py` implementing `SimulatorAdapter`
2. Implement: `name`, `is_available()`, `prepare()`, `run()`, `cleanup()`
3. Return `RunResult` with bag path and success status
4. Add to factory in `orchestrator/runner.py::create_adapter()`
5. No changes to metrics, comparator, or reporting needed

## Testing Strategy

- **Unit Tests**: Pure function metrics with synthetic data (no ROS/Gazebo needed)
- **Integration Tests**: Full scenario runs in Docker (marked `@pytest.mark.integration`)
- **Determinism Tests**: Two replays → identical metrics (exact equality)
- **ML Tests**: Synthetic data with known ground truth for clustering/anomaly detection