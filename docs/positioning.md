# Positioning: How This Differs from Existing Tools

## Existing Tools in This Space

| Tool | Focus | Key Limitation |
|------|-------|----------------|
| **RobotCI** | CI/CD for ROS | Commercial, closed-source, limited custom metrics |
| **ros2-robot-reliability-testbench** | Reliability testing | Tied to specific robot platforms, no deterministic replay |
| **RoSi** (Robot Simulation) | Scenario execution | No regression comparison, no ML analysis |

## Key Differentiators

### 1. Deterministic Replay as Foundation
- **Others**: Record bags, maybe replay, but no guarantee of identical metric computation across replays
- **This**: `/clock` publishing, `use_sim_time` enforcement, exact metric equality test in CI. Two replays of the same bag *must* produce identical metrics.

### 2. Simulator-Agnostic Adapter Interface
- **Others**: Hardcoded to Gazebo, Ignition, or specific simulators
- **This**: `SimulatorAdapter` ABC. Gazebo is one implementation. Webots, Isaac Sim, CARLA can plug in without touching metrics/comparator/reporting code.

### 3. Statistical Regression Detection (Not Threshold-Based)
- **Others**: Fixed thresholds (e.g., "time > 30s = failure")
- **This**: Bootstrap 95% CI overlap test. A regression is flagged only when candidate's CI falls entirely outside baseline's CI. Handles noise naturally.

### 4. Honest ML with Baselines
- **Others**: ML features marketed as magic, no comparison to simple baselines
- **This**: Every ML component (flakiness, clustering, anomaly, sim2real) has a non-ML baseline (majority class, k-means, z-score). Results reported in `docs/ml_results.md` including where ML *doesn't* beat baseline.

### 5. Pure Function Metrics with Hand-Computed Tests
- **Others**: Metrics embedded in complex pipelines, hard to unit test
- **This**: Each metric = `bag_in -> number_out`. Unit tests with synthetic data and hand-computed expected values. No ROS/Gazebo needed for unit tests.

### 6. Optional ML Dependencies
- **Others**: Heavy ML deps required for core functionality
- **This**: Core (record, replay, metrics, comparator, CLI, CI) runs with `pip install -e .`. ML extras via `pip install -e .[ml]` (PyTorch, LightGBM, Optuna, etc.).

### 7. Failure Clustering with Human-Readable Labels
- **Others**: Raw cluster IDs or no clustering
- **This**: HDBSCAN on embeddings + automatic labeling ("min obstacle distance drops before timeout"). Helps engineers triage.

### 8. Scenario Shrinking for Minimal Reproducers
- **Others**: Full failing scenarios saved
- **This**: Automatic obstacle removal while preserving failure. Saves minimal YAML reproducer.

### 9. Sim-to-Real Gap Quantification
- **Others**: No sim-to-real analysis
- **This**: Domain classifier accuracy (50% = small gap), feature importance, per-metric fidelity scores. Works with synthetic perturbations for testing.

### 10. Perception Regression in CI
- **Others**: Navigation-only metrics
- **This**: mAP/IoU against simulator ground truth. Distribution shift detection. Perception regression can fail CI even when navigation passes.

## When to Use Each Tool

| Use Case | Recommended Tool |
|----------|------------------|
| Quick CI for ROS packages | RobotCI (if budget allows) |
| Platform-specific reliability | ros2-robot-reliability-testbench |
| Scenario execution without regression | RoSi |
| **Regression testing with deterministic replay** | **This project** |
| **ML-powered failure analysis** | **This project** |
| **Sim-to-real gap measurement** | **This project** |
| **Custom metrics + statistical comparison** | **This project** |

## Design Decisions We Made Differently

1. **No YAML-based metric definitions** - Metrics are Python functions, type-checked, testable
2. **No custom bag format** - Uses standard ROS 2 bags (sqlite3), readable by `ros2 bag` and `rosbags`
3. **No central server** - Runs entirely in CI/CD, results as artifacts/PR comments
4. **No training in CI** - ML models trained offline/nightly, CI only runs inference
5. **No dashboard server required** - Streamlit runs locally or in CI as static artifact