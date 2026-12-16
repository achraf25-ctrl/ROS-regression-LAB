# ROS Regression Lab

[Paired navigation sweep](docs/sweep/trend.md) compares three speeds on three layouts with 10 matched seeds each.

Repeatable A/B testing for robot navigation controllers, with regression verdicts and exportable reports.

> **Note:** The current demo uses a lightweight 2D simulator in pure Python. It does not run Gazebo or ROS 2, and no physical robot data is used. Every result is tagged `LIGHTWEIGHT_2D_SIMULATOR`.

![Warehouse replay with simulated LiDAR and contact markers](docs/warehouse.gif)

[Full-size frame](docs/warehouse.png) from the HTML replay for seed 44. The GIF samples every two simulated seconds. To reproduce it, install Playwright and Pillow, set `CHROMIUM` to your browser executable and pass the generated report path to [capture_replay.py](docs/capture_replay.py).

## Contents

- [Overview](#overview)
- [Demo result](#demo-result)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Tests](#tests)
- [Project layout](#project-layout)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [License](#license)

## Overview

Two controllers run on the same layout, seed, and sensor noise. The platform records each run, computes navigation metrics, and reports whether the candidate improved, stayed unchanged, or regressed against the baseline.

## Demo result

Warehouse layout, five matched seeds (42 to 46):

| Controller | Speed cap | Goal reached | Collisions | Min. clearance |
|---|---|---|---|---|
| Baseline | 0.45 m/s | 5 / 5 | 0 | Positive |
| Candidate | 0.85 m/s | 0 / 5 | 5 to 10 | Negative (penetration) |

The candidate is deliberately faster. The result shows that the pipeline detects and explains a regression at that speed. It is not evidence about a real robot.

[Download the measured runs](docs/warehouse.csv). The separate baseline comparator uses seeded bootstrap sampling. A zero baseline makes percentage change undefined, so the comparator checks whether the intervals separate and reports the direction of change.

## How it works

Each pair runs two controllers on the same layout and seed:

1. A* plans a path on a known map.
2. A waypoint controller follows the path.
3. A simulated 48-beam LiDAR supports obstacle avoidance and analysis.
4. Metrics are computed from the trajectory: goal reached, time to goal, path length, collisions, and minimum clearance.
5. Results are summarized per session with a verdict for each metric.

Each run saves its metrics, trajectory, LiDAR data, configuration, and seed, so results can be reproduced.

## Quick start

### Windows

```bat
run_demo.bat        :: Studio at http://127.0.0.1:8510
run_benchmark.bat   :: five default pairs, no UI
```

See `START_HERE.md` for setup from scratch.

### Linux or WSL

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-studio.txt

python -m streamlit run studio.py --server.port 8510   # Studio UI
python mission.py --benchmark                          # five pairs, no UI
```

## Tests

```bash
pip install -r requirements.txt scikit-learn
pytest -q
```

Windows, Python 3.11, `python -m pytest -q` recorded 154 passes and 3 skips. Optional integrations depend on the local environment.

## Project layout

| Folder | Contents |
|---|---|
| `adapters/` | Simulator interface, 2D simulator, Gazebo adapter (not end-to-end tested) |
| `recording/` | Bag recorder and deterministic replayer |
| `metrics/` | Navigation metrics and baseline comparator |
| `orchestrator/` | Suite runner for YAML scenarios |
| `ml/` | Exploratory ML modules |
| `mission.py` | Paired experiments and benchmark |
| `studio.py` | Streamlit interface |
| `reporting/` | Command-line report and pull-request comment |
| `scenarios/` | YAML scenario and suite definitions |
| `tests/` | Unit, ML, and integration tests |
| `docs/` | Architecture, metrics, positioning, ML results |
| `results/` | Demo sessions and run outputs |

## Limitations

- **No Gazebo validation.** The Gazebo adapter is tested with stubs only. No recorded Gazebo or TurtleBot3 run exists yet.
- **No physical data.** Sim-to-real results are synthetic only.
- **ML results are incomplete.** `docs/ml_results.md` still has template placeholders. The ML modules are exploratory and not validated as fault detectors.
- **Simplified physics.** Obstacles are axis-aligned boxes and disks. Collisions do not produce a physical response.
- **Narrow sample.** Results apply only to the layouts and seeds tested.
- **Missing files.** The archive does not include Docker or a `LICENSE` file.

## Roadmap

1. Complete the ML results tables from real test output.
2. Record one Gazebo and TurtleBot3 run with the Humble-compatible Gazebo version.
3. Confirm deterministic replay on real bag files.
4. Add real robot data, if a partner provides it.

## Positioning

Related projects include RobotCI, the ROS 2 Reliability Testbench, and RoSi. See `docs/positioning.md` for the differences.

## License

The package metadata declares MIT. A standalone license file is absent.
