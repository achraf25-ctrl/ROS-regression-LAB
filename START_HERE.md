# ROS Regression Lab | Mission Studio

## Windows quick start

1. Extract this folder to D: separately from the original repository. The included five-pair Warehouse report opens offline in a browser under results/studio.
2. Double-click run_demo.bat. It uses .venv in this folder or the existing D:\ROS regression LAB\.venv. Open http://127.0.0.1:8510. Leave the console open. Ctrl+C stops the server.
3. Click Restart then Play. Switch between seeds 42–46. Under Mission setup choose a layout, two speed limits and a paired run count. Click Run comparison. Use Saved session to revisit experiments. Results persist on disk. Run_benchmark.bat runs five default pairs without a UI. Reload Streamlit to see new sessions.

If the existing environment is unavailable, run in this extracted directory in PowerShell with Python 3.11 installed:

    New-Item -ItemType Directory -Force -Path .\temp
    $env:TEMP = $env:TMP = (Resolve-Path .\temp).Path
    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements-studio.txt --no-cache-dir
    .\run_demo.bat

The Studio dependencies cover the UI and simulation. Original tests require the additional project development and ML dependencies. Keep disk space available for Windows itself. The archive preserves the supplied source and two original demo folders. The Windows launchers were prepared on Linux. No virtual environment is included.

## Demonstration

Show the trajectories in Warehouse at 2× speed. At seed 42 the faster controller misses a turn and times out. Switch to A/B comparison to show the five paired outcomes. Switch to ML analysis for exploratory failure grouping. Export HTML to share replay, CSV for run summaries or JSON for telemetry. Open the exported HTML directly to print the selected view to PDF.

## Measurement limits

The studio runs a numerical 2D model with a circular 0.18 m footprint, static boxes aligned with the axes and disks, 0.1 s ticks, 0.2 m goal tolerance and a 40 s timeout. A* uses a known map with 0.15 m extra planning margin. Speed caps are commands, not measured averages. The controller tracks waypoints. Simulated LiDAR has 48 rays and is for analysis only. No physical collision response is applied. Contact means entry into a sampled overlap episode. Negative gap means penetration. A failed run may continue through obstacles. The last state has no scan. Seed changes perturb selected layouts and sensor noise. An open floor stays empty.

The two profiles share layout and seed. Results describe this sample only. The Studio uses paired summaries rather than the legacy bootstrap comparator. The Isolation Forest threshold uses training data and is exploratory, not a validated fault detector. Speed changes alone may trigger flags. K-means runs only on enough distinct failed trajectories. The other ML modules remain standalone. No hardware or Gazebo validation is claimed.

## Existing workflow

The original Streamlit view remains at dashboard/app.py. New Studio records are also readable there. It uses the original run-record format, whereas Studio lists only complete session.json experiments. Run python -m orchestrator.runner scenarios/suite_configs/local.yaml to test the separate YAML runner. Use axis-aligned objects in lightweight scenarios. The legacy Gazebo adapter and original documentation are retained. Gazebo integration needs a compatible external ROS environment. The uploaded archive omitted Docker, CI and Git metadata. Do not replace your entire repository with this folder.
