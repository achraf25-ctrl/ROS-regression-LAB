import json
import uuid
import time
from datetime import datetime
from pathlib import Path

from adapters.lightweight import LightweightAdapter
from adapters.base import load_scenario_config

scenario = load_scenario_config(
    Path("scenarios/simple_navigation.yaml")
)

adapter = LightweightAdapter()

run_id = "demo_" + uuid.uuid4().hex[:8]
output = Path("results") / run_id
output.mkdir(parents=True, exist_ok=True)

print("Starting simulation...")
print("Scenario:", scenario.name)
print("Seed:", scenario.seed)

start = time.time()

try:
    result = adapter.run(scenario, output)

    if not result.success or not result.metrics_path:
        raise RuntimeError(result.error_message or "Simulation failed")

    metrics = json.loads(
        Path(result.metrics_path).read_text()
    )

    record = {
        "run_id": run_id,
        "scenario_name": scenario.name,
        "seed": scenario.seed,
        "timestamp": datetime.now().isoformat(),
        "success": metrics["success"],
        "duration_sec": time.time() - start,
        "metrics": metrics,
        "bag_path": None,
        "provenance": "LIGHTWEIGHT_2D_SIMULATOR"
    }

    (output / "run_record.json").write_text(
        json.dumps(record, indent=2)
    )

    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )

    print("\n===== SIMULATION RESULTS =====")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nResults saved in:", output)

finally:
    adapter.cleanup()
