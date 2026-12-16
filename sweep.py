"""Repeatable paired speed sweep in the lightweight 2D simulator."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np

from mission import simulate, experiment


def paired(reference, candidate):
    if not reference or reference.keys() != candidate.keys():
        raise ValueError("Require the same nonempty set of seeds")
    delta = np.array([int(candidate[s]["success"])-int(reference[s]["success"])
                      for s in sorted(reference)])
    wins, losses = int(sum(delta > 0)), int(sum(delta < 0))
    n = wins + losses
    p = min(1., 2*sum(math.comb(n, k) for k in range(min(wins, losses)+1))/2**n)
    rng = np.random.default_rng(113)
    means = rng.choice(delta, (5000, len(delta))).mean(axis=1)
    return dict(delta=float(delta.mean()), ci95=np.quantile(means, [.025, .975]).tolist(),
                wins=wins, losses=losses, sign_p=p)


def sweep(root, count):
    if count < 2:
        raise ValueError("Use at least two seeds")
    root.mkdir(exist_ok=False, parents=True)
    runs, summary = [], []
    replay = None
    report = ["# Lightweight 2D speed sweep", "",
              "Each row compares the same layout and seeds with 0.45 m/s. Contact is geometric overlap.",
              "", "| Layout | m/s | Clean goals | Contacts | Paired change | Exact p |",
              "|---|---:|---:|---:|---:|---:|"]
    for layout in ("Warehouse", "Pillars", "Offset gate"):
        for speed in (.45, .65, .85):
            batch = {}
            for seed in range(42, 42+count):
                result = simulate(layout, seed, speed, .01, str(speed),
                                  root/"runs"/layout/str(speed)/str(seed))
                metrics = result["metrics"]
                batch[seed] = metrics
                runs.append(dict(layout=layout, speed=speed, **metrics))
            if speed == .45:
                baseline = batch
            stats = paired(baseline, batch)
            successes = sum(int(x["success"]) for x in batch.values())
            contacts = sum(x["collision_count"] for x in batch.values())
            summary.append(dict(layout=layout, speed=speed, seeds=count,
                                successes=successes, contacts=contacts, **stats))
            report.append(f"| {layout} | {speed} | {successes}/{count} | {contacts} | "
                          f"{stats['delta']:+.0%} | {stats['sign_p']:.4f} |")
            if not replay and stats["losses"]:
                seed = next(s for s in batch if baseline[s]["success"] and not batch[s]["success"])
                replay = experiment(name=layout, seed=seed, b=speed, root=root)
    if replay:
        report.extend(["", f"First paired loss replay in the artifact: {replay.name}/report.html"])
    with (root/"runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=runs[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(runs)
    (root/"paired.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    (root/"trend.md").write_text("\n".join(report)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/sweep"))
    p.add_argument("--seeds", type=int, default=10)
    args = p.parse_args()
    sweep(args.out, args.seeds)
