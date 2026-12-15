# Metric Definitions

This document defines every metric computed by the platform, including exact formulas, tolerances, and edge cases.

## Navigation Metrics

All navigation metrics are computed from ROS 2 bags containing at minimum:
- `/odom` (nav_msgs/msg/Odometry) - robot pose and velocity
- `/scan` (sensor_msgs/msg/LaserScan) - obstacle distances

### goal_reached

**Definition**: Whether the robot's base link reached the goal position within tolerance.

**Formula**:
```
goal_reached = min_t ||position(t) - goal_position||₂ ≤ goal_tolerance
```

**Parameters**:
- `goal_tolerance`: 0.5 m (default, configurable in MetricConfig)
- `goal_position`: (x, y) from scenario YAML `goal_pose`

**Edge Cases**:
- No odometry messages → `False`
- Goal reached multiple times → `True` (first time counts)
- Robot reaches goal then leaves → `True` (reached at least once)

**Unit Test**: Synthetic trajectory with known positions at timestamps [0, 1, 2, 3]s:
- Positions: (0,0), (1,0), (2,0), (3,0)
- Goal: (2.5, 0), tolerance: 0.5
- Expected: `True` (distance at t=2 is 0.5, at t=3 is 0.5)

### time_to_goal

**Definition**: Time from start to first goal reach in seconds.

**Formula**:
```
time_to_goal = min{t | ||position(t) - goal_position||₂ ≤ goal_tolerance} - t_start
```

**Returns**: Float seconds, or `None` if goal not reached.

**Parameters**:
- Same `goal_tolerance` and `goal_position` as `goal_reached`
- `t_start`: timestamp of first odometry message

**Edge Cases**:
- Goal never reached → `None`
- Goal reached at first odom message → 0.0
- Multiple odom messages at same timestamp → uses first

**Unit Test**: Same trajectory as above, timestamps in nanoseconds:
- t = [0, 1e9, 2e9, 3e9]
- Goal reached at t=2e9 (position (2,0), dist=0.5)
- Expected: 2.0 seconds

### path_length

**Definition**: Total Euclidean path length traveled in meters.

**Formula**:
```
path_length = Σᵢ ||position(i+1) - position(i)||₂
```
Sum over consecutive odometry positions.

**Parameters**: None (uses all odometry messages in bag)

**Edge Cases**:
- 0 or 1 odometry message → 0.0
- Duplicate positions → adds 0.0
- Non-monotonic timestamps → still sums consecutive positions in bag order

**Unit Test**: Positions: (0,0), (3,0), (3,4)
- Segment 1: 3.0 m
- Segment 2: 4.0 m
- Expected: 7.0 m

### collision_count

**Definition**: Number of distinct collision events detected from laser scan.

**Algorithm**:
1. For each laser scan, compute `min_valid_range = min(r for r in ranges if 0 < r < inf and not isnan(r))`
2. Track state: `in_collision = False`
3. On each scan:
   - If `min_valid_range < collision_distance` and not `in_collision`: `collision_count += 1`, `in_collision = True`
   - If `min_valid_range ≥ collision_distance`: `in_collision = False`

**Parameters**:
- `collision_distance`: 0.3 m (default, configurable in MetricConfig)

**Edge Cases**:
- No laser scans → 0
- All ranges inf/nan → 0 (no valid data)
- Continuous contact → counts as 1 collision (state machine)
- Rapid in/out → each transition counts

**Unit Test**: Scan sequence with min ranges: [1.0, 0.5, 0.2, 0.2, 0.5, 1.0], threshold=0.3
- t=0: 1.0 > 0.3, not in collision
- t=1: 0.5 > 0.3, not in collision
- t=2: 0.2 < 0.3, not in collision → COLLISION (count=1)
- t=3: 0.2 < 0.3, in collision → no change
- t=4: 0.5 > 0.3, in collision → EXIT
- t=5: 1.0 > 0.3, not in collision
- Expected: 1 collision

### min_obstacle_distance

**Definition**: Minimum valid laser range reading across entire run.

**Formula**:
```
min_obstacle_distance = min_{t, r ∈ ranges(t)} r
where r > 0 and r < inf and not isnan(r)
```

**Returns**: Float meters, or `inf` if no valid scan data.

**Edge Cases**:
- No laser scans → `inf`
- All ranges invalid → `inf`
- Single valid reading → that value

**Unit Test**: Scans with ranges:
- Scan 1: [1.0, 2.0, 0.5]
- Scan 2: [0.3, 1.5, inf, nan]
- Valid: 1.0, 2.0, 0.5, 0.3, 1.5
- Expected: 0.3

### success (Composite)

**Definition**: Overall navigation success.

**Formula**:
```
success = goal_reached AND collision_count == 0
```

**Returns**: Boolean.

**Note**: This is the primary pass/fail metric for CI.

## Comparator Metrics

The comparator operates on distributions of the above metrics across multiple runs (seeds).

### Bootstrap 95% Confidence Interval

For each metric, compute 95% CI using bootstrap resampling (10,000 samples by default).

**Algorithm**:
```
For b in 1..n_bootstrap:
    sample = random choice with replacement from metric_values
    bootstrap_means[b] = mean(sample)
CI = [percentile(bootstrap_means, 2.5), percentile(bootstrap_means, 97.5)]
```

### Regression Classification

Per-metric thresholds defined in `MetricThreshold`:

| Metric | Higher Better? | Regression Threshold | Improvement Threshold |
|--------|---------------|---------------------|----------------------|
| time_to_goal | No | +10% | -10% |
| path_length | No | +15% | -15% |
| collision_count | No | +50% | -50% |
| min_obstacle_distance | Yes | -20% | +20% |
| goal_reached (rate) | Yes | -10% | +10% |
| success (rate) | Yes | -10% | +10% |

**Decision Rule** (for continuous metrics where lower is better):
- Compute candidate 95% CI: [cand_low, cand_high]
- Compute baseline 95% CI: [base_low, base_high]
- **REGRESSED** if `cand_low > base_high` AND relative_change ≥ regression_threshold
- **IMPROVED** if `cand_high < base_low` AND relative_change ≤ improvement_threshold
- **UNCHANGED** otherwise

For boolean metrics (rates), uses relative change in rate directly.

### Overall Regression

A scenario has an overall regression if **any** metric is REGRESSED.

## Perception Metrics (Phase 6 - Planned)

### mAP (mean Average Precision)

**Definition**: mAP@0.5:0.95 for object detection against simulator ground truth.

**Data Source**: Simulator provides ground truth bounding boxes (Gazebo sensors or custom plugin).

**Formula**: Standard COCO mAP.

### IoU (Intersection over Union)

**Definition**: Mean IoU between predicted and ground truth masks/boxes.

### Distribution Shift

**Definition**: Maximum Mean Discrepancy (MMD) between embedding distributions of current run vs baseline run.

**Embedding Source**: Pre-trained detector backbone (e.g., YOLOv8 backbone) on camera images.

**Threshold**: Flag if MMD > baseline_MMD + 2*baseline_std.

## Tolerance Summary

| Metric | Tolerance/Threshold | Unit |
|--------|---------------------|------|
| goal_tolerance | 0.5 | m |
| collision_distance | 0.3 | m |
| time_to_goal regression | +10% | % |
| path_length regression | +15% | % |
| collision_count regression | +50% | % |
| min_obstacle_distance regression | -20% | % |
| success rate regression | -10% | % |
| bootstrap CI level | 95% | - |
| bootstrap samples | 10,000 | - |
| min runs for comparison | 5 | runs |

## Edge Case Handling

| Situation | Handling |
|-----------|----------|
| Empty bag | All metrics return defaults (False, None, 0.0, 0, inf, False) |
| Missing /odom | goal_reached=False, time_to_goal=None, path_length=0.0 |
| Missing /scan | collision_count=0, min_obstacle_distance=inf |
| Non-finite values in data | Filtered out (inf, nan excluded) |
| Single odom message | path_length=0.0, goal_reached checked against that pose |
| Timestamp not monotonic | Messages processed in bag order (timestamp order) |
| Multiple robots | Not supported (single robot assumption) |