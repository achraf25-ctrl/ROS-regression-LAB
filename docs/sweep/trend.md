# Lightweight 2D speed sweep

Each row compares the same layout and seeds with 0.45 m/s. Contact is geometric overlap.

| Layout | m/s | Clean goals | Contacts | Paired change | Exact p |
|---|---:|---:|---:|---:|---:|
| Warehouse | 0.45 | 10/10 | 0 | +0% | 1.0000 |
| Warehouse | 0.65 | 10/10 | 0 | +0% | 1.0000 |
| Warehouse | 0.85 | 0/10 | 65 | -100% | 0.0020 |
| Pillars | 0.45 | 10/10 | 0 | +0% | 1.0000 |
| Pillars | 0.65 | 10/10 | 0 | +0% | 1.0000 |
| Pillars | 0.85 | 10/10 | 0 | +0% | 1.0000 |
| Offset gate | 0.45 | 10/10 | 0 | +0% | 1.0000 |
| Offset gate | 0.65 | 10/10 | 0 | +0% | 1.0000 |
| Offset gate | 0.85 | 10/10 | 0 | +0% | 1.0000 |

Run `python sweep.py --seeds 10` to regenerate the [trials](runs.csv), [paired statistics](paired.json) and first loss replay. CI uses five seeds and uploads the replay. Warehouse lost all ten clean completions at 0.85 m/s relative to 0.45. The two-sided paired sign tests are exploratory without multiple comparison correction. These are lightweight simulations. They do not estimate Nav2 collision risk.
