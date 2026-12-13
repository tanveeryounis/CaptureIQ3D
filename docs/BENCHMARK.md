# CaptureIQ3D — Benchmarks and Measured Results

This document records the measured benchmark results for the 0.1.0
release. All numbers come from the real CPU-only pipeline
(`scripts/benchmark_pipeline.py`) on the bundled synthetic datasets. Full
machine-readable results are in `benchmarks/synthetic.json`,
`benchmarks/portrait.json`, and `benchmarks/mixed.json`.

## Datasets

| Dataset | Generator command | Images | Notes |
|---------|-------------------|--------|-------|
| `demo_project` (synthetic, seed 42) | `python scripts\generate_demo.py --output demo_project --scene synthetic --images 8 --seed 42` | 8 | 28/28 valid pairs |
| `demo_portrait` (portrait, seed 7) | `python scripts\generate_demo.py --output demo_portrait --scene portrait --images 6 --seed 7` | 6 | 15/15 valid pairs |
| `demo_mixed` (synthetic + 2 distractors, seed 123) | `python scripts\generate_demo.py --output demo_mixed --scene synthetic --images 8 --distractors 2 --seed 123` | 8 | 15/28 valid pairs; quality-only baseline selects distractors |

The mixed dataset deliberately contains high-contrast, feature-rich but
non-overlapping distractor views. This makes the baselines actually
differ, which is more honest than a fully connected dataset where all
selectors tie.

## Metric definition

Edge coverage is the fraction of **geometrically verified** image pairs
(for which the RANSAC inlier count met the minimum) whose two endpoint
images are both present in the selected subset. It measures
verified feature-match connectivity only; it is **not** a guarantee of
SfM/MVS reconstruction success.

## Measured results (Windows 11, Python 3.11, CPU-only)

### synthetic (seed 42, n=8, all 28 pairs valid)

| Metric | Value |
|--------|-------|
| images | 8 |
| pairs attempted / valid | 28 / 28 |
| selected count | 6 |
| elapsed time | 2.402 s |
| peak traced memory | 10.23 MB |
| greedy edge coverage | 0.5357 |
| random-k mean (200 trials) | 0.5357 |
| quality-only mean | 0.5357 |

All selectors tie on the fully connected synthetic dataset (the graph is
fully connected, so many subsets cover the same edge set).

### portrait (seed 7, n=6, all 15 pairs valid)

| Metric | Value |
|--------|-------|
| images | 6 |
| pairs attempted / valid | 15 / 15 |
| selected count | 5 |
| elapsed time | 1.304 s |
| peak traced memory | 10.23 MB |
| greedy edge coverage | 0.6667 |
| random-k mean (200 trials) | 0.6667 |
| quality-only mean | 0.6667 |

### mixed (seed 123, n=8, 2 distractors)

| Metric | Value |
|--------|-------|
| images | 8 |
| pairs attempted / valid | 28 / 15 |
| selected count | 5 |
| elapsed time | 1.871 s |
| peak traced memory | 10.23 MB |
| greedy edge coverage | 0.6667 |
| random-k mean (200 trials) | 0.3610 |
| quality-only mean | 0.2000 |

On the mixed dataset the greedy coverage selector (0.6667) clearly
outperforms the random baseline (0.3610) and the quality-only baseline
(0.2000): the quality-only baseline selects the high-contrast distractor
views, while greedy keeps the geometrically connected core.

## Reproduce

```powershell
python scripts\generate_demo.py --output demo_project --scene synthetic --images 8 --seed 42
python scripts\generate_demo.py --output demo_portrait --scene portrait --images 6 --seed 7
python scripts\generate_demo.py --output demo_mixed --scene synthetic --images 8 --distractors 2 --seed 123
python scripts\benchmark_pipeline.py --dataset demo_project --output benchmarks/synthetic.json
python scripts\benchmark_pipeline.py --dataset demo_portrait --output benchmarks/portrait.json
python scripts\benchmark_pipeline.py --dataset demo_mixed --output benchmarks/mixed.json
```

## Honest limitations

- Results were measured on one Windows 11 machine (18 logical CPUs);
  other machines may differ.
- Demo images are synthetic or derived; there is no ground-truth geometry.
- The random baseline uses a fixed seed (2026).
- Quality-only ranking uses measured contrast scores only.
- Edge coverage is a connectivity heuristic, not a reconstruction
  guarantee.
- The portrait dataset views are derived from a public-domain image, not
  real camera captures.
