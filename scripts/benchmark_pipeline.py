"""Benchmark the CaptureIQ3D analysis pipeline on a demo dataset.

Measures the real, CPU-only pipeline (no mocks) and compares the greedy
coverage selection against two fixed baselines of the same subset size:

1. Random subset (average over seeded trials).
2. Quality-only subset (top-N by measured contrast score).

The metric is *verified-edge coverage*: the fraction of geometrically
verified image pairs whose two endpoints are both selected.  This is a
connectivity heuristic, not a reconstruction guarantee.

Usage:
    python scripts/benchmark_pipeline.py --dataset demo_project --output benchmarks/synthetic.json
    python scripts/benchmark_pipeline.py --dataset demo_portrait --output benchmarks/portrait.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from typing import Dict, List, Optional

# Ensure the source tree is importable when running from a checkout.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from captureiq import __version__  # noqa: E402
from captureiq.backend.image_quality import ImageQualityAnalyzer  # noqa: E402
from captureiq.core.config import AppConfig  # noqa: E402
from captureiq.core.database import AnalysisDB  # noqa: E402
from captureiq.core.pipeline import AnalysisPipeline  # noqa: E402


def _edge_coverage(valid_edges: List[tuple], selected: set[str]) -> float:
    if not valid_edges:
        return 0.0
    covered = sum(1 for e in valid_edges if e[2] in selected and e[3] in selected)
    return covered / len(valid_edges)


def _random_baseline(
    images: List[str], valid_edges: List[tuple], k: int, trials: int, seed: int
) -> Dict[str, float]:
    if k <= 0:
        return {"mean": 0.0, "min": 0.0, "max": 0.0}
    rng = random.Random(seed)
    values = []
    for _ in range(trials):
        selected = set(rng.sample(images, min(k, len(images))))
        values.append(_edge_coverage(valid_edges, selected))
    return {
        "mean": round(sum(values) / len(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "trials": trials,
    }


def _quality_baseline(
    dataset_dir: str, images: List[str], valid_edges: List[tuple], k: int
) -> Dict[str, object]:
    analyzer = ImageQualityAnalyzer()
    scores = []
    for name in images:
        path = os.path.join(dataset_dir, name)
        try:
            info = analyzer.analyze_file(path)
            scores.append((name, float(info.contrast_score or 0.0)))
        except Exception:
            scores.append((name, 0.0))
    ranked = sorted(scores, key=lambda item: (-item[1], item[0]))
    selected = {name for name, _ in ranked[:k]}
    return {
        "mean": round(_edge_coverage(valid_edges, selected), 4),
        "selected": sorted(selected),
        "criterion": "top-N by normalised contrast score (ImageQualityAnalyzer.contrast_score)",
    }


def benchmark(
    dataset_dir: str,
    detector: str = "SIFT",
    n_features: int = 1000,
    min_inliers: int = 8,
    random_trials: int = 200,
    random_seed: int = 2026,
) -> dict:
    dataset_dir = os.path.abspath(dataset_dir)
    if not os.path.isdir(os.path.join(dataset_dir, "images")):
        raise SystemExit(f"Dataset has no images/ directory: {dataset_dir}")

    tmp = tempfile.mkdtemp(prefix="captureiq_bench_")
    db_path = os.path.join(tmp, "bench.db")
    stage_marks: Dict[str, List[float]] = {}

    def progress(_pct: float, message: str) -> None:
        for prefix in (
            "Quality analysis",
            "Feature extraction",
            "Matching pair",
            "Building coverage graph",
            "Selecting subset",
            "Saving results",
        ):
            if message.startswith(prefix):
                stage_marks.setdefault(prefix, [time.perf_counter(), time.perf_counter()])
                stage_marks[prefix][1] = time.perf_counter()

    config = AppConfig()
    config.detector_type = detector.upper()
    config.sift_params.n_features = n_features
    config.orb_params.n_features = n_features
    config.matching.min_inlier_count = min_inliers

    db = AnalysisDB(db_path)
    try:
        tracemalloc.start()
        started = time.perf_counter()
        outcome = AnalysisPipeline(db, config=config, progress=progress).run("bench_session", dataset_dir)
        elapsed = time.perf_counter() - started
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        images = [row[2] for row in db.get_session_images("bench_session")]
        pairs = db.get_session_pairs("bench_session")
        valid_edges = [p for p in pairs if p[6]]
        selected = set(db.get_session_selection("bench_session"))
    finally:
        db.close()
        shutil.rmtree(tmp, ignore_errors=True)

    stage_seconds = {
        prefix: round(marks[1] - marks[0], 4)
        for prefix, marks in stage_marks.items()
        if marks[1] >= marks[0]
    }

    try:
        import cv2
        import numpy
        import PIL

        versions = {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": numpy.__version__,
            "pillow": PIL.__version__,
        }
    except Exception:
        versions = {"python": platform.python_version()}

    return {
        "tool": "CaptureIQ3D",
        "version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_dir,
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "versions": versions,
        },
        "config": {
            "detector": detector.upper(),
            "n_features": n_features,
            "min_inliers": min_inliers,
        },
        "measured": {
            "image_count": len(images),
            "pairs_attempted": len(pairs),
            "valid_pairs": len(valid_edges),
            "selected_count": len(selected),
            "elapsed_seconds": round(elapsed, 3),
            "peak_traced_memory_mb": round(peak / (1024 * 1024), 2),
            "stage_seconds": stage_seconds,
            "greedy_edge_coverage": round(_edge_coverage(valid_edges, selected), 4),
        },
        "baselines": {
            "random_same_size": _random_baseline(
                images, valid_edges, len(selected), random_trials, random_seed
            ),
            "quality_only_same_size": _quality_baseline(dataset_dir, images, valid_edges, len(selected)),
        },
        "honesty_notes": [
            "Coverage is verified feature-match connectivity, not guaranteed reconstruction success.",
            "Derived/synthetic demo views have no camera poses or ground-truth geometry.",
            "Random baseline uses a fixed seed; quality baseline uses measured contrast only.",
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="demo_project")
    parser.add_argument("--output", default="benchmarks/synthetic.json")
    parser.add_argument("--detector", choices=["SIFT", "ORB", "sift", "orb"], default="SIFT")
    parser.add_argument("--features", type=int, default=1000)
    parser.add_argument("--min-inliers", type=int, default=8)
    parser.add_argument("--random-trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    result = benchmark(
        args.dataset,
        detector=args.detector,
        n_features=args.features,
        min_inliers=args.min_inliers,
        random_trials=args.random_trials,
        random_seed=args.seed,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    measured = result["measured"]
    print(
        f"{measured['image_count']} images, {measured['valid_pairs']}/{measured['pairs_attempted']} valid pairs, "
        f"{measured['selected_count']} selected, {measured['elapsed_seconds']}s"
    )
    print(
        f"edge coverage: greedy={measured['greedy_edge_coverage']:.4f} "
        f"random={result['baselines']['random_same_size']['mean']:.4f} "
        f"quality-only={result['baselines']['quality_only_same_size']['mean']:.4f}"
    )
    print(f"Wrote {os.path.abspath(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
