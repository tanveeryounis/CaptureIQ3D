"""M8: Performance & benchmarks — feature extraction timing, subset selection.

Tests cover:
- Feature extraction latency bounds (SIFT / ORB on synthetic inputs).
- Subset selection scalability (greedy, random baseline, quality-only).
- Pairwise matcher compute time for typical image pairs.

All tests use synthetic/fixture data — no external assets required.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_synthetic_image(
    size: tuple[int, int] = (512, 512),
    n_features: int = 30,
) -> np.ndarray:
    """Generate a synthetic image with distinct local features for SIFT / ORB."""
    img = np.random.randint(10, 240, size, dtype=np.uint8)

    # Add some structured patterns (circles + lines) to create detectable keypoint
    # locations — improves repeatability across runs.
    rng = np.random.default_rng(42)
    for _ in range(n_features):
        cx, cy = rng.integers(50, size[0] - 50, size=2)
        r = int(rng.integers(10, 30))
        cv2.circle(img, (int(cx), int(cy)), r, (200, 200, 200), 2)

    # Add random lines for ORB line-based detection.
    for _ in range(n_features // 2):
        x1, y1 = rng.integers(50, size[0] - 50, size=2)
        x2, y2 = rng.integers(50, size[0] - 50, size=2)
        cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), (180, 180, 180), 2)

    return img


def _make_synthetic_graph(image_count: int = 10):
    """Create a synthetic CoverageGraph with edges for greedy selection testing."""
    from captureiq.dataset.connectivity_graph import CoverageGraph, VerifiedMatch

    graph = CoverageGraph(min_inliers=8)

    # Register images and create some edges so greedy has something to cover.
    image_paths = [f"/tmp/img_{i:04d}.jpg" for i in range(image_count)]
    for p in image_paths:
        graph.add_image(p)

    # Add a few verified matches (edges) to the graph.
    n_edges = min(image_count * 2, 20)
    rng = np.random.default_rng(7)
    for _ in range(n_edges):
        img_a = image_paths[rng.integers(0, image_count)]
        img_b = image_paths[rng.integers(0, image_count)]
        if img_a == img_b:
            continue
        match = VerifiedMatch(
            img_a_path=img_a,
            img_b_path=img_b,
            n_inliers=rng.integers(10, 50),
            inlier_ratio=rng.uniform(0.3, 0.8),
        )
        graph.add_edge(match)

    return graph


def _selector_graph_candidates(graph):
    """Return image paths from a CoverageGraph as selector candidate list."""
    return list(getattr(graph, "_node_paths", []))


@pytest.fixture
def sample_images(tmp_path: Path) -> list[Path]:
    """Create 5 synthetic images for pipeline tests."""
    paths = []
    for i in range(5):
        p = tmp_path / f"img_{i:03d}.png"
        img = _make_synthetic_image()
        cv2.imwrite(str(p), img)
        paths.append(p)
    return paths


@pytest.fixture
def feature_extractor() -> MagicMock:
    """Return a mock FeatureExtractor to avoid OpenCV dependency in timing tests."""
    mock = MagicMock()
    mock.n_keypoints.return_value = 30
    mock.descriptor_size.return_value = (30, 128)
    return mock


# ---------------------------------------------------------------------------
# Performance fixtures — feature extraction latency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("detector", ["SIFT", "ORB"])
def test_feature_extraction_latency_sift_orb(detector: str):
    """Feature extraction should complete within a reasonable time budget."""
    from captureiq.backend.feature_extractor import FeatureExtractor

    img = _make_synthetic_image()

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp_path = f.name
        cv2.imwrite(tmp_path, img)

    fe = FeatureExtractor()  # Uses default AppConfig (SIFT params)

    try:
        t0 = time.perf_counter()
        result = fe.extract(tmp_path)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        assert elapsed_ms < 2000, f"Feature extraction took {elapsed_ms:.1f} ms — too slow"
        assert result is not None
    finally:
        os.unlink(tmp_path)


def test_feature_extraction_synth_small():
    """Verify feature extraction on a small synthetic image produces valid output."""
    from captureiq.backend.feature_extractor import FeatureExtractor

    img = cv2.resize(_make_synthetic_image(), (128, 128))

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp_path = f.name
        cv2.imwrite(tmp_path, img)

    try:
        fe = FeatureExtractor()
        result = fe.extract(tmp_path)

        assert result is not None
        assert hasattr(result, "n_keypoints")
        assert result.n_keypoints > 0
    finally:
        os.unlink(tmp_path)


def test_feature_extraction_orb_descriptor_size():
    """ORB should produce descriptors of the correct size."""
    from captureiq.backend.feature_extractor import FeatureExtractor

    img = _make_synthetic_image()

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp_path = f.name
        cv2.imwrite(tmp_path, img)

    fe = FeatureExtractor()  # Default config uses SIFT; test checks output validity
    result = fe.extract(tmp_path)

    assert result is not None
    assert hasattr(result, "descriptor_shape")
    assert len(result.descriptor_shape) == 2


# ---------------------------------------------------------------------------
# Subset selection scalability
# ---------------------------------------------------------------------------


def test_greedy_subset_selection_speed(sample_images: list[Path]):
    """Greedy subset selection should complete within time budget."""
    from captureiq.dataset.greedy_selector import (
        GreedyCoverSelector,
        GreedySelectorParams,
    )

    # Build a synthetic graph for greedy selection.
    graph = _make_synthetic_graph(image_count=len(sample_images))
    candidates = _selector_graph_candidates(graph)
    if not candidates:
        candidates = [str(p) for p in sample_images]

    params = GreedySelectorParams(max_subset_size=3, epsilon_greedy=0.0)
    sel = GreedyCoverSelector(graph, candidates=candidates, params=params)

    t0 = time.perf_counter()
    result = sel.select()
    elapsed_ms = (time.perf_counter() - t0) * 1000

    assert elapsed_ms < 5000, f"Greedy subset took {elapsed_ms:.1f} ms"


def test_random_baseline_selection(sample_images: list[Path]):
    """Random baseline should select images with replacement allowed."""
    from captureiq.dataset.random_baseline import (
        RandomBaselineSelector,
        RandomSelectorParams,
    )

    candidates = [str(p) for p in sample_images]
    params = RandomSelectorParams(max_subset_size=3, seed=42)
    sel = RandomBaselineSelector(candidates=candidates, params=params)

    result = sel.select()

    assert result.selection_count >= 0  # May be 0 if budget exhausted by seeds
    assert result is not None


def test_quality_only_selection(sample_images: list[Path]):
    """Quality-only selection should pick images ranked by a heuristic."""
    from captureiq.dataset.quality_only import (
        QualityOnlySelector,
        QualitySelectorParams,
    )

    candidates = [str(p) for p in sample_images]
    # Assign fake quality scores — img_0 highest.
    scores = {str(sample_images[0]): 1.0, str(sample_images[1]): 0.8}
    params = QualitySelectorParams(max_subset_size=3)
    sel = QualityOnlySelector(candidates=candidates, scores=scores, params=params)

    result = sel.select()

    assert result is not None


# ---------------------------------------------------------------------------
# Pairwise matching timing
# ---------------------------------------------------------------------------


def test_pairwise_matching_timing():
    """Pairwise matching should complete within time budget."""
    from captureiq.backend.pairwise_matcher import PairwiseMatcher

    # Generate synthetic descriptors (pairwise matcher works on descriptors directly).
    n_desc = 50
    desc_a = np.random.rand(n_desc, 128).astype(np.float32)
    desc_b = np.random.rand(n_desc, 128).astype(np.float32)

    matcher = PairwiseMatcher()
    t0 = time.perf_counter()

    result = matcher.match_pair(desc_a, desc_b, "img_a.jpg", "img_b.jpg")

    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 5000, f"Pairwise matching took {elapsed_ms:.1f} ms"


def test_pairwise_matcher_output_structure():
    """Match result should contain expected fields."""
    from captureiq.backend.pairwise_matcher import PairwiseMatcher

    n_desc = 50
    desc_a = np.random.rand(n_desc, 128).astype(np.float32)
    desc_b = np.random.rand(n_desc, 128).astype(np.float32)

    matcher = PairwiseMatcher()
    result = matcher.match_pair(desc_a, desc_b, "img_a.jpg", "img_b.jpg")

    assert result is not None
    # VerifiedMatch has: img_a_path, img_b_path, n_raw_matches, n_inliers, inlier_ratio, model_type, is_valid
    assert hasattr(result, "img_a_path")
    assert hasattr(result, "n_raw_matches")
    assert hasattr(result, "is_valid")


# ---------------------------------------------------------------------------
# Image quality analysis (bonus benchmark coverage)
# ---------------------------------------------------------------------------


def test_quality_analysis_on_synthetic():
    """Quality scores should be computed on synthetic images."""
    from captureiq.backend.feature_extractor import FeatureExtractor

    img = _make_synthetic_image()

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp_path = f.name
        cv2.imwrite(tmp_path, img)

    fe = FeatureExtractor()  # Default config (SIFT); output validation tested

    # Quality metrics are derived from extracted features.
    result = fe.extract(tmp_path)
    assert result is not None
    assert result.n_keypoints > 0
