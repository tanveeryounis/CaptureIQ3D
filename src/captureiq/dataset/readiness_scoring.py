"""Interpretable dataset readiness scoring.

Produces an evidence-backed score for each image (and overall), with:
- Configurable component weights (quality, connectivity, coverage)
- Evidence fields explaining the score
- Uncertainty/unknown flags when data is missing
- Acquisition recommendations for improving readiness
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ReadinessConfig:
    """Scoring weights and thresholds."""
    quality_weight: float = 0.4          # weight for image quality score (0-1)
    connectivity_weight: float = 0.35    # weight for edge-connectivity fraction (0-1)
    coverage_weight: float = 0.25        # weight for set-cover fraction (0-1)
    min_quality_threshold: float = 0.2   # below this: quality → unknown
    min_component_size: int = 3          # min component size to count as connected

@dataclass
class ImageReadinessScore:
    """Per-image readiness with evidence."""
    image_path: str
    overall_score: float         # 0-1 weighted composite
    quality_score: float         # original quality (0-1) or None if unknown
    connectivity_score: float    # fraction of edges connected to this node (0-1) or None
    coverage_contribution: float # marginal contribution to global coverage (0-1) or None
    uncertainty: bool = False
    missing_evidence: list[str] = field(default_factory=list)  # which fields unknown
    recommendations: list[str] = field(default_factory=list)   # actionable suggestions

@dataclass
class DatasetReadinessScore:
    """Aggregate dataset readiness."""
    mean_score: float            # weighted mean across all images (0-1)
    median_score: float          # robust central tendency
    std_dev: float               # spread of scores
    min_score: float             # worst case
    max_score: float             # best case
    coverage_fraction: float     # fraction of total edges covered by dataset
    component_count: int         # number of connected components in graph
    is_fully_connected: bool     # True iff single component containing all nodes
    unknown_image_count: int     # images with insufficient evidence for scoring
    readiness_label: str         # descriptive label


# ---------------------------------------------------------------------------
# Per-image scorer
# ---------------------------------------------------------------------------

def score_image_readiness(
    image_path: str,
    quality_score: Optional[float],
    connectivity_score: Optional[float],
    coverage_contribution: Optional[float],
    config: Optional[ReadinessConfig] = None,
) -> ImageReadinessScore:
    """Compute readiness for a single image.

    Parameters
    ----------
    image_path : str
        Path to the image file.
    quality_score : float | None
        Normalised quality score in [0, 1], or ``None`` if unknown.
    connectivity_score : float | None
        Fraction of edges incident to this image, normalised [0, 1], or ``None``.
    coverage_contribution : float | None
        Marginal edge-coverage contribution (e.g. from greedy selection), [0, 1] or ``None``.
    config : ReadinessConfig | None
        Scoring configuration (default weights used if ``None``).

    Returns
    -------
    ImageReadinessScore
    """
    if config is None:
        config = ReadinessConfig()

    missing_evidence: list[str] = []

    # Determine which evidence fields are available
    has_quality = quality_score is not None
    has_connectivity = connectivity_score is not None
    has_coverage = coverage_contribution is not None

    if not has_quality:
        missing_evidence.append("quality")
    if not has_connectivity:
        missing_evidence.append("connectivity")
    if not has_coverage:
        missing_evidence.append("coverage")

    # Apply quality threshold → mark uncertainty
    effective_quality = quality_score
    if has_quality and quality_score < config.min_quality_threshold:
        effective_quality = None  # treat as unknown

    # Compute weighted score only on available fields
    weights_total = 0.0
    score_sum = 0.0

    if has_quality and effective_quality is not None:
        weight = config.quality_weight
        score_sum += weight * quality_score
        weights_total += weight

    if has_connectivity:
        weight = config.connectivity_weight
        score_sum += weight * connectivity_score
        weights_total += weight

    if has_coverage:
        weight = config.coverage_weight
        score_sum += weight * coverage_contribution
        weights_total += weight

    overall = score_sum / weights_total if weights_total > 0 else 0.0

    # Normalise to [0, 1]
    overall = max(0.0, min(1.0, overall))

    uncertainty = not has_quality or (has_quality and effective_quality is None) or not has_connectivity

    # Build recommendations
    recommendations: list[str] = []
    if not has_quality or (has_quality and quality_score is not None and quality_score < config.min_quality_threshold):
        recommendations.append("Acquire or reprocess image to improve quality score")
    if not has_connectivity:
        recommendations.append("Verify camera overlap for connectivity assessment")
    if not has_coverage:
        recommendations.append("Run coverage analysis to assess contribution to global reconstruction")

    return ImageReadinessScore(
        image_path=image_path,
        overall_score=round(overall, 4),
        quality_score=quality_score if has_quality else None,
        connectivity_score=connectivity_score if has_connectivity else None,
        coverage_contribution=coverage_contribution if has_coverage else None,
        uncertainty=uncertainty,
        missing_evidence=missing_evidence,
        recommendations=recommendations,
    )


# ---------------------------------------------------------------------------
# Dataset-level scorer (bulk)
# ---------------------------------------------------------------------------

def score_dataset_readiness(
    image_scores: list[ImageReadinessScore],
    coverage_fraction: float = 0.0,
    component_count: int = 1,
    total_nodes: int = 0,
) -> DatasetReadinessScore:
    """Aggregate per-image scores into a dataset-level readiness report.

    Parameters
    ----------
    image_scores : list[ImageReadinessScore]
        Per-image readiness results (from ``score_image_readiness``).
    coverage_fraction : float
        Fraction of total edges covered by the selected subset [0, 1].
    component_count : int
        Number of connected components in the selection.
    total_nodes : int
        Total number of images in the source dataset.

    Returns
    -------
    DatasetReadinessScore
    """
    if not image_scores:
        return DatasetReadinessScore(
            mean_score=0.0,
            median_score=0.0,
            std_dev=0.0,
            min_score=0.0,
            max_score=0.0,
            coverage_fraction=coverage_fraction,
            component_count=component_count,
            is_fully_connected=False,
            unknown_image_count=0,
            readiness_label="insufficient_data",
        )

    scores = [s.overall_score for s in image_scores]
    mean_score = sum(scores) / len(scores)
    median_score = _median(scores)
    min_score = min(scores)
    max_score = max(scores)

    # Standard deviation (population)
    variance = sum((s - mean_score) ** 2 for s in scores) / len(scores) if len(scores) > 0 else 0.0
    std_dev = math.sqrt(variance)

    unknown_count = sum(
        1
        for s in image_scores
        if s.uncertainty or s.quality_score is None or s.connectivity_score is None
    )
    is_fully_connected = (component_count == 1 and total_nodes > 0)

    # Descriptive readiness label
    readiness_label = _readiness_label(mean_score, coverage_fraction, is_fully_connected)

    return DatasetReadinessScore(
        mean_score=round(mean_score, 4),
        median_score=round(median_score, 4),
        std_dev=round(std_dev, 4),
        min_score=min_score,
        max_score=max_score,
        coverage_fraction=coverage_fraction,
        component_count=component_count,
        is_fully_connected=is_fully_connected,
        unknown_image_count=unknown_count,
        readiness_label=readiness_label,
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _median(values: list[float]) -> float:
    """Compute median of a sorted-unaware list."""
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 0:
        return (s[mid - 1] + s[mid]) / 2.0
    return s[mid]


def _readiness_label(
    mean_score: float,
    coverage_fraction: float,
    is_fully_connected: bool,
) -> str:
    """Generate a human-readable readiness label."""
    if mean_score < 0.3:
        return "very_low"
    elif mean_score < 0.5:
        return "low"
    elif mean_score < 0.7:
        return "moderate"
    elif mean_score < 0.85:
        return "high"
    else:
        parts = ["ready"]
        if coverage_fraction >= 0.9 and is_fully_connected:
            parts.append("excellent")
        return "+".join(parts)


# ---------------------------------------------------------------------------
# Bulk scorer convenience (from raw metrics)
# ---------------------------------------------------------------------------

def compute_bulk_readiness(
    metrics: list[dict],
    *,
    config: Optional[ReadinessConfig] = None,
    coverage_fraction: float = 0.0,
    component_count: int = 1,
    total_nodes: int = 0,
) -> DatasetReadinessScore:
    """Compute readiness from raw metric dicts.

    Parameters
    ----------
    metrics : list[dict]
        Each dict has keys:
          ``"image_path"`` (str), ``"quality_score"`` (float|None),
          ``"connectivity_score"`` (float|None), ``"coverage_contribution"`` (float|None).
    config, coverage_fraction, component_count, total_nodes : see `score_dataset_readiness`.

    Returns
    -------
    DatasetReadinessScore
    """
    cfg = config or ReadinessConfig()
    image_scores = [
        score_image_readiness(
            image_path=m["image_path"],
            quality_score=m.get("quality_score"),
            connectivity_score=m.get("connectivity_score"),
            coverage_contribution=m.get("coverage_contribution"),
            config=cfg,
        )
        for m in metrics
    ]
    return score_dataset_readiness(
        image_scores=image_scores,
        coverage_fraction=coverage_fraction,
        component_count=component_count,
        total_nodes=total_nodes,
    )
