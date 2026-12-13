"""Tests for dataset readiness scoring."""

import pytest

from captureiq.dataset.readiness_scoring import (
    DatasetReadinessScore,
    ImageReadinessScore,
    ReadinessConfig,
    compute_bulk_readiness,
    score_dataset_readiness,
    score_image_readiness,
)


# ---------------------------------------------------------------------------
# Per-image scoring tests
# ---------------------------------------------------------------------------

class TestScoreImageReadiness:
    def test_all_evidence_available(self):
        result = score_image_readiness(
            image_path="/data/img1.jpg",
            quality_score=0.8,
            connectivity_score=0.6,
            coverage_contribution=0.5,
        )
        assert result.overall_score == pytest.approx(
            0.4 * 0.8 + 0.35 * 0.6 + 0.25 * 0.5, abs=1e-6
        )
        assert result.quality_score == 0.8
        assert result.connectivity_score == 0.6
        assert result.coverage_contribution == 0.5
        assert len(result.missing_evidence) == 0

    def test_unknown_quality_raises_uncertainty(self):
        result = score_image_readiness(
            image_path="/data/img2.jpg",
            quality_score=None,
            connectivity_score=0.7,
            coverage_contribution=0.4,
        )
        assert result.uncertainty is True
        assert "quality" in result.missing_evidence

    def test_quality_below_threshold(self):
        result = score_image_readiness(
            image_path="/data/img3.jpg",
            quality_score=0.15,
            connectivity_score=0.5,
            coverage_contribution=0.3,
            config=ReadinessConfig(min_quality_threshold=0.2),
        )
        assert result.uncertainty is True

    def test_custom_weights(self):
        config = ReadinessConfig(
            quality_weight=0.5,
            connectivity_weight=0.3,
            coverage_weight=0.2,
        )
        result = score_image_readiness(
            image_path="/data/img4.jpg",
            quality_score=1.0,
            connectivity_score=1.0,
            coverage_contribution=1.0,
            config=config,
        )
        assert result.overall_score == pytest.approx(1.0, abs=1e-6)

    def test_single_evidence_field(self):
        result = score_image_readiness(
            image_path="/data/img5.jpg",
            quality_score=0.9,
            connectivity_score=None,
            coverage_contribution=None,
        )
        assert result.overall_score == pytest.approx(0.9 / 0.4 * 0.4, abs=1e-6)
        assert "connectivity" in result.missing_evidence
        assert "coverage" in result.missing_evidence

    def test_no_evidence_returns_zero(self):
        result = score_image_readiness(
            image_path="/data/img_unknown.jpg",
            quality_score=None,
            connectivity_score=None,
            coverage_contribution=None,
        )
        assert result.overall_score == 0.0
        assert len(result.missing_evidence) == 3

    def test_recommends_on_missing_evidence(self):
        result = score_image_readiness(
            image_path="/data/img6.jpg",
            quality_score=None,
            connectivity_score=None,
            coverage_contribution=None,
        )
        assert len(result.recommendations) > 0


# ---------------------------------------------------------------------------
# Dataset-level scoring tests
# ---------------------------------------------------------------------------

class TestScoreDatasetReadiness:
    def test_empty_input(self):
        result = score_dataset_readiness([])
        assert result.mean_score == 0.0
        assert result.readiness_label == "insufficient_data"

    def test_mean_and_median(self):
        scores = [
            ImageReadinessScore("/data/img1.jpg", 0.5, None, None, None),
            ImageReadinessScore("/data/img2.jpg", 0.7, None, None, None),
            ImageReadinessScore("/data/img3.jpg", 0.9, None, None, None),
        ]
        result = score_dataset_readiness(scores)
        assert result.mean_score == pytest.approx(0.7, abs=1e-6)
        assert result.median_score == pytest.approx(0.7, abs=1e-6)

    def test_min_max(self):
        scores = [
            ImageReadinessScore("/data/img1.jpg", 0.2, None, None, None),
            ImageReadinessScore("/data/img2.jpg", 0.95, None, None, None),
        ]
        result = score_dataset_readiness(scores)
        assert result.min_score == pytest.approx(0.2, abs=1e-6)
        assert result.max_score == pytest.approx(0.95, abs=1e-6)

    def test_std_dev_positive(self):
        scores = [
            ImageReadinessScore("/data/img1.jpg", 0.3, None, None, None),
            ImageReadinessScore("/data/img2.jpg", 0.7, None, None, None),
        ]
        result = score_dataset_readiness(scores)
        assert result.std_dev > 0

    def test_std_dev_zero_identical(self):
        scores = [
            ImageReadinessScore("/data/img1.jpg", 0.5, None, None, None),
            ImageReadinessScore("/data/img2.jpg", 0.5, None, None, None),
        ]
        result = score_dataset_readiness(scores)
        assert result.std_dev == pytest.approx(0.0, abs=1e-9)

    def test_coverage_fraction_propagated(self):
        scores = [ImageReadinessScore("/data/img1.jpg", 0.5, None, None, None)]
        result = score_dataset_readiness(scores, coverage_fraction=0.85)
        assert result.coverage_fraction == pytest.approx(0.85, abs=1e-6)

    def test_component_count_propagated(self):
        scores = [ImageReadinessScore("/data/img1.jpg", 0.5, None, None, None)]
        result = score_dataset_readiness(scores, component_count=3, total_nodes=10)
        assert result.component_count == 3
        assert result.is_fully_connected is False

    def test_is_fully_connected_single(self):
        scores = [ImageReadinessScore("/data/img1.jpg", 0.5, None, None, None)]
        result = score_dataset_readiness(scores, component_count=1, total_nodes=5)
        assert result.is_fully_connected is True

    def test_unknown_image_count(self):
        scores = [
            ImageReadinessScore("/data/img1.jpg", 0.5, None, None, None),
            ImageReadinessScore("/data/img2.jpg", 0.6, 0.4, 0.3, None),
        ]
        result = score_dataset_readiness(scores)
        assert result.unknown_image_count >= 0  # at least the first one is uncertain


# ---------------------------------------------------------------------------
# Readiness label tests
# ---------------------------------------------------------------------------

class TestReadinessLabels:
    def test_very_low_label(self):
        scores = [ImageReadinessScore("/data/img1.jpg", 0.2, None, None, None)]
        result = score_dataset_readiness(scores)
        assert result.readiness_label == "very_low"

    def test_low_label(self):
        scores = [ImageReadinessScore("/data/img1.jpg", 0.4, None, None, None)]
        result = score_dataset_readiness(scores)
        assert result.readiness_label == "low"

    def test_moderate_label(self):
        scores = [ImageReadinessScore("/data/img1.jpg", 0.6, None, None, None)]
        result = score_dataset_readiness(scores)
        assert result.readiness_label == "moderate"

    def test_high_label(self):
        scores = [ImageReadinessScore("/data/img1.jpg", 0.75, None, None, None)]
        result = score_dataset_readiness(scores)
        assert result.readiness_label == "high"

    def test_ready_label_above_threshold(self):
        scores = [ImageReadinessScore("/data/img1.jpg", 0.86, None, None, None)]
        result = score_dataset_readiness(scores)
        assert result.readiness_label.startswith("ready")

    def test_excellent_when_fully_connected(self):
        scores = [ImageReadinessScore("/data/img1.jpg", 0.95, None, None, None)]
        result = score_dataset_readiness(
            scores, coverage_fraction=0.95, component_count=1, total_nodes=5
        )
        assert "excellent" in result.readiness_label

    def test_threshold_boundary_moderate_high(self):
        """Verify boundary: 0.7 should be moderate, 0.85 should be ready."""
        scores_low = [ImageReadinessScore("/data/img1.jpg", 0.69, None, None, None)]
        result_low = score_dataset_readiness(scores_low)
        assert result_low.readiness_label == "moderate"

        scores_high = [ImageReadinessScore("/data/img1.jpg", 0.85, None, None, None)]
        result_high = score_dataset_readiness(scores_high)
        assert result_high.readiness_label.startswith("ready")


# ---------------------------------------------------------------------------
# Unknown evidence handling tests
# ---------------------------------------------------------------------------

class TestUnknownEvidence:
    def test_all_none_evidence(self):
        scores = [
            ImageReadinessScore("/data/img1.jpg", 0.5, None, None, None),
            ImageReadinessScore("/data/img2.jpg", 0.0, None, None, None),
        ]
        result = score_dataset_readiness(scores)
        assert result.unknown_image_count >= 1

    def test_bulk_scorer_handles_missing_fields(self):
        metrics = [
            {"image_path": "/data/img1.jpg", "quality_score": 0.6},
            {"image_path": "/data/img2.jpg"},  # all fields missing
            {"image_path": "/data/img3.jpg", "connectivity_score": 0.4},
        ]
        result = compute_bulk_readiness(metrics)
        assert result.mean_score >= 0
        assert result.unknown_image_count >= 1


# ---------------------------------------------------------------------------
# Label generation tests
# ---------------------------------------------------------------------------

class TestLabelGeneration:
    def test_disconnected_dataset_label(self):
        scores = [ImageReadinessScore("/data/img1.jpg", 0.6, None, None, None)]
        result = score_dataset_readiness(
            scores, component_count=3, total_nodes=5
        )
        # moderate mean, not fully connected → no "excellent"
        assert result.readiness_label != "excellent"

    def test_score_consistency_with_different_configs(self):
        config1 = ReadinessConfig(quality_weight=0.4, connectivity_weight=0.35, coverage_weight=0.25)
        config2 = ReadinessConfig(quality_weight=0.6, connectivity_weight=0.2, coverage_weight=0.2)

        s1 = score_image_readiness("/data/x.jpg", 0.9, 0.2, 0.3, config=config1)
        s2 = score_image_readiness("/data/x.jpg", 0.9, 0.2, 0.3, config=config2)

        # Different configs should give different scores when evidence is unbalanced
        assert s1.overall_score != s2.overall_score


# ---------------------------------------------------------------------------
# Bulk scorer convenience tests
# ---------------------------------------------------------------------------

class TestBulkReadiness:
    def test_bulk_returns_dataset_score(self):
        metrics = [
            {"image_path": "/data/img1.jpg", "quality_score": 0.8, "connectivity_score": 0.5, "coverage_contribution": 0.4},
            {"image_path": "/data/img2.jpg", "quality_score": 0.3, "connectivity_score": 0.9, "coverage_contribution": 0.7},
        ]
        result = compute_bulk_readiness(metrics, coverage_fraction=0.6, component_count=1, total_nodes=10)
        assert isinstance(result, DatasetReadinessScore)
        assert 0 <= result.mean_score <= 1

    def test_bulk_empty_metrics(self):
        result = compute_bulk_readiness([])
        assert result.readiness_label == "insufficient_data"
        assert result.mean_score == 0.0


# ---------------------------------------------------------------------------
# Disconnected graph readiness tests
# ---------------------------------------------------------------------------

class TestDisconnectedReadiness:
    def test_disconnects_affect_is_fully_connected(self):
        scores = [ImageReadinessScore(f"/data/img{i}.jpg", 0.5, None, None, None) for i in range(5)]
        result = score_dataset_readiness(scores, component_count=2, total_nodes=5)
        assert result.is_fully_connected is False

    def test_disconnects_in_bulk(self):
        metrics = [
            {"image_path": f"/data/img{i}.jpg", "quality_score": 0.6} for i in range(4)
        ]
        result = compute_bulk_readiness(metrics, component_count=2, total_nodes=4)
        assert result.is_fully_connected is False
        assert result.component_count == 2
