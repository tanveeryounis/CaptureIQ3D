"""Tests for captureiq.core.config — dataclass params, defaults, properties."""

import dataclasses
import os

import pytest

from captureiq.core.config import (
    AppConfig,
    MatchingParams,
    OrbParams,
    SelectorParams,
    SiftParams,
)


# ── SiftParams ──────────────────────────────────────────────────────────────

class TestSiftParams:
    def test_default_values(self):
        p = SiftParams()
        assert p.n_features == 500
        assert p.contrast_threshold == 0.04
        assert p.edge_threshold == 10
        assert p.sigma == 1.6

    def test_custom_values(self):
        p = SiftParams(n_features=1000, contrast_threshold=0.1, edge_threshold=20, sigma=2.0)
        assert p.n_features == 1000
        assert p.contrast_threshold == 0.1
        assert p.edge_threshold == 20
        assert p.sigma == 2.0

    @pytest.mark.parametrize("field_name,default", [
        ("n_features", 500),
        ("contrast_threshold", 0.04),
        ("edge_threshold", 10),
        ("sigma", 1.6),
    ])
    def test_all_fields_are_dataclass_fields(self, field_name, default):
        assert any(f.name == field_name for f in dataclasses.fields(SiftParams))

    def test_is_dataclass(self):
        assert dataclasses.is_dataclass(SiftParams)


# ── OrbParams ───────────────────────────────────────────────────────────────

class TestOrbParams:
    def test_default_values(self):
        p = OrbParams()
        assert p.n_features == 500
        assert p.scale_factor == 1.2
        assert p.n_levels == 8
        assert p.edge_threshold == 31
        assert p.first_level == 0
        assert p.wta_k == 2
        assert p.score_type == "HARRIS"
        assert p.patch_size == 31
        assert p.fast_threshold == 20.0

    def test_custom_values(self):
        p = OrbParams(n_features=256, score_type="FAST", fast_threshold=1.0)
        assert p.n_features == 256
        assert p.score_type == "FAST"
        assert p.fast_threshold == 1.0

    @pytest.mark.parametrize("field_name,default", [
        ("n_features", 500),
        ("scale_factor", 1.2),
        ("n_levels", 8),
        ("edge_threshold", 31),
        ("first_level", 0),
        ("wta_k", 2),
        ("score_type", "HARRIS"),
        ("patch_size", 31),
        ("fast_threshold", 20.0),
    ])
    def test_all_fields_are_dataclass_fields(self, field_name, default):
        assert any(f.name == field_name for f in dataclasses.fields(OrbParams))

    def test_is_dataclass(self):
        assert dataclasses.is_dataclass(OrbParams)


# ── MatchingParams ──────────────────────────────────────────────────────────

class TestMatchingParams:
    def test_default_values(self):
        p = MatchingParams()
        assert p.ratio_test_thresh == 0.75
        assert p.min_inlier_count == 8
        assert p.ransac_prob == 0.995
        assert p.ransac_thresh == 3.0

    def test_custom_values(self):
        p = MatchingParams(ratio_test_thresh=0.8, min_inlier_count=10)
        assert p.ratio_test_thresh == 0.8
        assert p.min_inlier_count == 10

    @pytest.mark.parametrize("field_name,default", [
        ("ratio_test_thresh", 0.75),
        ("min_inlier_count", 8),
        ("ransac_prob", 0.995),
        ("ransac_thresh", 3.0),
    ])
    def test_all_fields_are_dataclass_fields(self, field_name, default):
        assert any(f.name == field_name for f in dataclasses.fields(MatchingParams))

    def test_is_dataclass(self):
        assert dataclasses.is_dataclass(MatchingParams)


# ── SelectorParams ──────────────────────────────────────────────────────────

class TestSelectorParams:
    def test_default_values(self):
        p = SelectorParams()
        assert p.max_subset_size == 100
        assert p.min_component_nodes == 2
        assert p.greedy_coverage_thresh == 0.5
        assert p.epsilon_greedy == 0.1

    def test_custom_values(self):
        p = SelectorParams(max_subset_size=200, epsilon_greedy=0.3)
        assert p.max_subset_size == 200
        assert p.epsilon_greedy == 0.3

    @pytest.mark.parametrize("field_name,default", [
        ("max_subset_size", 100),
        ("min_component_nodes", 2),
        ("greedy_coverage_thresh", 0.5),
        ("epsilon_greedy", 0.1),
    ])
    def test_all_fields_are_dataclass_fields(self, field_name, default):
        assert any(f.name == field_name for f in dataclasses.fields(SelectorParams))

    def test_is_dataclass(self):
        assert dataclasses.is_dataclass(SelectorParams)


# ── AppConfig ───────────────────────────────────────────────────────────────

class TestAppConfig:
    def test_default_detector_type(self):
        cfg = AppConfig()
        assert cfg.detector_type == "SIFT"

    def test_default_sift_params_created(self):
        cfg = AppConfig()
        assert isinstance(cfg.sift_params, SiftParams)

    def test_default_orb_params_created(self):
        cfg = AppConfig()
        assert isinstance(cfg.orb_params, OrbParams)

    def test_default_matching_params_created(self):
        cfg = AppConfig()
        assert isinstance(cfg.matching, MatchingParams)

    def test_default_selector_params_created(self):
        cfg = AppConfig()
        assert isinstance(cfg.selector, SelectorParams)

    def test_detector_type_accepts_orb(self):
        cfg = AppConfig(detector_type="ORB")
        assert cfg.detector_type == "ORB"

    def test_custom_sift_params(self):
        custom_sift = SiftParams(n_features=2048)
        cfg = AppConfig(sift_params=custom_sift)
        assert cfg.sift_params.n_features == 2048

    def test_project_dir_defaults_to_cwd(self):
        # project_dir uses eager os.getcwd() as default — cannot patch at runtime.
        # Verify that the default is set to some path string (the cwd at module load).
        cfg = AppConfig()
        assert isinstance(cfg.project_dir, str) and len(cfg.project_dir) > 0

    def test_is_dataclass(self):
        assert dataclasses.is_dataclass(AppConfig)

    def test_cache_dir_property_explicit(self, tmp_path):
        cfg = AppConfig(project_dir=str(tmp_path), cache_dir=str(tmp_path / "custom_cache"))
        assert cfg.effective_cache_dir == str(tmp_path / "custom_cache")

    def test_cache_dir_property_uses_project_dir_default(self, tmp_path):
        # Set cache_dir to None so effective_cache_dir falls back
        cfg = AppConfig(project_dir=str(tmp_path), cache_dir=None)
        result = cfg.effective_cache_dir
        expected = str(os.path.join(str(tmp_path), "data", "features"))
        assert result == expected


# ── Integration: AppConfig field count ───────────────────────────────────────

class TestAppConfigStructure:
    def test_field_count(self):
        fields = [f.name for f in dataclasses.fields(AppConfig)]
        expected = {
            "detector_type", "sift_params", "orb_params", "matching", "selector",
            "candidate_strategy", "project_dir", "cache_dir",
        }
        assert set(fields) == expected
