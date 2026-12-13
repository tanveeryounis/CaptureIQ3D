"""Application configuration with sensible defaults."""

from __future__ import annotations

import dataclasses
import os
from typing import Optional


@dataclasses.dataclass
class SiftParams:
    """SIFT detector parameters."""
    n_features: int = 500          # max features (0 = unlimited)
    contrast_threshold: float = 0.04
    edge_threshold: int = 10
    sigma: float = 1.6


@dataclasses.dataclass
class OrbParams:
    """ORB detector parameters."""
    n_features: int = 500
    scale_factor: float = 1.2
    n_levels: int = 8
    edge_threshold: int = 31
    first_level: int = 0
    wta_k: int = 2
    score_type: str = "HARRIS"     # "HARRIS" or "FAST"
    patch_size: int = 31
    fast_threshold: float = 20.0


@dataclasses.dataclass
class MatchingParams:
    """Pairwise matching and verification parameters."""
    ratio_test_thresh: float = 0.75
    min_inlier_count: int = 8      # minimum RANSAC inliers for valid edge
    ransac_prob: float = 0.995     # RANSAC confidence
    ransac_thresh: float = 3.0     # reprojection threshold in pixels


@dataclasses.dataclass
class SelectorParams:
    """Subset selection parameters."""
    max_subset_size: int = 100     # absolute budget
    min_component_nodes: int = 2   # keep component if >= this many nodes
    greedy_coverage_thresh: float = 0.5  # new edge fraction to continue
    epsilon_greedy: float = 0.1    # randomization rate


@dataclasses.dataclass
class AppConfig:
    """Top-level application configuration."""
    detector_type: str = "SIFT"     # "SIFT" or "ORB"
    sift_params: SiftParams = dataclasses.field(default_factory=SiftParams)
    orb_params: OrbParams = dataclasses.field(default_factory=OrbParams)
    matching: MatchingParams = dataclasses.field(default_factory=MatchingParams)
    selector: SelectorParams = dataclasses.field(default_factory=SelectorParams)
    candidate_strategy: str = "balanced"

    # Directories
    project_dir: str = os.getcwd()
    cache_dir: Optional[str] = None  # defaults to <project_dir>/data/features/

    @property
    def effective_cache_dir(self) -> str:
        if self.cache_dir is not None:
            return self.cache_dir
        base = os.path.join(self.project_dir, "data", "features")
        os.makedirs(base, exist_ok=True)
        return base
