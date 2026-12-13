"""Pairwise descriptor matching with geometric verification.

Supports FLANN-based (SIFT) and BFMatcher (ORB) matching pipelines,
applies Lowe's ratio test + mutual filtering, then verifies each pair
with RANSAC fundamental matrix estimation.  Returns per-pair match
statistics and inlier masks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from captureiq.core.config import AppConfig, MatchingParams


# ---------------------------------------------------------------------------
# Match result types
# ---------------------------------------------------------------------------

@dataclass
class RawMatches:
    """Results before geometric verification."""
    img_a_path: str
    img_b_path: str
    n_matches: int                   # total matches passing ratio + mutual filters
    match_indices_a: list[int]       # indices into img_a descriptors
    match_indices_b: list[int]       # indices into img_b descriptors

    def __len__(self) -> int:
        return self.n_matches


@dataclass
class VerifiedMatch:
    """Results after RANSAC geometric verification."""
    img_a_path: str
    img_b_path: str
    model_type: str = "fundamental"  # "fundamental" | "homography"
    n_raw_matches: int = 0           # input to RANSAC
    n_inliers: int = 0               # RANSAC inlier count
    inlier_ratio: float = 0.0        # n_inliers / n_raw_matches
    is_valid: bool = False           # passes min_inlier_count threshold
    mask_a_b64: str = ""             # base64 of uint8 inlier mask (n_raw_matches,)
    epipolar_error_mean: float = 0.0

    def to_debug_string(self) -> str:
        lines = [
            f"{os.path.basename(self.img_a_path)} ↔ {os.path.basename(self.img_b_path)}",
            f"  model={self.model_type}",
            f"  matches={self.n_raw_matches} inliers={self.n_inliers} "
            f"ratio={self.inlier_ratio:.4f} valid={self.is_valid}",
        ]
        if self.epipolar_error_mean > 0:
            lines.append(f"  mean_epipolar_err={self.epipolar_error_mean:.4f}")
        return "\n".join(lines)


@dataclass
class MatchSummary:
    """Aggregated summary for a set of pairwise matches."""
    attempted_pairs: int = 0
    successful_matches: int = 0      # had enough raw matches to run RANSAC
    valid_edges: int = 0             # passed min_inlier_count
    total_inliers: int = 0


# ---------------------------------------------------------------------------
# PairwiseMatcher
# ---------------------------------------------------------------------------

class PairwiseMatcher:
    """Match descriptors between two images and verify geometrically."""

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or AppConfig()
        self._params = self.config.matching

    # ---- public API -----------------------------------------------------

    def match_pair(
        self,
        desc_a: np.ndarray,
        desc_b: np.ndarray,
        img_a_path: str = "",
        img_b_path: str = "",
        kp_a: Optional[np.ndarray] = None,
        kp_b: Optional[np.ndarray] = None,
    ) -> VerifiedMatch:
        """Given descriptor arrays (and optional keypoint arrays), compute
        matches and verify geometrically.

        Parameters
        ----------
        kp_a / kp_b : np.ndarray or None
            Keypoint arrays of shape [N, 4] with columns
            *(x, y, size, angle)* as real pixel coordinates.
            When provided (from ``FeatureResult.keypoints_b64`` deserialization),
            they are used as RANSAC input points so epipolar geometry is
            meaningful.  When omitted the method falls back to using
            descriptor indices as proxy coordinates (which does **not**
            represent real pixel positions).
        """

        if desc_a.shape[0] == 0 or desc_b.shape[0] == 0:
            return VerifiedMatch(
                img_a_path=img_a_path,
                img_b_path=img_b_path,
                n_raw_matches=0,
                is_valid=False,
            )

        raw = self._match_descriptors(desc_a, desc_b)

        if raw.n_matches < 2 * self._params.min_inlier_count:
            return VerifiedMatch(
                img_a_path=img_a_path,
                img_b_path=img_b_path,
                model_type="insufficient_matches",
                n_raw_matches=raw.n_matches,
                is_valid=False,
            )

        # Collect points for RANSAC — use real keypoint coordinates when
        # available; otherwise fall back to descriptor indices as proxy.
        if kp_a is not None and kp_b is not None:
            pts_a = np.array(
                [kp_a[i][:2] for i in raw.match_indices_a], dtype=np.float32
            ).reshape(-1, 1, 2)
            pts_b = np.array(
                [kp_b[j][:2] for j in raw.match_indices_b], dtype=np.float32
            ).reshape(-1, 1, 2)
            coords_are_real = True
        else:
            pts_a = np.array(raw.match_indices_a, dtype=np.float32).reshape(-1, 1, 2)
            pts_b = np.array(raw.match_indices_b, dtype=np.float32).reshape(-1, 1, 2)
            coords_are_real = False
        try:
            mask = np.zeros(raw.n_matches, dtype=np.uint8)
            F, mask = cv2.findFundamentalMat(
                pts_a, pts_b,
                cv2.FM_RANSAC,
                self._params.ransac_thresh,
                self._params.ransac_prob,
            )

            n_inliers = int(mask.sum())
            inlier_ratio = n_inliers / raw.n_matches if raw.n_matches > 0 else 0.0
            is_valid = n_inliers >= self._params.min_inlier_count

            # Compute mean epipolar error for inliers
            epipolar_errors = []
            mask_bool = mask.astype(bool)
            if mask_bool.any() and F is not None:
                for i in np.where(mask_bool)[0]:
                    pt_a = pts_a[i][0]
                    pt_b = pts_b[i][0]
                    # Sampson distance: |x'^T F x| / sqrt((Fx)_1^2 + (Fx)_2^2)
                    line_F = F @ np.array([pt_a[0], pt_a[1], 1.0])
                    denom = line_F[0] ** 2 + line_F[1] ** 2
                    if denom == 0:
                        continue
                    algebraic = float(
                        pt_b[0] * line_F[0] + pt_b[1] * line_F[1] + line_F[2]
                    )
                    epipolar_errors.append(abs(algebraic) / np.sqrt(denom))

            err_mean = float(np.mean(epipolar_errors)) if epipolar_errors else 0.0
            mask_a_b64 = _mask_to_base64(mask)

        except (cv2.error, np.linalg.LinAlgError):
            n_inliers = 0
            inlier_ratio = 0.0
            is_valid = False
            err_mean = 0.0
            mask_a_b64 = "degenerate"

        return VerifiedMatch(
            img_a_path=img_a_path,
            img_b_path=img_b_path,
            model_type="fundamental",
            n_raw_matches=raw.n_matches,
            n_inliers=n_inliers,
            inlier_ratio=inlier_ratio,
            is_valid=is_valid,
            mask_a_b64=mask_a_b64,
            epipolar_error_mean=err_mean,
        )

    # ---- matching pipeline ----------------------------------------------

    def _match_descriptors(
        self,
        desc_a: np.ndarray,
        desc_b: np.ndarray,
    ) -> RawMatches:
        """FLANN or BFMatcher + ratio test + mutual filter."""
        if desc_a.shape[1] == 512:
            matches = self._flann_match(desc_a, desc_b)
        elif desc_a.shape[1] == 128:
            matches = self._bf_match(desc_a, desc_b, norm=cv2.NORM_L2)
        elif desc_a.shape[1] == 32:
            matches = self._bf_match(desc_a, desc_b)
        else:
            # Fallback L2 matching for any descriptor dimension.
            matches = self._bf_match(desc_a, desc_b, norm=cv2.NORM_L2)

        return self._apply_filters(matches, desc_a.shape[0], desc_b.shape[0])

    def _flann_match(
        self,
        desc_a: np.ndarray,
        desc_b: np.ndarray,
    ) -> list[cv2.DMatch]:
        """SIFT descriptors: FLANN KNN matcher."""
        # Ensure C-contiguous float32 — OpenCV 5.x FLANN KDTree requires
        # the buffer to be both contiguous in memory and strictly float32.
        a = np.asarray(desc_a, dtype=np.float32)
        if not a.flags.c_contiguous:
            a = a.copy(order="C")
        b = np.asarray(desc_b, dtype=np.float32)
        if not b.flags.c_contiguous:
            b = b.copy(order="C")
        index_params = dict(algorithm=1, trees=5)  # KDTree
        search_params = dict(checks=32)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        knn_matches = flann.knnMatch(a, b, k=2)

        good: list[cv2.DMatch] = []
        for m, n in knn_matches:
            if m.distance < self._params.ratio_test_thresh * n.distance:
                good.append(m)
        return good

    def _bf_match(
        self,
        desc_a: np.ndarray,
        desc_b: np.ndarray,
        norm: int = cv2.NORM_HAMMING,
    ) -> list[cv2.DMatch]:
        """Brute-Force matcher (HAMMING for ORB, L2 for SIFT)."""
        bf = cv2.BFMatcher(norm, crossCheck=False)
        raw_matches = bf.knnMatch(desc_a.astype(np.float32), desc_b.astype(np.float32), k=2)

        good: list[cv2.DMatch] = []
        for m, n in raw_matches:
            if m.distance < self._params.ratio_test_thresh * n.distance:
                good.append(m)
        return good

    def _apply_filters(
        self,
        matches: list[cv2.DMatch],
        len_a: int,
        len_b: int,
    ) -> RawMatches:
        """Lowe ratio + mutual cross-check filter.

        Implements bidirectional (reciprocity) matching: a feature in
        image A maps to B, and that feature in B also maps back to the
        original A feature. Works correctly for independent descriptor
        sets where N != M.
        """
        # Build direct forward mapping from matches
        a_to_b: dict[int, int] = {}
        for m in matches:
            a_to_b[m.queryIdx] = m.trainIdx

        # Build reverse mapping from matches
        b_to_a: dict[int, int] = {}
        for m in matches:
            b_to_a[m.trainIdx] = m.queryIdx

        # Keep only mutually consistent pairs (reciprocity check)
        good: list[int] = []
        indices_b: list[int] = []
        for q_idx, t_idx in a_to_b.items():
            if b_to_a.get(t_idx) == q_idx:
                good.append(q_idx)
                indices_b.append(t_idx)

        return RawMatches(
            img_a_path="",
            img_b_path="",
            n_matches=len(good),
            match_indices_a=good,
            match_indices_b=indices_b,
        )


# ---------------------------------------------------------------------------
# PairwiseCandidateSelector — bounded pair selection
# ---------------------------------------------------------------------------

@dataclass
class CandidatePair:
    """A pair of image indices selected for matching."""
    idx_a: int
    idx_b: int
    reason: str = ""


class CandidatePairSelector:
    """Select which image pairs to match from a set of N images.

    Provides several bounded strategies so we don't blow up to O(N²)
    when the gallery is large.
    """

    def __init__(self, n_images: int, config: Optional[AppConfig] = None):
        self.n = n_images
        self.config = config or AppConfig()

    def all_pairs(self) -> list[CandidatePair]:
        """Match every pair — O(N²)."""
        pairs: list[CandidatePair] = []
        for i in range(self.n):
            for j in range(i + 1, self.n):
                pairs.append(CandidatePair(i, j, reason="all_pairs"))
        return pairs

    def gps_grouped(
        self,
        coordinates: list[tuple[Optional[float], Optional[float]]],
        max_pairs: int = 300,
    ) -> list[CandidatePair]:
        """Pair images in nearby EXIF-GPS spatial tiles.

        Images with no coordinates remain in a bounded fallback neighbourhood.
        """
        if len(coordinates) != self.n:
            return self.bounded_random(max_pairs=max_pairs)

        positioned: list[tuple[int, float, float]] = []
        for index, (lat, lon) in enumerate(coordinates):
            if lat is not None and lon is not None:
                positioned.append((index, float(lat), float(lon)))

        if len(positioned) < 2:
            return self.bounded_random(max_pairs=max_pairs)

        positioned.sort(key=lambda item: (item[1], item[2]))
        pairs: list[CandidatePair] = []
        seen: set[tuple[int, int]] = set()
        for position, (index_a, lat, lon) in enumerate(positioned):
            for index_b, lat_b, lon_b in positioned[position + 1:position + 6]:
                # ~0.01 degree tile is suitable for coarse local grouping.
                if abs(lat - lat_b) > 0.02 or abs(lon - lon_b) > 0.02:
                    continue
                edge = (min(index_a, index_b), max(index_a, index_b))
                if edge not in seen:
                    seen.add(edge)
                    pairs.append(CandidatePair(edge[0], edge[1], reason="gps_spatial_tile"))
                    if len(pairs) >= max_pairs:
                        return pairs

        known = {index for index, _, _ in positioned}
        for index in range(self.n):
            if len(pairs) >= max_pairs:
                break
            if index not in known:
                partner = positioned[0][0] if positioned else 0
                edge = (min(index, partner), max(index, partner))
                if edge not in seen and edge[0] != edge[1]:
                    seen.add(edge)
                    pairs.append(CandidatePair(edge[0], edge[1], reason="gps_missing_fallback"))
        return pairs

    def bounded_random(
        self,
        max_pairs: int = 500,
        seed: int | None = None,
    ) -> list[CandidatePair]:
        """Random subset of unique pairs (up to *max_pairs* budget).

        Parameters
        ----------
        seed : int or None
            RNG seed for reproducibility.  Pass a fixed integer when
            deterministic output is required (e.g. tests, benchmarks).
        """
        import random
        rng = random.Random(seed)
        total_possible = self.n * (self.n - 1) // 2
        n_select = min(max_pairs, total_possible)
        if n_select <= 0:
            return []

        all_indices = list(range(total_possible))
        chosen_indices = rng.sample(all_indices, n_select)

        pairs: list[CandidatePair] = []
        for idx in sorted(chosen_indices):
            # Convert linear index to (i, j)
            i, j = self._index_to_pair(idx)
            pairs.append(CandidatePair(i, j, reason=f"bounded_random(selected={n_select}/{total_possible})"))
        return pairs

    def greedy_coverage(
        self,
        quality_scores: Optional[list[float]] = None,
        max_pairs: int = 300,
    ) -> list[CandidatePair]:
        """Greedy coverage: prefer pairs involving high-quality images
        and edges not yet covered by other selected pairs."""

        if quality_scores is not None and len(quality_scores) == self.n:
            ranked_indices = sorted(
                range(self.n),
                key=lambda i: quality_scores[i],
                reverse=True,
            )
        else:
            ranked_indices = list(range(self.n))

        covered_edges: set[tuple[int, int]] = set()
        pairs: list[CandidatePair] = []
        selected_set: set[int] = set()

        for i in ranked_indices:
            if len(pairs) >= max_pairs:
                break
            for j in range(i + 1, self.n):
                if len(pairs) >= max_pairs:
                    break
                edge = (min(i, j), max(i, j))
                if edge not in covered_edges:
                    pairs.append(CandidatePair(i, j, reason="greedy_coverage"))
                    selected_set.add(i)
                    selected_set.add(j)

        # If some nodes never got picked, add them with a default partner
        for i in range(self.n):
            if i not in selected_set and len(pairs) < max_pairs:
                j = ranked_indices[0] if ranked_indices else 0
                edge = (min(i, j), max(i, j))
                if edge not in covered_edges:
                    pairs.append(CandidatePair(i, j, reason="greedy_coverage_fallback"))

        return pairs

    @staticmethod
    def _index_to_pair(idx: int) -> tuple[int, int]:
        """Convert linear index over upper-triangular matrix to (i, j)."""
        i = 0
        n = 1
        while idx - n >= 0:
            idx -= n
            n += 1
            i += 1
        return (i, i + 1 + idx)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mask_to_base64(mask: np.ndarray) -> str:
    import base64
    return base64.b64encode(mask.astype(np.uint8)).decode()
