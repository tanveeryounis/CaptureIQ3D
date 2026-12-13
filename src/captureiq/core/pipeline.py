"""End-to-end analysis pipeline for CaptureIQ3D.

Orchestrates the existing backend modules into a single CPU-only run:

    scan -> quality analysis -> SIFT/ORB extraction -> pairwise matching
         -> coverage graph -> greedy subset selection -> SQLite persistence

The pipeline is deliberately independent of FastAPI so it can be reused by
the API, the release verifier and the demo generator.  It opens its own
SQLite connection, which makes it safe to execute in a worker thread.

Scientific honesty notes:
- Only geometrically verified pairs (RANSAC inliers) become coverage edges.
- Feature-match connectivity is *not* a guarantee of successful SfM/MVS
  reconstruction; see docs/ARCHITECTURE.md.
- No metrics are fabricated: every persisted number comes from the run.
"""

from __future__ import annotations

import base64
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from captureiq.backend.feature_extractor import FeatureExtractor, FeatureResult
from captureiq.backend.image_quality import FileStatus, ImageInfo, ImageQualityAnalyzer
from captureiq.backend.pairwise_matcher import CandidatePairSelector, PairwiseMatcher
from captureiq.core.config import AppConfig
from captureiq.core.database import AnalysisDB
from captureiq.dataset.connectivity_graph import CoverageGraph, VerifiedMatch

# Keep the supported set aligned with ImageQualityAnalyzer / the API contract.
SUPPORTED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff"})

ProgressCallback = Callable[[float, str], None]
CancelCallback = Callable[[], bool]


class AnalysisCancelled(Exception):
    """Raised internally when a running analysis job is cancelled."""


@dataclass
class PipelineOutcome:
    """Summary of one completed analysis run."""

    session_id: str
    image_count: int = 0
    images_with_features: int = 0
    pairs_attempted: int = 0
    valid_pairs: int = 0
    selected_count: int = 0
    coverage_fraction: float = 0.0
    component_count: int = 0
    largest_component_size: int = 0
    quality_summary: dict = field(default_factory=dict)
    elapsed_seconds: float = 0.0


def _decode_feature(feature: FeatureResult) -> tuple[np.ndarray, np.ndarray]:
    """Decode base64 descriptors/keypoints with the detector's real dtype."""
    dtype = np.float32 if feature.detector.upper() == "SIFT" else np.uint8
    width = 128 if feature.detector.upper() == "SIFT" else 32

    raw_desc = np.frombuffer(base64.b64decode(feature.descriptors_b64), dtype=dtype)
    shape = tuple(feature.descriptor_shape)
    if raw_desc.size and len(shape) == 2 and shape[0] * shape[1] == raw_desc.size:
        descriptors = raw_desc.reshape(shape)
    else:
        descriptors = np.empty((0, width), dtype=dtype)

    raw_kp = np.frombuffer(base64.b64decode(feature.keypoints_b64), dtype=np.float32)
    keypoints = raw_kp.reshape(-1, 4) if raw_kp.size else np.empty((0, 4), dtype=np.float32)
    return descriptors, keypoints


class AnalysisPipeline:
    """Run the full CaptureIQ3D analysis for one image directory."""

    def __init__(
        self,
        db: AnalysisDB,
        config: Optional[AppConfig] = None,
        progress: Optional[ProgressCallback] = None,
        cancelled: Optional[CancelCallback] = None,
        resume_stage: Optional[str] = None,
    ) -> None:
        self.db = db
        self.config = config or AppConfig()
        self._progress = progress
        self._cancelled = cancelled
        self.resume_stage = resume_stage

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _report(self, percent: float, message: str) -> None:
        if self._progress is not None:
            try:
                self._progress(max(0.0, min(100.0, percent)), message)
            except Exception:
                # Progress reporting must never break the analysis itself.
                pass

    def _check_cancelled(self) -> None:
        if self._cancelled is not None and self._cancelled():
            raise AnalysisCancelled("Analysis cancelled by user")

    def _checkpoint(self, session_id: str, stage: str, percent: float, message: str) -> None:
        try:
            self.db.record_checkpoint(session_id, stage, percent, message)
        except Exception:
            pass

    @staticmethod
    def _scan(directory: str) -> list[str]:
        found: list[str] = []
        for root, dirs, files in os.walk(directory):
            dirs.sort()
            for name in sorted(files):
                if os.path.splitext(name)[1].lower() in SUPPORTED_EXTENSIONS:
                    found.append(os.path.join(root, name))
        return found

    def _cache_dir(self) -> str:
        base = os.path.dirname(os.path.abspath(self.db.db_path)) if self.db.db_path else os.getcwd()
        cache = os.path.join(base, "data", "features")
        os.makedirs(cache, exist_ok=True)
        return cache

    @staticmethod
    def _descriptor_path(cache_dir: str, absolute_image_path: str) -> str:
        import hashlib

        digest = hashlib.sha1(absolute_image_path.encode("utf-8")).hexdigest()[:16]
        return os.path.join(cache_dir, f"{digest}.npz")

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self, session_id: str, directory: str, project_id: Optional[str] = None) -> PipelineOutcome:
        """Execute the pipeline and persist results under *session_id*."""
        started = time.time()
        directory = os.path.abspath(directory)
        if not os.path.isdir(directory):
            raise ValueError(f"Project directory does not exist: {directory}")

        # The API normally creates a job session before starting the worker,
        # but the pipeline is also a public library entry point used by the
        # benchmark and release verifier.  Ensure direct callers receive the
        # same persisted session/results contract as API callers.
        if self.db.get_session(session_id) is None:
            self.db.create_session(
                session_id,
                directory=directory,
                status="analyzing",
                detector_type=self.config.detector_type.upper(),
            )

        if self.resume_stage:
            resume_progress = {
                "scan": 1.0,
                "quality": 25.0,
                "features": 60.0,
                "matching": 85.0,
                "graph": 87.0,
                "selection": 92.0,
                "persistence": 96.0,
            }.get(self.resume_stage, 0.0)
            self._report(resume_progress, f"Resuming from {self.resume_stage} checkpoint")

        # ---- Stage 1: scan ------------------------------------------------
        self._report(1.0, "Scanning project directory")
        self._checkpoint(session_id, "scan", 1.0, "Scanning project directory")
        self._check_cancelled()
        files = self._scan(directory)
        if not files:
            raise ValueError(
                "No supported images found (.jpg, .jpeg, .png) in project directory"
            )

        # ---- Stage 2: quality analysis ------------------------------------
        analyzer = ImageQualityAnalyzer()
        quality_images: list[ImageInfo] = []
        total = len(files)
        for idx, path in enumerate(files):
            self._check_cancelled()
            try:
                info = analyzer.analyze_file(path)
            except Exception:
                continue
            if info.status == FileStatus.OK:
                quality_images.append(info)
            self._report(5.0 + 20.0 * (idx + 1) / total, f"Quality analysis {idx + 1}/{total}")

        if not quality_images:
            raise ValueError("No readable images found in project directory")
        self._checkpoint(session_id, "quality", 25.0, "Quality analysis complete")

        sharp = sum(1 for i in quality_images if i.is_blurry is False)
        blurry = sum(1 for i in quality_images if i.is_blurry is True)
        low_contrast = sum(
            1 for i in quality_images
            if i.contrast_score is not None and i.contrast_score < 0.15
        )
        quality_summary = {
            "processed": len(quality_images),
            "sharp_images": sharp,
            "blurry_images": blurry,
            "low_contrast_images": low_contrast,
        }

        # ---- Stage 3: feature extraction ----------------------------------
        extractor = FeatureExtractor(self.config)
        features: dict[str, FeatureResult] = {}
        cache_dir = self._cache_dir()
        for idx, info in enumerate(quality_images):
            self._check_cancelled()
            try:
                result = extractor.extract(info.file_path)
            except Exception:
                continue
            if result.n_keypoints > 0:
                features[info.file_path] = result
                # Persist descriptors for downstream reuse (editable cache).
                try:
                    desc, kp = _decode_feature(result)
                    np.savez_compressed(
                        self._descriptor_path(cache_dir, info.file_path),
                        descriptors=desc,
                        keypoints=kp,
                    )
                except Exception:
                    pass
            self._report(
                25.0 + 35.0 * (idx + 1) / len(quality_images),
                f"Feature extraction {idx + 1}/{len(quality_images)}",
            )

        if not features:
            raise ValueError("No image features could be extracted")
        self._checkpoint(session_id, "features", 60.0, "Feature extraction complete")

        feature_paths = list(features.keys())
        n_features_images = len(feature_paths)

        # ---- Stage 4: pairwise matching -----------------------------------
        if self.config.candidate_strategy == "exhaustive" or n_features_images <= 12:
            candidate_pairs = CandidatePairSelector(n_features_images, self.config).all_pairs()
        else:
            quality_scores = [
                float(i.contrast_score or 0.0)
                for i in quality_images
                if i.file_path in features
            ]
            max_pairs = min(400, n_features_images * 8)
            coordinate_entries = [
                (i.exif_gps_lat, i.exif_gps_lon)
                for i in quality_images
                if i.file_path in features
            ]
            positioned = sum(1 for lat, lon in coordinate_entries if lat is not None and lon is not None)
            if getattr(self.config, "candidate_strategy", "balanced") == "gps" and positioned >= 2:
                candidate_pairs = CandidatePairSelector(n_features_images, self.config).gps_grouped(
                    coordinate_entries, max_pairs=max_pairs
                )
            else:
                candidate_pairs = CandidatePairSelector(n_features_images, self.config).greedy_coverage(
                    quality_scores=quality_scores, max_pairs=max_pairs
                )

        matcher = PairwiseMatcher(self.config)
        pair_rows: list[tuple] = []
        verified_matches: list[VerifiedMatch] = []
        n_pairs = len(candidate_pairs)

        for idx, pair in enumerate(candidate_pairs):
            self._check_cancelled()
            path_a = feature_paths[pair.idx_a]
            path_b = feature_paths[pair.idx_b]
            desc_a, kp_a = _decode_feature(features[path_a])
            desc_b, kp_b = _decode_feature(features[path_b])
            try:
                match = matcher.match_pair(
                    desc_a, desc_b,
                    img_a_path=path_a, img_b_path=path_b,
                    kp_a=kp_a, kp_b=kp_b,
                )
            except Exception:
                continue

            pair_rows.append((
                session_id,
                path_a,
                path_b,
                match.n_raw_matches,
                match.n_inliers,
                1 if match.is_valid else 0,
                match.inlier_ratio,
                time.time(),
            ))
            if match.is_valid:
                verified_matches.append(
                    VerifiedMatch(
                        img_a_path=path_a,
                        img_b_path=path_b,
                        n_inliers=match.n_inliers,
                        inlier_ratio=match.inlier_ratio,
                    )
                )
            self._report(
                60.0 + 25.0 * (idx + 1) / max(1, n_pairs),
                f"Matching pair {idx + 1}/{n_pairs}",
            )
        self._checkpoint(session_id, "matching", 85.0, "Pairwise matching complete")

        # ---- Stage 5: coverage graph --------------------------------------
        self._check_cancelled()
        self._report(87.0, "Building coverage graph")
        self._checkpoint(session_id, "graph", 87.0, "Building coverage graph")
        graph = CoverageGraph(min_inliers=self.config.matching.min_inlier_count)
        for path in feature_paths:
            graph.add_image(path)
        graph.add_edges_from(verified_matches)
        graph_stats = graph.get_stats()

        # ---- Stage 6: subset selection ------------------------------------
        self._check_cancelled()
        self._report(92.0, "Selecting subset")
        self._checkpoint(session_id, "selection", 92.0, "Selecting subset")
        from captureiq.dataset.greedy_selector import GreedyCoverSelector, GreedySelectorParams

        params = GreedySelectorParams(
            max_subset_size=self.config.selector.max_subset_size,
            min_component_nodes=self.config.selector.min_component_nodes,
            greedy_coverage_thresh=self.config.selector.greedy_coverage_thresh,
            epsilon_greedy=self.config.selector.epsilon_greedy,
        )
        selection = GreedyCoverSelector(graph, candidates=feature_paths, params=params).select()
        selected_paths = list(selection.selected_images)

        # ---- Stage 7: persist ---------------------------------------------
        self._report(96.0, "Saving results")
        self._checkpoint(session_id, "persistence", 96.0, "Saving results")
        self.db.clear_session_data(session_id)

        def rel(path: str) -> str:
            try:
                return os.path.relpath(path, directory).replace("\\", "/")
            except ValueError:
                return os.path.basename(path)

        image_rows: list[tuple] = []
        for info in quality_images:
            feature = features.get(info.file_path)
            descriptor_file = (
                self._descriptor_path(cache_dir, info.file_path) if feature is not None else None
            )
            image_rows.append((
                session_id,
                rel(info.file_path),
                info.file_path,
                info.width,
                info.height,
                info.format,
                info.size_bytes,
                info.exif_gps_lat,
                info.exif_gps_lon,
                info.focal_length_mm,
                info.exif_orientation,
                feature.n_keypoints if feature is not None else 0,
                descriptor_file,
                time.time(),
            ))
        if image_rows:
            self.db.insert_images(image_rows)

        # Store DB rows with relative paths so results/selection are portable.
        db_pair_rows = []
        for row in pair_rows:
            db_pair_rows.append((row[0], rel(row[1]), rel(row[2])) + tuple(row[3:]))
        if db_pair_rows:
            self.db.insert_pairs(db_pair_rows)

        selected_rel = [rel(p) for p in selected_paths]
        for name in selected_rel:
            self.db.insert_selection(
                session_id, name, "greedy_coverage", selection.final_coverage_frac
            )

        pair_count = len(db_pair_rows)
        project_name = os.path.basename(directory.rstrip("\\/")) or session_id
        self.db.update_session(
            session_id,
            name=project_name,
            status="completed",
            directory=directory,
            image_count=len(quality_images),
            pair_count=pair_count,
        )
        if project_id and project_id != session_id:
            self.db.update_session(
                project_id,
                status="complete",
                directory=directory,
                image_count=len(quality_images),
                pair_count=pair_count,
            )

        outcome = PipelineOutcome(
            session_id=session_id,
            image_count=len(quality_images),
            images_with_features=n_features_images,
            pairs_attempted=pair_count,
            valid_pairs=len(verified_matches),
            selected_count=len(selected_rel),
            coverage_fraction=selection.final_coverage_frac,
            component_count=graph_stats.n_components,
            largest_component_size=graph_stats.largest_component_size,
            quality_summary=quality_summary,
            elapsed_seconds=time.time() - started,
        )
        self._report(100.0, "Analysis complete")
        try:
            self.db.clear_checkpoint(session_id)
        except Exception:
            pass
        return outcome
