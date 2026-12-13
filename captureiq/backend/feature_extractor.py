"""Feature extraction (SIFT / ORB) with optional caching.

Provides per-image feature keypoint detection and descriptor computation
using OpenCV's SIFT or ORB detectors.  Outputs are serialisable for
caching across repeated runs.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Optional

import cv2
import numpy as np

from captureiq.core.config import AppConfig, OrbParams, SiftParams


# ---------------------------------------------------------------------------
# Serializable results
# ---------------------------------------------------------------------------

@dataclass
class FeatureResult:
    """Keypoints + descriptors for a single image."""
    image_path: str
    detector: str                    # "SIFT" or "ORB"
    n_keypoints: int
    descriptor_shape: tuple[int, ...]  # (n, d)
    keypoints_b64: str               # base64-encoded [N, 4] float32
    descriptors_b64: str             # base64-encoded [N, D] uint8/float32

    @property
    def descriptor_dtype(self) -> str:
        return self._dtype_from_b64(self.descriptors_b64)

    @staticmethod
    def _dtype_from_b64(b64: str) -> str:
        raw = base64.b64decode(b64)
        if len(raw) == 0:
            return "empty"
        sample = int.from_bytes(raw[:4], "little") if len(raw) >= 4 else 0
        return "uint8" if sample < 256 else "float32"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> FeatureResult:
        return cls(
            image_path=d["image_path"],
            detector=d["detector"],
            n_keypoints=d["n_keypoints"],
            descriptor_shape=tuple(d["descriptor_shape"]),
            keypoints_b64=d["keypoints_b64"],
            descriptors_b64=d["descriptors_b64"],
        )

    def load_descriptors(self) -> np.ndarray:
        return np.frombuffer(base64.b64decode(self.descriptors_b64), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Keypoint serialisation helpers
# ---------------------------------------------------------------------------

def _keypoints_to_array(keypoints: list[cv2.KeyPoint]) -> np.ndarray:
    """Pack keypoints into [N, 4] float32: (x, y, size, angle)."""
    arr = np.array([
        [kpt.pt[0], kpt.pt[1], kpt.size, kpt.angle]
        for kpt in keypoints
    ], dtype=np.float32)
    return arr


def _descriptors_to_bytes(desc: Optional[np.ndarray]) -> bytes:
    if desc is None or desc.size == 0:
        return b""
    return desc.tobytes()


# ---------------------------------------------------------------------------
# FeatureExtractor
# ---------------------------------------------------------------------------

class FeatureExtractor:
    """Detect SIFT/ORB keypoints + descriptors for an image."""

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or AppConfig()
        self._sift: Optional[cv2.SIFT] = None
        self._orb: Optional[cv2.ORB] = None

    # ---- internal accessor / singleton detectors -------------------------

    def _get_sift(self) -> cv2.SIFT:
        if self._sift is None:
            p = self.config.sift_params
            self._sift = cv2.SIFT_create(
                nfeatures=p.n_features,
                contrastThreshold=p.contrast_threshold,
                edgeThreshold=p.edge_threshold,
                sigma=p.sigma,
            )
        return self._sift

    def _get_orb(self) -> cv2.ORB:
        if self._orb is None:
            p = self.config.orb_params
            self._orb = cv2.ORB_create(
                nfeatures=p.n_features,
                scaleFactor=p.scale_factor,
                nlevels=p.n_levels,
                edgeThreshold=p.edge_threshold,
                firstLevel=p.first_level,
                WTA_K=p.wta_k,
                scoreType=getattr(cv2, f"HARRIS_{p.score_type.upper()}"),
                patchSize=p.patch_size,
                fastThreshold=p.fast_threshold,
            )
        return self._orb

    # ---- core -----------------------------------------------------------

    def extract(self, image_path: str) -> FeatureResult:
        """Run feature detection on *image_path* and return serialisable result."""
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        detector_type = self.config.detector_type.upper()
        if detector_type == "SIFT":
            kp, desc = self._detect_sift(img)
        elif detector_type == "ORB":
            kp, desc = self._detect_orb(img)
        else:
            raise ValueError(f"Unknown detector type: {detector_type}")

        arr_kp = _keypoints_to_array(kp)
        arr_desc = _descriptors_to_bytes(desc)

        return FeatureResult(
            image_path=os.path.abspath(image_path),
            detector=detector_type,
            n_keypoints=len(kp),
            descriptor_shape=(len(kp), desc.shape[1]) if desc is not None and desc.size > 0 else (0, 0),
            keypoints_b64=base64.b64encode(arr_kp.tobytes()).decode(),
            descriptors_b64=base64.b64encode(arr_desc).decode(),
        )

    def _detect_sift(self, img: np.ndarray) -> tuple[list[cv2.KeyPoint], Optional[np.ndarray]]:
        sift = self._get_sift()
        kp, desc = sift.detectAndCompute(img, None)
        if isinstance(kp, (list, type(None))) and not kp:
            return [], desc or np.empty((0, 128), dtype=np.float32)
        kp_list = list(kp) if isinstance(kp, np.ndarray) else kp
        desc_out = desc if desc is not None else np.empty((0, 128), dtype=np.float32)
        return kp_list, desc_out

    def _detect_orb(self, img: np.ndarray) -> tuple[list[cv2.KeyPoint], Optional[np.ndarray]]:
        orb = self._get_orb()
        kp, desc = orb.detectAndCompute(img, None)
        if isinstance(kp, (list, type(None))) and not kp:
            return [], desc or np.empty((0, 32), dtype=np.uint8)
        kp_list = list(kp) if isinstance(kp, np.ndarray) else kp
        desc_out = desc if desc is not None else np.empty((0, 32), dtype=np.uint8)
        return kp_list, desc_out

    # ---- caching --------------------------------------------------------

    @staticmethod
    def _cache_key(image_path: str, detector_type: str, config_dict: dict) -> str:
        raw = json.dumps({
            "path": os.path.abspath(image_path),
            "detector": detector_type,
            "config": config_dict,
        }, sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()[:16]

    def save_cache(self, cache_dir: str):
        """Persist FeatureResults saved via register_to_cache()."""
        os.makedirs(cache_dir, exist_ok=True)

    def load_from_cache(self, image_path: str, cache_dir: str) -> Optional[FeatureResult]:
        """Load a previously cached FeatureResult, or None."""
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None

        # Build same key: use current config params serialised
        cfg_dict = {
            "detector": self.config.detector_type.upper(),
            "sift": asdict(self.config.sift_params),
            "orb": asdict(self.config.orb_params),
        }
        key = self._cache_key(image_path, self.config.detector_type.upper(), cfg_dict)

        cache_file = os.path.join(cache_dir, f"{key}.json")
        if not os.path.exists(cache_file):
            return None

        with open(cache_file, "r") as f:
            d = json.load(f)
        return FeatureResult.from_dict(d)

    def save_to_cache(self, result: FeatureResult, cache_dir: str):
        """Save a FeatureResult to disk."""
        os.makedirs(cache_dir, exist_ok=True)
        cfg_dict = {
            "detector": self.config.detector_type.upper(),
            "sift": asdict(self.config.sift_params),
            "orb": asdict(self.config.orb_params),
        }
        key = self._cache_key(result.image_path, result.detector, cfg_dict)
        cache_file = os.path.join(cache_dir, f"{key}.json")
        with open(cache_file, "w") as f:
            json.dump(result.to_dict(), f)
