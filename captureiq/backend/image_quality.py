"""Real image quality analysis for CaptureIQ3D.

Implements per-image quality metrics suitable for 3D reconstruction pipeline
filtering: luminance clipping, contrast, blur/sharpness (Laplacian variance),
EXIF orientation, resolution, and duplicate detection (exact + perceptual).

Supported formats: JPEG (.jpg, .jpeg), PNG (.png), TIFF (.tif, .tiff).
All operations are read-only; original files are never modified.
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import PIL.Image


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff"})

MAX_FILE_BYTES: int = 100 * 1024 * 1024  # 100 MiB hard cap
DEFAULT_PIXEL_LIMIT: int = 50_000_000    # 50 MP soft cap (warnings only)

# Luminance clipping thresholds (as fraction of [0, 255])
UNDEREXPOSED_THRESHOLD: float = 5.0       # pixels < 5 → underexposed
OVEREXPOSED_THRESHOLD: float = 250.0      # pixels > 250 → overexposed

# Blur detection threshold (Laplacian variance)
# Values below this are considered "blurry"; above are "sharp".
DEFAULT_BLUR_THRESH: float = 300.0        # LaplacianVar > 300 → sharp

# Contrast thresholds (0-1 range for normalized scores)
LOW_CONTRAST_THRESH: float = 0.15
HIGH_CONTRAST_THRESH: float = 0.60

# Perceptual hash size and near-duplicate threshold
PERCEPTUAL_HASH_SIZE: int = 16
NEAR_DUPLICATE_SIMILARITY: float = 0.92   # Jaccard similarity >= this → near-dup

# Algorithm version string — bump when algorithms/params change for cache invalidation
_ALGO_VERSION: str = "0.1.0"


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class FileStatus(str, Enum):
    """Result of attempting to process a file."""
    OK = "ok"
    CORRUPT = "corrupt"
    UNSUPPORTED = "unsupported"


@dataclass
class ImageInfo:
    """Parsed metadata for a single image file."""
    file_path: str                          # absolute path (stable)
    stable_id: str                          # content hash (for dedup/cache)
    filename: str                           # basename
    size_bytes: int
    status: FileStatus
    format: Optional[str] = None            # "JPEG", "PNG", etc.
    width: Optional[int] = None
    height: Optional[int] = None
    mode: Optional[str] = None              # "RGB", "L", etc.
    exif_orientation: Optional[int] = None  # EXIF Orientation tag value (1-8)
    exif_gps_lat: Optional[float] = None
    exif_gps_lon: Optional[float] = None
    focal_length_mm: Optional[float] = None
    underexposed_frac: Optional[float] = None   # fraction of pixels < UNDEREXPOSED_THRESHOLD
    overexposed_frac: Optional[float] = None    # fraction of pixels > OVEREXPOSED_THRESHOLD
    contrast_score: Optional[float] = None        # normalized contrast 0-1
    blur_laplacian_var: Optional[float] = None    # Laplacian variance (higher = sharper)
    is_blurry: Optional[bool] = None             # True if below blur threshold
    low_texture_warn: Optional[bool] = None      # True if blur check is unreliable (low contrast/variance)
    pixel_count: Optional[int] = None         # width * height
    warning: Optional[str] = None             # non-fatal note (e.g. "exceeds pixel limit")
    error_message: Optional[str] = None       # reason for non-OK status


# ---------------------------------------------------------------------------
# QualityConfig
# ---------------------------------------------------------------------------

@dataclass
class QualityConfig:
    """Tunable parameters for quality analysis."""
    blur_threshold: float = DEFAULT_BLUR_THRESH
    underexposed_frac_thresh: float = 0.5      # report if > this fraction of pixels are under
    overexposed_frac_thresh: float = 0.5
    near_dup_similarity_thresh: float = NEAR_DUPLICATE_SIMILARITY
    pixel_limit: int = DEFAULT_PIXEL_LIMIT
    max_file_bytes: int = MAX_FILE_BYTES
    perceptual_hash_size: int = PERCEPTUAL_HASH_SIZE


# ---------------------------------------------------------------------------
# QualityReport (aggregate)
# ---------------------------------------------------------------------------

@dataclass
class QualityReport:
    """Full quality analysis report over a set of images."""
    algo_version: str = _ALGO_VERSION
    config_blur_thresh: float = DEFAULT_BLUR_THRESH
    total_files_scanned: int = 0
    supported_count: int = 0
    corrupt_count: int = 0
    unsupported_count: int = 0
    images: list[ImageInfo] = field(default_factory=list)
    exact_duplicate_groups: list[list[str]] = field(default_factory=list)  # groups of stable_ids
    near_duplicate_groups: list[list[str]] = field(default_factory=list)  # pairs (id_a, id_b, sim)

    @property
    def processed_count(self) -> int:
        return len(self.images)

    def summary(self) -> dict:
        """Human-readable summary dict."""
        sharp = sum(1 for img in self.images if img.is_blurry is False)
        blurry = sum(1 for img in self.images if img.is_blurry is True)
        low_contrast = sum(
            1 for img in self.images
            if img.contrast_score is not None and img.contrast_score < LOW_CONTRAST_THRESH
        )
        return {
            "total_scanned": self.total_files_scanned,
            "supported": self.supported_count,
            "corrupt": self.corrupt_count,
            "unsupported": self.unsupported_count,
            "processed": self.processed_count,
            "sharp_images": sharp,
            "blurry_images": blurry,
            "low_contrast_images": low_contrast,
        }


# ---------------------------------------------------------------------------
# Progress callback signature — user can pass None for no progress tracking
# ---------------------------------------------------------------------------

ProgressCallback = Optional[Callable[[int, int, str], None]]  # (current, total, message)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _compute_stable_id(file_path: str) -> str:
    """Return a content-based stable ID for a file (SHA-256 of bytes)."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:32]  # 64-hex-char SHA-256; trim to 32 for readability


def _perceptual_hash(pil_img: PIL.Image.Image, size: int) -> np.ndarray:
    """Compute a dithered perceptual hash (average hash variant).

    Returns a boolean array of length size*size.
    High similarity → Jaccard intersection/union near 1.0.
    """
    gray = pil_img.convert("L")
    resized = gray.resize((size, size), PIL.Image.Resampling.LANCZOS)
    arr = np.array(resized, dtype=np.float64)
    mean_val = arr.mean()
    return (arr >= mean_val).flatten().astype(bool)


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    """Jaccard similarity between two boolean arrays."""
    intersection = int((a & b).sum())
    union = int((a | b).sum())
    if union == 0:
        return 1.0  # both all-zero → identical (unlikely but handle)
    return intersection / union


# ---------------------------------------------------------------------------
# ImageQualityAnalyzer
# ---------------------------------------------------------------------------

class ImageQualityAnalyzer:
    """Analyzes image quality metrics for a collection of files."""

    def __init__(self, config: Optional[QualityConfig] = None):
        self.config = config or QualityConfig()

    # ---- file-level helpers -----------------------------------------------

    @staticmethod
    def _is_supported_ext(file_path: str) -> bool:
        ext = Path(file_path).suffix.lower()
        return ext in SUPPORTED_EXTENSIONS

    @staticmethod
    def _file_too_large(file_path: str, limit: int) -> Optional[str]:
        size = os.path.getsize(file_path)
        if size > limit:
            return f"File exceeds max size limit ({limit:,} bytes): {size:,}"
        return None

    # ---- per-image analysis -----------------------------------------------

    def _analyze_image(self, file_path: str) -> ImageInfo:
        """Run full quality analysis on a single image file. Returns an ImageInfo with status OK."""
        abs_path = os.path.abspath(file_path)
        filename = os.path.basename(abs_path)
        stable_id = _compute_stable_id(abs_path)

        img_info = ImageInfo(
            file_path=abs_path,
            stable_id=stable_id,
            filename=filename,
            size_bytes=os.path.getsize(abs_path),
            status=FileStatus.OK,
        )

        # Try to open with Pillow (primary) and fall back to cv2 for pixel analysis.
        try:
            pil_img = PIL.Image.open(abs_path)
        except (PIL.UnidentifiedImageError, Exception) as exc:
            img_info.status = FileStatus.CORRUPT
            img_info.error_message = str(exc)
            return img_info

        img_info.format = pil_img.format  # "JPEG", "PNG"
        img_info.width, img_info.height = pil_img.size
        img_info.mode = pil_img.mode
        img_info.pixel_count = img_info.width * img_info.height

        # Pixel limit warning (non-blocking)
        if img_info.pixel_count and img_info.pixel_count > self.config.pixel_limit:
            img_info.warning = f"Image exceeds pixel limit ({img_info.pixel_limit:,}): {img_info.pixel_count}"

        # EXIF orientation
        img_info.exif_orientation = _get_exif_orientation(pil_img)
        img_info.exif_gps_lat, img_info.exif_gps_lon = _get_exif_gps(pil_img)
        img_info.focal_length_mm = _get_exif_focal_length(pil_img)

        # ---- pixel-level metrics via OpenCV --------------------------------
        # Convert to BGR for cv2 (OpenCV convention)
        channels = pil_img.getbands()
        if "BGR" in channels:
            bgr_arr = np.array(pil_img, dtype=np.uint8)
        elif "RGB" in channels:
            rgb_arr = np.array(pil_img.convert("RGB"), dtype=np.uint8)
            bgr_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
        elif "L" in channels or len(channels) == 1:
            gray_pil = pil_img.convert("L")
            gray_arr = np.array(gray_pil, dtype=np.uint8)
            bgr_arr = cv2.cvtColor(gray_arr, cv2.COLOR_GRAY2BGR)
        else:
            # Fallback: convert to RGB then BGR
            rgb_arr = np.array(pil_img.convert("RGB"), dtype=np.uint8)
            bgr_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)

        gray_cv2 = cv2.cvtColor(bgr_arr, cv2.COLOR_BGR2GRAY).astype(np.float64)

        # --- Luminance clipping fractions ---
        under_mask = gray_cv2 < UNDEREXPOSED_THRESHOLD
        over_mask = gray_cv2 > OVEREXPOSED_THRESHOLD
        total_pixels = gray_cv2.size
        if total_pixels > 0:
            img_info.underexposed_frac = float(under_mask.sum()) / total_pixels
            img_info.overexposed_frac = float(over_mask.sum()) / total_pixels

        # --- Contrast score (normalized std dev of grayscale, 0-1 range) ---
        std_dev = float(np.std(gray_cv2))
        # Map from [0, ~128] → [0, 1] using saturation-aware normalization
        max_possible_std = min(std_dev, 128.0) / 128.0
        img_info.contrast_score = float(max_possible_std)

        # --- Blur / Sharpness via Laplacian variance ---
        gray_uint8 = cv2.convertScaleAbs(gray_cv2)  # back to uint8 for cv2 ops
        laplacian_var = float(cv2.Laplacian(gray_uint8, cv2.CV_64F).var())
        img_info.blur_laplacian_var = round(laplacian_var, 2)
        img_info.is_blurry = laplacian_var < self.config.blur_threshold

        # Low-texture warning: if std_dev is very low, blur measurement is unreliable
        img_info.low_texture_warn = std_dev < 10.0

        return img_info

    # ---- duplicate detection ----------------------------------------------

    def _detect_exact_duplicates(self, images: list[ImageInfo]) -> list[list[str]]:
        """Group exact duplicates by content hash (stable_id)."""
        id_to_paths: dict[str, list[str]] = {}
        for img in images:
            id_to_paths.setdefault(img.stable_id, []).append(img.filename)

        groups: list[list[str]] = []
        for sid, names in id_to_paths.items():
            if len(names) > 1:
                groups.append(sorted(names))
        return sorted(groups, key=lambda g: g[0])

    def _detect_near_duplicates(
        self, images: list[ImageInfo]
    ) -> list[tuple[str, str, float]]:
        """Detect near-duplicates via perceptual hash Jaccard similarity.

        Returns list of (id_a, id_b, similarity) where similarity >= threshold.
        Uses O(n^2) pairwise for correctness (M2 is for local datasets).
        """
        # Only analyze images with valid PIL data — re-open and hash.
        pairs: list[tuple[str, str, float]] = []
        to_hash: list[tuple[ImageInfo, PIL.Image.Image]] = []

        for img in images:
            try:
                pil_img = PIL.Image.open(img.file_path)
            except Exception:
                continue
            to_hash.append((img, pil_img))

        # Pairwise comparison (upper triangle)
        for i in range(len(to_hash)):
            id_a, img_a = to_hash[i]
            hash_a = _perceptual_hash(img_a, self.config.perceptual_hash_size)
            for j in range(i + 1, len(to_hash)):
                id_b, img_b = to_hash[j]
                # Only compare same resolution images (simpler heuristic)
                if img_a.size != img_b.size:
                    continue
                hash_b = _perceptual_hash(img_b, self.config.perceptual_hash_size)
                sim = _jaccard(hash_a, hash_b)
                if sim >= self.config.near_dup_similarity_thresh:
                    pairs.append((id_a.stable_id, id_b.stable_id, round(sim, 4)))

        return sorted(pairs, key=lambda p: (-p[2], p[0], p[1]))

    # ---- public API -------------------------------------------------------

    def analyze_file(self, file_path: str) -> ImageInfo:
        """Analyze a single image file. Raises ValueError for path issues."""
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        abs_path = os.path.abspath(file_path)

        if not self._is_supported_ext(abs_path):
            img_info = ImageInfo(
                file_path=abs_path,
                stable_id=_compute_stable_id(abs_path),
                filename=os.path.basename(abs_path),
                size_bytes=os.path.getsize(abs_path),
                status=FileStatus.UNSUPPORTED,
                error_message=f"Unsupported file type: {Path(abs_path).suffix}",
            )
            return img_info

        size_warning = self._file_too_large(abs_path, self.config.max_file_bytes)
        if size_warning:
            # Still try to analyze; just note it.
            pass

        return self._analyze_image(abs_path)

    def analyze_folder(
        self,
        folder_path: str,
        progress_callback: ProgressCallback = None,
    ) -> QualityReport:
        """Scan a folder for images and run full quality analysis.

        Args:
            folder_path: Path to directory containing image files.
            progress_callback: Optional (current, total, message) callable.

        Returns:
            QualityReport with per-image metrics and duplicate groups.
        """
        folder = os.path.abspath(folder_path)
        if not os.path.isdir(folder):
            raise NotADirectoryError(f"Not a directory: {folder}")

        # Collect all files (no symlink traversal beyond root)
        all_files: list[str] = []
        for entry in sorted(os.listdir(folder)):
            full_path = os.path.join(folder, entry)
            if os.path.isfile(full_path):
                all_files.append(full_path)

        total = len(all_files)
        report = QualityReport(config_blur_thresh=self.config.blur_threshold)
        images: list[ImageInfo] = []

        for idx, fpath in enumerate(all_files):
            # Progress update
            if progress_callback:
                progress_callback(idx + 1, total, f"Processing {os.path.basename(fpath)}")

            report.total_files_scanned += 1

            # Check extension
            if not self._is_supported_ext(fpath):
                report.unsupported_count += 1
                img_info = ImageInfo(
                    file_path=os.path.abspath(fpath),
                    stable_id=_compute_stable_id(fpath),
                    filename=os.path.basename(fpath),
                    size_bytes=os.path.getsize(fpath),
                    status=FileStatus.UNSUPPORTED,
                    error_message=f"Unsupported file type: {os.path.splitext(fpath)[1]}",
                )
                images.append(img_info)
                continue

            # Analyze the file
            img_info = self.analyze_file(fpath)
            images.append(img_info)

            if img_info.status == FileStatus.CORRUPT:
                report.corrupt_count += 1
            elif img_info.status == FileStatus.OK:
                report.supported_count += 1

        # Deduplicate: only add non-corrupt/unsupported to the main image list
        report.images = [img for img in images if img.status == FileStatus.OK]

        # Duplicate detection on successfully parsed images
        report.exact_duplicate_groups = self._detect_exact_duplicates(report.images)
        near_dup_pairs = self._detect_near_duplicates(report.images)
        report.near_duplicate_groups = [
            list(pair) for pair in near_dup_pairs
        ]

        if progress_callback:
            progress_callback(total, total, "Analysis complete")

        return report

    # ---- cache helper (content-identity keyed) ----------------------------

    @staticmethod
    def cache_key(file_path: str, config: Optional[QualityConfig] = None) -> str:
        """Generate a cache key based on content hash + algorithm version + config params.

        Cache is invalidated when any of these change:
        - File content (SHA-256)
        - Algorithm version (_ALGO_VERSION)
        - Blur threshold or near-dup threshold in config
        """
        if config is None:
            config = QualityConfig()
        base_hash = _compute_stable_id(file_path)
        # Include algorithm version and relevant config params
        key_str = f"v{_ALGO_VERSION}_blur{config.blur_threshold:.1f}" \
                  f"_ndup{config.near_dup_similarity_thresh:.2f}_{base_hash}"
        return hashlib.sha256(key_str.encode()).hexdigest()[:48]


# ---------------------------------------------------------------------------
# Standalone helpers for direct use (no class)
# ---------------------------------------------------------------------------

def analyze_single(file_path: str, blur_thresh: float = DEFAULT_BLUR_THRESH) -> ImageInfo:
    """Convenience function to analyze a single file."""
    config = QualityConfig(blur_threshold=blur_thresh)
    analyzer = ImageQualityAnalyzer(config)
    return analyzer.analyze_file(file_path)


def _get_exif_orientation(pil_img: PIL.Image.Image) -> Optional[int]:
    """Extract EXIF Orientation tag (0x0112). Returns None if not present."""
    try:
        exif = pil_img._getexif()
        if exif is None:
            return None
        from PIL.ExifTags import TAGS
        for tag_id, value in exif.items():
            if TAGS.get(tag_id) == "Orientation":
                if isinstance(value, int) and 1 <= value <= 8:
                    return value
    except Exception:
        pass
    return None


def _rational_to_float(value) -> Optional[float]:
    try:
        if hasattr(value, "numerator") and hasattr(value, "denominator"):
            if value.denominator:
                return float(value.numerator) / float(value.denominator)
        if isinstance(value, tuple) and len(value) == 2 and value[1]:
            return float(value[0]) / float(value[1])
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _get_exif_gps(pil_img: PIL.Image.Image) -> tuple[Optional[float], Optional[float]]:
    try:
        exif = pil_img.getexif()
        gps_ifd = exif.get_ifd(0x8825)
        if not gps_ifd:
            return None, None
        lat_ref = gps_ifd.get(1)
        lat = gps_ifd.get(2)
        lon_ref = gps_ifd.get(3)
        lon = gps_ifd.get(4)

        def dms_to_decimal(values) -> Optional[float]:
            if not isinstance(values, (tuple, list)) or len(values) != 3:
                return None
            degrees = _rational_to_float(values[0])
            minutes = _rational_to_float(values[1])
            seconds = _rational_to_float(values[2])
            if degrees is None or minutes is None or seconds is None:
                return None
            return degrees + minutes / 60.0 + seconds / 3600.0

        latitude = dms_to_decimal(lat)
        longitude = dms_to_decimal(lon)
        if latitude is not None and str(lat_ref).upper().startswith("S"):
            latitude = -latitude
        if longitude is not None and str(lon_ref).upper().startswith("W"):
            longitude = -longitude
        return latitude, longitude
    except Exception:
        return None, None


def _get_exif_focal_length(pil_img: PIL.Image.Image) -> Optional[float]:
    try:
        exif = pil_img.getexif()
        return _rational_to_float(exif.get(0x829A))
    except Exception:
        return None
