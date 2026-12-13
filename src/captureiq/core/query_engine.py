"""Unified in-process query API for all CaptureIQ3D modules."""

from __future__ import annotations

import cv2
import hashlib
import os

import numpy as np
from PIL import Image
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from captureiq.core.database import SessionManager


@dataclass
class QualityMetrics:
    """Computed image quality metrics from M2 scan pass."""
    brightness: float = 0.0          # Mean luminance [0, 255]
    over_exposure_fraction: float = 0.0  # Fraction of pixels clipped at 255
    under_exposure_fraction: float = 0.0 # Fraction of pixels clipped at 0
    contrast: float = 0.0            # Standard deviation of luminance [0, ~73.5]
    sharpness_laplacian_var: float = 0.0  # Variance of Laplacian (higher = sharper)


@dataclass
class DuplicateInfo:
    """Duplicate detection result for a single image."""
    exact_duplicate_of: Optional[str] = None   # filename of exact match (None if unique)
    near_duplicate_of: Optional[str] = None    # filename of nearest near-duplicate
    perceptual_similarity: float = 0.0         # Hamming distance / max_bits [0, 1]


@dataclass
class ImageInfo:
    """Metadata about a scanned image file."""
    filename: str
    full_path: str
    width: int = 0
    height: int = 0
    fmt: str = ""
    file_size_bytes: int = 0
    exif_gps_lat: Optional[float] = None
    exif_gps_lon: Optional[float] = None
    focal_length_mm: Optional[float] = None
    orientation_deg: Optional[float] = None
    quality: QualityMetrics = field(default_factory=QualityMetrics)
    duplicates: DuplicateInfo = field(default_factory=DuplicateInfo)

    @property
    def size(self) -> Tuple[int, int]:
        return (self.width, self.height)

    @property
    def has_gps(self) -> bool:
        return self.exif_gps_lat is not None and self.exif_gps_lon is not None

    @property
    def descriptor_file(self) -> str:
        """Return expected .npy cache filename."""
        base = os.path.splitext(os.path.basename(self.full_path))[0]
        return f"{base}.npy"


@dataclass
class PairResult:
    """Result of pairwise feature matching between two images."""
    image_a: str          # filename
    image_b: str
    match_count: int = 0
    inlier_count: int = 0
    valid_edge: bool = False
    similarity_score: float = 0.0
    fundamental_matrix: Optional[list] = None  # 3x3 matrix as nested list

    @property
    def score(self) -> float:
        """Normalized overlap score in [0, 1]."""
        return self.similarity_score


class QueryEngine:
    """Central query API. All modules register callbacks/strategies with this.

    The engine orchestrates: scan → match → verify → graph → select → report.
    Each stage is plugable; the engine holds state and passes results between them.
    """

    # Supported image extensions (case-insensitive)
    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

    def __init__(self, session_mgr: Optional[SessionManager] = None):
        self._session_mgr = session_mgr or SessionManager()
        self.images: List[ImageInfo] = []
        self.pairs: List[PairResult] = []
        self.selected: List[str] = []  # filenames

    @property
    def session_id(self) -> Optional[str]:
        if self._session_mgr.current_session:
            return self._session_mgr.current_session.id
        return None

    @property
    def session_mgr(self) -> SessionManager:
        return self._session_mgr

    # ------------------------------------------------------------------
    # M2 — Real image quality analysis
    # ------------------------------------------------------------------

    def scan_directory(self, dir_path: str) -> List[ImageInfo]:
        """Scan a directory and return ImageInfo for all valid images.

        Supports JPEG and PNG formats. Extracts EXIF metadata (GPS, focal
        length, orientation), computes image quality metrics (brightness,
        clipping fractions, contrast, Laplacian sharpness), and detects
        exact / near duplicates via content hash + perceptual similarity.

        Parameters
        ----------
        dir_path : str
            Path to a directory to scan.

        Returns
        -------
        List[ImageInfo]
            Metadata for every valid image found (in sorted filename order).

        Raises
        ------
        FileNotFoundError
            If ``dir_path`` does not exist or is not a directory.
        """
        import cv2
        from PIL import Image as PILImage
        import numpy as np

        if not os.path.isdir(dir_path):
            raise FileNotFoundError(f"Not a directory: {dir_path}")

        images: List[ImageInfo] = []
        # Collect all valid image metadata first (pass 1)
        file_hashes: dict[str, bytes] = {}       # filename -> SHA-256 content hash
        file_hash_arrays: dict[str, np.ndarray] = {}  # filename -> resized 8x8 grayscale
        entries: list[str] = sorted(os.listdir(dir_path))
        for name in entries:
            full_path = os.path.join(dir_path, name)

            # Skip directories and symlinks to dirs
            if os.path.isdir(full_path):
                continue

            # Check extension early
            ext = os.path.splitext(name)[1].lower()
            if ext not in self.SUPPORTED_EXTENSIONS:
                continue

            # File size
            file_size = os.path.getsize(full_path)

            # --- Pillow validation ---
            pil_valid = False
            pil_fmt: str = ""
            try:
                with PILImage.open(full_path) as img:
                    pil_fmt = img.format or ""
                    img.verify()  # raises if corrupt
                    pil_valid = True
            except Exception:
                continue  # skip corrupt / unreadable

            # --- OpenCV load for metrics ---
            bgr = cv2.imread(full_path, cv2.IMREAD_COLOR)
            if bgr is None:
                continue  # could not decode as image

            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            height, width = gray.shape

            # --- Content hash (for exact duplicate detection) ---
            content_hash = hashlib.sha256(open(full_path, "rb").read()).digest()

            file_hashes[name] = content_hash
            # Store resized array for perceptual similarity
            file_hash_arrays[name] = cv2.resize(gray, (8, 8))

            # --- EXIF extraction via Pillow ---
            exif_gps_lat: Optional[float] = None
            exif_gps_lon: Optional[float] = None
            focal_length_mm: Optional[float] = None
            orientation_deg: Optional[float] = None

            try:
                pil_img = PILImage.open(full_path)
                exif_data = pil_img.getexif()
                if exif_data:
                    # GPS
                    gps = exif_data.get(34853)  # EXIF tag for GPS
                    if gps and isinstance(gps, dict):
                        lat_raw = gps.get(2)  # Latitude
                        ref = gps.get(1)     # N/S ref
                        if lat_raw:
                            exif_gps_lat = _decode_dms(lat_raw, ref)
                        lon_raw = gps.get(4)  # Longitude
                        ref_e = gps.get(3)   # E/W ref
                        if lon_raw:
                            exif_gps_lon = _decode_dms(lon_raw, ref_e)

                    # Focal length (tag 37386 in EXIF)
                    fl = exif_data.get(37386)
                    if fl is not None:
                        focal_length_mm = float(fl) * 1.0  # already in mm from some tags

                    # Orientation (tag 274 — use get() on PIL Exif directly)
                    orientation_tag = exif_data.get(274)
                    if orientation_tag is not None:
                        # EXIF orientation values map to rotation degrees
                        _orientation_map = {
                            1: 0, 3: 180, 6: 90, 8: 270
                        }
                        orientation_deg = float(_orientation_map.get(orientation_tag, 0))
                    pil_img.close()
            except Exception:
                pass  # EXIF extraction is best-effort

            img_info = ImageInfo(
                filename=name,
                full_path=full_path,
                width=width,
                height=height,
                fmt=pil_fmt.upper(),
                file_size_bytes=file_size,
                exif_gps_lat=exif_gps_lat,
                exif_gps_lon=exif_gps_lon,
                focal_length_mm=focal_length_mm if focal_length_mm else None,
                orientation_deg=orientation_deg,
            )

            # --- Quality metrics ---
            img_info.quality = _compute_quality(gray)

            images.append(img_info)

        # --- Bidirectional duplicate linking (pass 2) ---
        for i in range(len(images)):
            info_a = images[i]
            hash_a = file_hashes.get(info_a.filename, b"")
            # Exact duplicates: compare content hashes across all pairs
            for j in range(i + 1, len(images)):
                info_b = images[j]
                hash_b = file_hashes.get(info_b.filename, b"")
                if hash_a == hash_b and hash_a != b"":
                    if info_a.duplicates.exact_duplicate_of is None:
                        info_a.duplicates.exact_duplicate_of = info_b.filename
                    if info_b.duplicates.exact_duplicate_of is None:
                        info_b.duplicates.exact_duplicate_of = info_a.filename

        # Near-duplicate linking (post-pass over all pairs)
        for i in range(len(images)):
            name_a = images[i].filename
            gray_a = file_hash_arrays.get(name_a)
            if gray_a is None:
                continue
            for j in range(i + 1, len(images)):
                name_b = images[j].filename
                gray_b = file_hash_arrays.get(name_b)
                if gray_b is None:
                    continue
                sim = _perceptual_similarity(gray_a, gray_b)
                if sim > 0.95 and images[i].duplicates.near_duplicate_of is None:
                    images[i].duplicates.near_duplicate_of = name_b
                    images[i].duplicates.perceptual_similarity = sim
                if sim > 0.95 and images[j].duplicates.near_duplicate_of is None:
                    images[j].duplicates.near_duplicate_of = name_a
                    images[j].duplicates.perceptual_similarity = sim

        self.images = images
        return images


# ------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------

def _decode_dms(raw, ref: str | None) -> float:
    """Convert EXIF DMS reference to decimal degrees.

    ``raw`` is a list/tuple of three (numerator, denominator) pairs for
    [degrees, minutes, seconds].
    """
    try:
        deg = raw[0][0] / raw[0][1]
        minu = raw[1][0] / raw[1][1]
        sec = raw[2][0] / raw[2][1]
        decimal = deg + minu / 60.0 + sec / 3600.0
        if ref in ("S", "W"):
            decimal = -decimal
        return decimal
    except (IndexError, TypeError, ZeroDivisionError):
        return None  # type: ignore


def _compute_quality(gray: np.ndarray) -> QualityMetrics:
    """Compute M2 quality metrics from a grayscale image array."""
    brightness = float(np.mean(gray))

    # Clipping fractions
    over_exposed = np.count_nonzero(gray >= 250) / gray.size
    under_exposed = np.count_nonzero(gray <= 5) / gray.size

    # Contrast: std of luminance (max possible for 8-bit = ~63.64 for uniform binary)
    contrast = float(np.std(gray))

    # Sharpness: variance of Laplacian operator
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness_var = float(np.var(laplacian))

    return QualityMetrics(
        brightness=brightness,
        over_exposure_fraction=over_exposed,
        under_exposure_fraction=under_exposed,
        contrast=contrast,
        sharpness_laplacian_var=sharpness_var,
    )


def _perceptual_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute perceptual similarity in [0, 1] between two grayscale arrays.

    Uses average hash (aHash): resize to 8×8, threshold at median, then
    compare bit patterns via Hamming distance.
    """
    import cv2 as _cv2

    a_small = _cv2.resize(a, (8, 8))
    b_small = _cv2.resize(b, (8, 8))

    # Compute per-image median thresholds (standard aHash approach)
    median_a = float(np.median(a_small.astype(np.float64).flatten()))
    median_b = float(np.median(b_small.astype(np.float64).flatten()))

    a_bits = (a_small > median_a).astype(np.uint8)
    b_bits = (b_small > median_b).astype(np.uint8)

    # Hamming distance → normalized similarity
    diff = np.abs(a_bits - b_bits).sum()
    max_bits = 64
    return 1.0 - diff / max_bits


# ------------------------------------------------------------------
# Remaining stub methods (M3–M6)
# ------------------------------------------------------------------

    def compute_matches(
        self, pairs_to_check: Optional[Sequence[Tuple[str, str]]] = None
    ) -> List[PairResult]:
        """Run feature detection, matching, and geometric verification.

        Returns computed pair results.
        To be implemented in M3–M4.
        """
        raise NotImplementedError("M3: Implement pairwise matching pipeline")

    def build_graph(self) -> None:
        """Build coverage graph from PairResult objects.

        To be implemented in M4.
        """
        raise NotImplementedError("M4: Implement coverage graph construction")

    def select_subset(self, max_size: Optional[int] = None) -> Tuple[List[str], float]:
        """Run greedy coverage selection. Returns (selected_filenames, coverage_ratio).

        To be implemented in M5.
        """
        raise NotImplementedError("M5: Implement greedy coverage selection")

    def run_benchmark(self) -> dict:
        """Compare selected subset against all baselines.

        Returns a dict keyed by strategy with metric dicts.
        To be implemented in M6.
        """
        raise NotImplementedError("M6: Implement benchmark comparator")

    def close(self) -> None:
        self._session_mgr.close()
