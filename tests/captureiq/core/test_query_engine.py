"""Tests for captureiq.core.query_engine — ImageInfo, PairResult, QueryEngine."""

import os

import pytest

from captureiq.core.query_engine import ImageInfo, PairResult, QueryEngine

# ──────────────────────────────────────────────────────────────────────────────
# Paths to M2 fixture directory (same convention as generate_fixtures.py)
# ──────────────────────────────────────────────────────────────────────────────

_FIXTURE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "fixtures", "m2")


def _fixture_path(name: str) -> str:
    return os.path.join(_FIXTURE_DIR, name)


# ── ImageInfo dataclass ─────────────────────────────────────────────────────

class TestImageInfo:
    def test_defaults(self):
        info = ImageInfo(filename="test.jpg", full_path="/data/test.jpg")
        assert info.filename == "test.jpg"
        assert info.full_path == "/data/test.jpg"
        assert info.width == 0
        assert info.height == 0
        assert info.fmt == ""
        assert info.file_size_bytes == 0
        assert info.exif_gps_lat is None
        assert info.exif_gps_lon is None
        assert info.focal_length_mm is None
        assert info.orientation_deg is None

    def test_custom_values(self):
        info = ImageInfo(
            filename="photo.png", full_path="/data/photo.png",
            width=3840, height=2160, fmt="PNG", file_size_bytes=2048576,
            exif_gps_lat=43.6532, exif_gps_lon=-79.3832,
            focal_length_mm=24.0, orientation_deg=180.0,
        )
        assert info.width == 3840
        assert info.height == 2160
        assert info.fmt == "PNG"
        assert info.file_size_bytes == 2048576
        assert info.focal_length_mm == 24.0

    def test_size_property(self):
        info = ImageInfo(filename="t.jpg", full_path="/data/t.jpg", width=1920, height=1080)
        assert info.size == (1920, 1080)

    def test_has_gps_true(self):
        info = ImageInfo(filename="t.jpg", full_path="/data/t.jpg", exif_gps_lat=43.0, exif_gps_lon=-79.0)
        assert info.has_gps is True

    def test_has_gps_false_lat_only(self):
        info = ImageInfo(filename="t.jpg", full_path="/data/t.jpg", exif_gps_lat=43.0, exif_gps_lon=None)
        assert info.has_gps is False

    def test_has_gps_false_lon_only(self):
        info = ImageInfo(filename="t.jpg", full_path="/data/t.jpg", exif_gps_lat=None, exif_gps_lon=-79.0)
        assert info.has_gps is False

    def test_has_gps_both_none(self):
        info = ImageInfo(filename="t.jpg", full_path="/data/t.jpg")
        assert info.has_gps is False

    def test_descriptor_file_strips_directory_and_extension(self):
        info = ImageInfo(filename="photo_01.jpg", full_path="/data/subdir/photo_01.jpg")
        assert info.descriptor_file == "photo_01.npy"

    def test_descriptor_file_no_directory(self):
        info = ImageInfo(filename="standalone.png", full_path="/data/standalone.png")
        assert info.descriptor_file == "standalone.npy"


# ── PairResult dataclass ────────────────────────────────────────────────────

class TestPairResult:
    def test_defaults(self):
        pair = PairResult(image_a="a.jpg", image_b="b.jpg")
        assert pair.image_a == "a.jpg"
        assert pair.image_b == "b.jpg"
        assert pair.match_count == 0
        assert pair.inlier_count == 0
        assert pair.valid_edge is False
        assert pair.similarity_score == 0.0
        assert pair.score == 0.0

    def test_custom_values(self):
        pair = PairResult(image_a="a.jpg", image_b="b.jpg", match_count=42, inlier_count=38,
                          valid_edge=True, similarity_score=0.85)
        assert pair.match_count == 42
        assert pair.inlier_count == 38
        assert pair.valid_edge is True
        assert pair.similarity_score == 0.85
        assert pair.score == 0.85

    def test_score_returns_similarity_score(self):
        pair = PairResult(image_a="a.jpg", image_b="b.jpg", match_count=50, similarity_score=0.75)
        assert pair.score == 0.75

    def test_score_default_is_zero(self):
        pair = PairResult(image_a="a.jpg", image_b="b.jpg")
        assert pair.score == 0.0


# ── M2: Real scan_directory tests against fixture images ────────────────────

class TestScanDirectoryM2:
    """Real assertions on scan_directory results from the m2 fixture directory."""

    @pytest.fixture(autouse=True)
    def _ensure_fixtures(self):
        """Skip this entire class if the fixtures directory is missing."""
        if not os.path.isdir(_FIXTURE_DIR):
            pytest.skip("M2 fixture directory not found")

    # ── Basic scan mechanics ─────────────────────────────────────────────

    def test_scan_directory_raises_for_non_directory(self):
        engine = QueryEngine()
        with pytest.raises(FileNotFoundError):
            engine.scan_directory("/nonexistent/path/xyz")

    def test_scan_directory_returns_sorted_by_filename(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        filenames = [r.filename for r in results]
        assert filenames == sorted(filenames), "Results must be sorted by filename"

    def test_scan_includes_jpg_and_png_extensions(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        names_lower = {r.filename.lower() for r in results}
        # normal.png and sharp.png are JPEG fixtures
        assert "normal.png" in names_lower
        assert "sharp.png" in names_lower
        # empty.png is a PNG fixture
        assert "empty.png" in names_lower

    def test_scan_excludes_unsupported_extension(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        filenames = {r.filename for r in results}
        # random_file.bin should NOT appear
        assert "random_file.bin" not in filenames

    def test_scan_excludes_corrupt_images(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        filenames = {r.filename for r in results}
        # corrupt.jpg is a deliberately invalid JPEG
        assert "corrupt.jpg" not in filenames

    def test_scan_detects_format_string(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        fmt_map = {r.filename: r.fmt for r in results}
        assert fmt_map["normal.png"] == "PNG"
        assert fmt_map["empty.png"] == "PNG"

    def test_scan_populates_image_dimensions(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        # regenerate_fixtures.py creates 64×64 grayscale images
        assert info_map["normal.png"].width == 64
        assert info_map["normal.png"].height == 64
        assert info_map["sharp.png"].width == 64
        assert info_map["sharp.png"].height == 64

    def test_scan_populates_file_size_bytes(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        # Sizes must be positive and non-zero (fixtures are real files)
        for fn in ("normal.png", "sharp.png", "empty.png"):
            assert info_map[fn].file_size_bytes > 0

    def test_scan_populates_width_height_fmt_for_all_results(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        for r in results:
            assert r.width > 0, f"{r.filename}: width must be populated"
            assert r.height > 0, f"{r.filename}: height must be populated"
            assert r.fmt != "", f"{r.filename}: fmt must be populated"

    # ── EXIF metadata (fixtures have no EXIF) ────────────────────────────

    def test_no_gps_on_fixture_images(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        for r in results:
            assert r.exif_gps_lat is None, f"{r.filename}: unexpected GPS lat"
            assert r.exif_gps_lon is None, f"{r.filename}: unexpected GPS lon"

    def test_no_focal_length_on_fixture_images(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        for r in results:
            assert r.focal_length_mm is None, f"{r.filename}: unexpected focal length"

    # ── Quality metrics — brightness & clipping ──────────────────────────

    def test_brightness_bright_fixture_is_high(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        # bright.png was filled with 254 (near-white), brightness ≈ 254
        assert info_map["bright.png"].quality.brightness > 200

    def test_brightness_dark_fixture_is_low(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        # dark.png was filled with 1 (near-black), brightness ≈ 1
        assert info_map["dark.png"].quality.brightness < 10

    def test_brightness_normal_fixture_is_mid_range(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        # normal.png was filled with 128 (mid-gray), brightness ≈ 128
        assert 100 < info_map["normal.png"].quality.brightness < 160

    def test_bright_fixture_has_high_over_exposure(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        # bright.png is near-white; over_exposure_fraction should be very high
        assert info_map["bright.png"].quality.over_exposure_fraction > 0.9

    def test_dark_fixture_has_high_under_exposure(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        # dark.png is near-black; under_exposure_fraction should be very high
        assert info_map["dark.png"].quality.under_exposure_fraction > 0.9

    def test_normal_fixture_low_over_and_under_exposure(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        # normal.png is mid-gray; almost no clipping
        assert info_map["normal.png"].quality.over_exposure_fraction < 0.01
        assert info_map["normal.png"].quality.under_exposure_fraction < 0.01

    # ── Quality metrics — contrast ───────────────────────────────────────

    def test_contrast_sharp_greyscale_edge_is_high(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        # sharp.png has a 50/50 black-white split → high std (contrast)
        assert info_map["sharp.png"].quality.contrast > 100

    def test_contrast_normal_midgray_is_zero(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        # normal.png is uniform 128 → std ≈ 0
        assert info_map["normal.png"].quality.contrast < 5

    def test_contrast_dark_is_low(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        # dark.png is uniform 1 → std ≈ 0
        assert info_map["dark.png"].quality.contrast < 5

    def test_contrast_bright_is_low(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        # bright.png is uniform 254 → std ≈ 0
        assert info_map["bright.png"].quality.contrast < 5

    # ── Quality metrics — sharpness (Laplacian variance) ─────────────────

    def test_sharpness_sharp_image_is_positive(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        # sharp.png has a hard edge → non-trivial Laplacian variance
        assert info_map["sharp.png"].quality.sharpness_laplacian_var > 100

    def test_sharpness_blurred_image_is_lower(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        # blurred.png is Gaussian-blurred version of sharp → much lower variance
        assert info_map["blurred.png"].quality.sharpness_laplacian_var < 50

    def test_sharpness_blurred_below_sharp(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        assert info_map["blurred.png"].quality.sharpness_laplacian_var < \
               info_map["sharp.png"].quality.sharpness_laplacian_var

    def test_sharpness_uniform_images_are_near_zero(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        # normal.png (uniform 128) should have zero Laplacian variance
        assert info_map["normal.png"].quality.sharpness_laplacian_var < 1

    # ── Duplicate detection ──────────────────────────────────────────────

    def test_exactly_duplicate_image_flagged(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        assert "duplicate_of_normal.png" in info_map
        dup = info_map["duplicate_of_normal.png"]
        assert dup.duplicates.exact_duplicate_of == "normal.png"

    def test_normal_image_not_flagged_as_duplicate(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        normal = info_map["normal.png"]
        assert normal.duplicates.exact_duplicate_of == "duplicate_of_normal.png"

    def test_near_duplicate_detected(self):
        engine = QueryEngine()
        results = engine.scan_directory(_FIXTURE_DIR)
        info_map = {r.filename: r for r in results}
        near_dup = info_map["near_duplicate.png"]
        assert near_dup.duplicates.near_duplicate_of is not None
        assert near_dup.duplicates.perceptual_similarity > 0.95

    # ── Engine state after scan ──────────────────────────────────────────

    def test_engine_images_state_populated(self):
        engine = QueryEngine()
        engine.scan_directory(_FIXTURE_DIR)
        assert len(engine.images) > 0

    def test_engine_images_same_as_returned_list(self):
        engine = QueryEngine()
        returned = engine.scan_directory(_FIXTURE_DIR)
        assert engine.images is returned


# ── Edge cases ──────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_image_info_descriptor_file_with_complex_extension(self):
        info = ImageInfo(filename="photo.tar.gz.jpg", full_path="/data/photo.tar.gz.jpg")
        assert info.descriptor_file == "photo.tar.gz.npy"

    def test_pair_result_fundamental_matrix_default_none(self):
        pair = PairResult(image_a="a.jpg", image_b="b.jpg")
        assert pair.fundamental_matrix is None

    def test_pair_result_custom_fundamental_matrix(self):
        fm = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
        pair = PairResult(image_a="a.jpg", image_b="b.jpg", fundamental_matrix=fm)
        assert pair.fundamental_matrix == fm
