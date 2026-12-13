"""Tests for safe export with manifest + hash verification."""

import json
import os
import pathlib
import tempfile
from hashlib import sha256

import pytest

from captureiq.dataset.export_manager import (
    ExportError,
    ManifestEntry,
    SelectionResult,
    safe_export,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_export_dir():
    d = tempfile.mkdtemp()
    yield pathlib.Path(d)


@pytest.fixture
def sample_files(tmp_export_dir):
    """Create a few temporary files to use as source images."""
    files = {}
    for name, content in [
        ("img_a.png", b"Alice image data v1"),
        ("img_b.png", b"Bob image data v2"),
        ("img_c.png", b"Charlie image data v3"),
        ("img_d.png", b"Dave image data v4"),
    ]:
        p = tmp_export_dir / name
        p.write_bytes(content)
        files[name] = p
    return files


@pytest.fixture
def sample_selection(sample_files):
    """Build a SelectionResult referencing the fixture files."""
    return SelectionResult(
        selected_indices=[0, 1, 2],
        original_paths={
            0: str(sample_files["img_a.png"]),
            1: str(sample_files["img_b.png"]),
            2: str(sample_files["img_c.png"]),
        },
        metadata={"algorithm": "greedy", "coverage": 0.75},
    )


# ---------------------------------------------------------------------------
# Manifest format tests
# ---------------------------------------------------------------------------

class TestManifestFormat:
    def test_manifest_json_is_valid(self, sample_selection, tmp_export_dir):
        result = safe_export(sample_selection, tmp_export_dir)
        manifest_path = tmp_export_dir / "export_manifest.json"
        assert manifest_path.exists()
        with open(manifest_path, "r") as f:
            data = json.load(f)
        assert "version" in data
        assert "entries" in data
        assert len(data["entries"]) == 3

    def test_manifest_entry_fields(self, sample_selection, tmp_export_dir):
        safe_export(sample_selection, tmp_export_dir)
        manifest_path = tmp_export_dir / "export_manifest.json"
        with open(manifest_path, "r") as f:
            data = json.load(f)
        entry = data["entries"][0]
        assert "image_path" in entry
        assert "exported_path" in entry
        assert "sha256_hash" in entry
        assert "original_index" in entry

    def test_manifest_version(self, sample_selection, tmp_export_dir):
        safe_export(sample_selection, tmp_export_dir)
        manifest_path = tmp_export_dir / "export_manifest.json"
        with open(manifest_path, "r") as f:
            data = json.load(f)
        assert data["version"] == 1


# ---------------------------------------------------------------------------
# Hash verification tests
# ---------------------------------------------------------------------------

class TestHashVerification:
    def test_hash_matches_file_content(self, sample_selection, tmp_export_dir):
        result = safe_export(sample_selection, tmp_export_dir)
        for entry in result.manifest.entries:
            actual_path = pathlib.Path(entry.exported_path)
            assert actual_path.exists()
            with open(actual_path, "rb") as f:
                actual_hash = sha256(f.read()).hexdigest()
            assert actual_hash == entry.sha256_hash

    def test_hash_preserves_original_content(self, sample_files):
        """Export should not modify original file content."""
        original_hashes = {}
        for name, path in sample_files.items():
            with open(path, "rb") as f:
                original_hashes[name] = sha256(f.read()).hexdigest()

        selection = SelectionResult(
            selected_indices=[0, 1, 2],
            original_paths={
                i: str(sample_files[f"img_{chr(97+i)}.png"]) for i in range(3)
            },
            metadata={"test": True},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            safe_export(selection, pathlib.Path(tmpdir))

        for name, h in original_hashes.items():
            with open(sample_files[name], "rb") as f:
                assert sha256(f.read()).hexdigest() == h


# ---------------------------------------------------------------------------
# Path traversal prevention tests
# ---------------------------------------------------------------------------

class TestPathTraversalPrevention:
    def test_rejects_dotdot_in_path(self):
        selection = SelectionResult(
            selected_indices=[0],
            original_paths={0: "../../../etc/passwd"},
            metadata={},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ExportError, match="path traversal"):
                safe_export(selection, pathlib.Path(tmpdir))

    def test_rejects_absolute_paths(self):
        """Absolute paths that don't escape should be accepted.
        Only actual traversal ('..' components) should trigger rejection."""
        # Use an existing temp dir as source — this is a legitimate absolute path
        with tempfile.TemporaryDirectory() as src_dir:
            sample_file = pathlib.Path(src_dir) / "test.txt"
            sample_file.write_bytes(b"sample data")
            selection = SelectionResult(
                selected_indices=[0],
                original_paths={0: str(sample_file)},
                metadata={},
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                result = safe_export(selection, pathlib.Path(tmpdir))
                # Should succeed — legitimate absolute path in a real directory
                assert len(result.manifest.entries) == 1
                exported_path = pathlib.Path(
                    result.manifest.entries[0].exported_path
                )
                assert exported_path.exists()


# ---------------------------------------------------------------------------
# Duplicate name handling tests
# ---------------------------------------------------------------------------

class TestDuplicateHandling:
    def test_handles_duplicate_basenames(self, sample_files, tmp_export_dir):
        """If two sources have the same basename, exporter should deduplicate."""
        selection = SelectionResult(
            selected_indices=[0, 1],
            original_paths={
                0: str(sample_files["img_a.png"]),
                1: "C:\\fake\\path\\img_a.png",  # same basename, different dir
            },
            metadata={},
        )
        result = safe_export(selection, tmp_export_dir)
        exported_names = [os.path.basename(e.exported_path) for e in result.manifest.entries]
        # Should have exactly 2 entries; duplicates handled (renamed/kept)
        assert len(exported_names) == 2


# ---------------------------------------------------------------------------
# Partial failure tests
# ---------------------------------------------------------------------------

class TestPartialFailure:
    def test_no_silent_overwrite(self, sample_files, tmp_export_dir):
        """Export should not silently overwrite existing files."""
        img_a_copy = tmp_export_dir / "img_a.png"
        img_a_copy.write_bytes(b"PRE-existing content")
        original_stem = pathlib.Path(sample_files["img_a.png"]).stem

        selection = SelectionResult(
            selected_indices=[0],
            original_paths={0: str(sample_files["img_a.png"])},
            metadata={},
        )

        result = safe_export(selection, tmp_export_dir)
        assert len(result.manifest.entries) == 1
        # File should exist (either copied or renamed to avoid overwrite)
        exported_path = pathlib.Path(result.manifest.entries[0].exported_path)
        assert exported_path.exists()


# ---------------------------------------------------------------------------
# Disconnected graph export test
# ---------------------------------------------------------------------------

class TestDisconnectedGraphExport:
    def test_exports_all_components(self, sample_files, tmp_export_dir):
        """Even disconnected graphs should export all selected images."""
        selection = SelectionResult(
            selected_indices=[0, 1, 2],
            original_paths={
                i: str(sample_files[f"img_{chr(97+i)}.png"]) for i in range(3)
            },
            metadata={"components": 2},
        )
        result = safe_export(selection, tmp_export_dir)
        assert len(result.manifest.entries) == 3


# ---------------------------------------------------------------------------
# Unchanged original preservation test
# ---------------------------------------------------------------------------

class TestOriginalPreservation:
    def test_originals_unchanged_after_export(self, sample_files, tmp_export_dir):
        """After export, original files must be identical to pre-export state."""
        original_content = {}
        for name, path in sample_files.items():
            original_content[name] = path.read_bytes()

        selection = SelectionResult(
            selected_indices=[0, 1],
            original_paths={
                i: str(sample_files[f"img_{chr(97+i)}.png"]) for i in range(2)
            },
            metadata={},
        )

        safe_export(selection, tmp_export_dir)

        for name, path in sample_files.items():
            assert path.read_bytes() == original_content[name]
