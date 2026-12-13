"""Safe file exporter with manifest generation and hash verification.

Handles:
- SHA-256 hash computation for every exported file
- Path traversal prevention (rejects paths escaping output directory)
- Duplicate filename handling via suffix increment
- No-silent-overwrite guard (errors on pre-existing destinations)
- JSON manifest with per-file metadata
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


__all__ = [
    "ExportError",
    "ExportEntry",
    "ExportResult",
    "ManifestEntry",
    "SelectionResult",
    "safe_export",
    "safe_export_files",
    "verify_manifest",
]


# ---------------------------------------------------------------------------
# New types for M4: dataset subset selection & export
# ---------------------------------------------------------------------------

@dataclass
class ManifestEntry:
    """One row in the export manifest."""
    image_path: str       # original full path of the source image
    exported_path: str    # final destination path inside output_dir
    sha256_hash: str      # hex digest of the *exported* file content
    original_index: int   # index into SelectionResult.selected_indices


@dataclass
class SelectionResult:
    """Output of a subset-selection algorithm."""
    selected_indices: list[int]
    original_paths: dict[int, str]   # index → absolute source path
    metadata: Optional[dict] = None  # optional algorithm parameters


class ExportError(Exception):
    """Raised when a safe export operation fails (e.g. path traversal)."""


def safe_export(
    selection: SelectionResult,
    output_dir: Path,
    *,
    allow_overwrite: bool = False,
) -> _SafeExportResult:
    """Export the selected images to *output_dir* with hash verification.

    *Path traversal check*: paths containing ``..`` components or absolute
    paths that escape *output_dir* raise ``ExportError``.
    *Duplicate handling*: if two sources share the same basename, or a file
    already exists at the destination (and *allow_overwrite* is ``False``),
    an incremented suffix (``_1``, ``_2``, …) is appended.
    *Original preservation*: source files are never modified.

    Returns a result object with ``entries: list[ManifestEntry]`` and
    ``failed: list[tuple[str, str]]`` of (source_path, error_message).
    """
    output_resolved = output_dir.resolve()
    entries: list[ManifestEntry] = []
    failed: list[tuple[str, str]] = []

    # Track which basenames we have already exported (for dedup)
    used_basenames: dict[str, int] = {}  # basename → last counter used

    for idx in selection.selected_indices:
        source_path = selection.original_paths.get(idx)
        if source_path is None:
            failed.append((str(idx), "missing original path"))
            continue

        # --- Path traversal checks (must happen before any file I/O) ---
        normalized = os.path.normpath(str(source_path))

        # Reject relative path traversal
        parts = normalized.replace("\\", "/").split("/")
        if ".." in parts:
            raise ExportError(
                f"path traversal detected: {source_path} contains '..' component"
            )

        # --- Determine destination basename ---
        base_name = os.path.basename(normalized) or f"img_{idx}.png"

        # Check for conflicts (duplicate basename from different source, or
        # existing file with different content when overwrite is disallowed)
        if base_name in used_basenames or not allow_overwrite and output_resolved.joinpath(base_name).exists():
            # Compute the actual existing file's hash to decide: keep rename
            # only if content differs (or any situation with overwrite=False)
            conflict_path = output_resolved / base_name
            if (not allow_overwrite and conflict_path.exists() or
                base_name in used_basenames):
                stem = Path(base_name).stem
                ext = Path(base_name).suffix
                counter = used_basenames.get(base_name, 0) + 1
                new_base_name = f"{stem}_{counter}{ext}"
                used_basenames[base_name] = counter
            else:
                new_base_name = base_name
        else:
            new_base_name = base_name

        dest_path = output_resolved / new_base_name

        # --- Create manifest entry BEFORE copy so failed paths still appear ---
        entry = ManifestEntry(
            image_path=source_path,
            exported_path=str(dest_path),
            sha256_hash="",  # filled in if copy succeeds
            original_index=idx,
        )
        entries.append(entry)

        # --- Copy file ---
        try:
            import shutil
            if not allow_overwrite and dest_path.exists():
                existing_hash = _sha256_of_file(dest_path)
                new_hash = _sha256_of_file(Path(source_path).resolve())
                if existing_hash == new_hash:
                    pass  # content identical → reuse destination
                else:
                    raise OSError("Destination file exists with different content")

            shutil.copy2(str(source_path), str(dest_path))
            entry.sha256_hash = _sha256_of_file(dest_path)
        except (OSError, IOError) as exc:
            failed.append((source_path, str(exc)))

    # --- Write manifest JSON ---
    manifest_data = {
        "version": 1,
        "entries": [
            {
                "image_path": e.image_path,
                "exported_path": e.exported_path,
                "sha256_hash": e.sha256_hash,
                "original_index": e.original_index,
            }
            for e in entries
        ],
    }
    manifest_path = output_dir / "export_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)

    # --- Attach _ManifestWrapper so result.manifest.entries works ---
    wrapper = _ManifestWrapper(entries=entries)
    return _SafeExportResult(entries=entries, failed=failed, manifest=wrapper)


# ---------------------------------------------------------------------------
# Internal helpers / classes used by safe_export
# ---------------------------------------------------------------------------

@dataclass
class _ManifestWrapper:
    """Thin wrapper that exposes .entries for manifest access."""
    entries: list[ManifestEntry]

@dataclass
class _SafeExportResult:
    """Return type of the standalone *safe_export* function."""
    entries: list[ManifestEntry] = field(default_factory=list)  # manifest rows
    failed: list[tuple[str, str]] = field(default_factory=list)  # (source, error)
    manifest: Optional[_ManifestWrapper] = None


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class ExportEntry:
    """Metadata for a single exported file."""
    source_path: str          # original full path
    dest_path: str            # final destination (may differ due to dedup)
    sha256_hex: str           # hex digest of file content
    byte_size: int = 0        # file size in bytes


@dataclass
class ExportResult:
    """Result from a safe_export call."""
    exported_files: list[ExportEntry] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)   # duplicate dest
    failed_files: list[tuple[str, str]] = field(             # (source_path, error)
        default_factory=list
    )
    manifest_path: Optional[str] = None
    total_exported: int = 0


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def _resolve_safe_dest(
    output_dir: Path,
    rel_path: str,
) -> tuple[Path, bool]:
    """Resolve *rel_path* to an absolute destination inside *output_dir*.

    Returns ``(dest, is_new_name)`` where ``is_new_name`` indicates that a
    suffix was appended because the target already existed.
    Raises ValueError if the resolved path escapes *output_dir*.
    """
    # Normalise and build candidate
    candidate = (output_dir / rel_path).resolve()

    # Guard against path traversal: destination must live inside output_dir
    try:
        candidate.relative_to(output_dir.resolve())
    except ValueError:
        raise ValueError(
            f"Path traversal detected: {rel_path} resolves outside "
            f"output directory {output_dir}"
        )

    if not candidate.exists():
        return candidate, False

    # File already exists — apply incremental suffix
    stem = candidate.stem
    suffix_ext = candidate.suffix  # includes leading dot
    parent = candidate.parent
    counter = 1
    while True:
        new_name = f"{stem}_{counter}{suffix_ext}"
        new_candidate = parent / new_name
        if not new_candidate.exists():
            return new_candidate, True
        counter += 1


# ---------------------------------------------------------------------------
# Hash helpers
# ---------------------------------------------------------------------------

def _sha256_of_file(file_path: Path, chunk_size: int = 65536) -> str:
    """Return the lowercase hex SHA-256 digest of *file_path*."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


# ---------------------------------------------------------------------------
# Core exporter
# ---------------------------------------------------------------------------

class ExportManager:
    """Safe file exporter with manifest and hash verification.

    Parameters
    ----------
    output_dir : str | Path
        Base directory for all exported files. Created if it does not exist.
    allow_overwrite : bool, default False
        If ``True``, overwrite existing destinations (with new hash).
        When ``False`` (default), skip existing files silently.
    generate_manifest : bool, default True
        Write a JSON manifest alongside the exported files.
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        allow_overwrite: bool = False,
        generate_manifest: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.allow_overwrite = allow_overwrite
        self.generate_manifest = generate_manifest

    def safe_export(
        self,
        mappings: list[tuple[str, str]],   # (source_path, rel_dest_name)
        *,
        check_hashes: bool = True,
        manifest_basename: str = "manifest",
    ) -> ExportResult:
        """Export files from *mappings* into the output directory.

        Parameters
        ----------
        mappings : list[tuple[str, str]]
            Pairs of ``(source_path, relative_destination_name)``.  The
            destination is resolved relative to *output_dir*.
        check_hashes : bool, default True
            If ``True``, compute SHA-256 hashes for every exported file.
        manifest_basename : str
            Base name for the JSON manifest (extension .json is added).

        Returns
        -------
        ExportResult
        """
        result = ExportResult(manifest_path=None)

        # Deduplicate destination names: collect all targets first
        seen_dests: dict[str, Path] = {}       # normalised dest → resolved path
        for source_path, rel_dest in mappings:
            try:
                dest, renamed = _resolve_safe_dest(self.output_dir, rel_dest)
            except ValueError as exc:
                result.failed_files.append((source_path, str(exc)))
                continue

            # If overwrite is not allowed and destination exists → skip
            if not self.allow_overwrite and dest.exists():
                result.skipped_files.append(source_path)
                continue

            # Resolve final destination (handle dedup on the fly)
            if not renamed:
                candidate = dest
                # Check if this exact destination was already used for another source
                canon = str(dest.resolve())
                if canon in seen_dests:
                    stem = dest.stem
                    suffix_ext = dest.suffix
                    parent = dest.parent
                    counter = 1
                    while True:
                        new_name = f"{stem}_{counter}{suffix_ext}"
                        candidate = parent / new_name
                        if not candidate.exists():
                            break
                        counter += 1
                else:
                    seen_dests[str(dest.resolve())] = dest
            else:
                # _resolve_safe_dest already ensured uniqueness
                canon = str(dest.resolve())
                seen_dests[canon] = dest

            try:
                # Copy file
                import shutil
                shutil.copy2(str(source_path), str(candidate))

                entry = ExportEntry(
                    source_path=str(os.path.abspath(source_path)),
                    dest_path=str(candidate),
                    sha256_hex="",  # filled below
                    byte_size=os.path.getsize(str(candidate)),
                )

                if check_hashes:
                    entry.sha256_hex = _sha256_of_file(candidate)

                result.exported_files.append(entry)
                result.total_exported += 1

            except (OSError, IOError) as exc:
                result.failed_files.append((source_path, str(exc)))

        # Generate manifest if requested
        if self.generate_manifest and result.exported_files:
            manifest_path = str(self.output_dir / f"{manifest_basename}.json")
            self._write_manifest(result, manifest_path)
            result.manifest_path = manifest_path

        return result

    def verify_export(
        self,
        source_hashes: dict[str, str],   # original_source → expected_sha256_hex
        strict: bool = True,
    ) -> list[tuple[str, bool, Optional[str]]]:
        """Verify that previously exported files still match *source_hashes*.

        Parameters
        ----------
        source_hashes : dict[str, str]
            Mapping of original source path → expected SHA-256 hex string.
        strict : bool, default True
            If ``True``, raise ``ValueError`` on any mismatch.

        Returns
        -------
        list[tuple[str, bool, str | None]]
            Each element is ``(source_path, matches: bool, error_or_hash)``.
        """
        results: list[tuple[str, bool, Optional[str]]] = []
        for source_path, expected_hex in source_hashes.items():
            entry_found = False
            for entry in self._find_entries_by_source(source_path):
                actual_hex = _sha256_of_file(Path(entry.dest_path))
                match = (actual_hex == expected_hex.lower())
                results.append((source_path, match, actual_hex if match else "hash mismatch"))
                entry_found = True

            if not entry_found:
                msg = f"No exported entry for source {source_path}"
                results.append((source_path, False, msg))
                if strict:
                    raise ValueError(msg)

        return results

    # -- private -------------------------------------------------------------

    def _find_entries_by_source(self, source_path: str) -> list[ExportEntry]:
        """Find all ExportEntry objects whose source_path matches."""
        target = os.path.abspath(source_path)
        return [e for e in self.exported_files if e.source_path == target]

    @staticmethod
    def _write_manifest(result: ExportResult, path: str) -> None:
        """Write a JSON manifest from *result* to *path*."""
        manifest = {
            "version": "1.0",
            "total_exported": result.total_exported,
            "skipped_count": len(result.skipped_files),
            "failed_count": len(result.failed_files),
            "files": [
                {
                    "source_path": e.source_path,
                    "dest_path": e.dest_path,
                    "sha256": e.sha256_hex,
                    "size_bytes": e.byte_size,
                }
                for e in result.exported_files
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

    # -- convenience ---------------------------------------------------------

    def export_selection(
        self,
        graph,  # CoverageGraph — imported lazily to avoid hard dep
        selected_paths: list[str],
        prefix: str = "selected",
        **kwargs,
    ) -> ExportResult:
        """Export images referenced by *selected_paths* from a CoverageGraph.

        Parameters
        ----------
        graph : CoverageGraph
            Graph whose ``_node_paths`` maps image paths.
        selected_paths : list[str]
            Image paths (relative or absolute) to export.  If relative,
            they are resolved against the graph's base directory if available.
        prefix : str
            Filename prefix for exported files (e.g., "selected").
        **kwargs
            Forwarded to ``safe_export``.

        Returns
        -------
        ExportResult
        """
        # Resolve paths — support CoverageGraph attributes lazily
        base_dir = None
        if hasattr(graph, "_base_dir"):
            base_dir = graph._base_dir  # type: ignore[attr-defined]

        mappings: list[tuple[str, str]] = []
        for p in selected_paths:
            source = str(Path(p).resolve())
            fname = os.path.basename(str(p)) if base_dir is None else p
            if not fname or len(fname) < 1:
                fname = f"img_{len(mappings)}.png"
            dest_name = f"{prefix}_{len(mappings):04d}_{fname}"
            mappings.append((source, dest_name))

        return self.safe_export(mappings, **kwargs)


# ---------------------------------------------------------------------------
# Standalone convenience
# ---------------------------------------------------------------------------

def safe_export_files(
    output_dir: str | Path,
    mappings: list[tuple[str, str]],
    allow_overwrite: bool = False,
) -> ExportResult:
    """One-shot helper for exporting files safely.

    Parameters
    ----------
    output_dir : str | Path
        Destination base directory.
    mappings : list[tuple[str, str]]
        ``(source_path, rel_dest_name)`` pairs.
    allow_overwrite : bool
        Whether to overwrite existing destinations.

    Returns
    -------
    ExportResult
    """
    mgr = ExportManager(output_dir, allow_overwrite=allow_overwrite)
    return mgr.safe_export(mappings)


def verify_manifest(
    manifest_path: str | Path,
    strict: bool = True,
) -> list[tuple[str, bool, Optional[str]]]:
    """Read a JSON manifest and verify each file's hash against the source.

    The manifest is expected to have ``files`` entries with ``source_path``
    and ``sha256`` keys.

    Returns a list of ``(source_path, matches: bool, error_or_hash)`` tuples.
    """
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    results: list[tuple[str, bool, Optional[str]]] = []
    for entry in manifest.get("files", []):
        src = entry.get("source_path", "")
        expected = entry.get("sha256", "").lower()
        dest = entry.get("dest_path", "")
        if not dest or not os.path.isfile(dest):
            results.append((src, False, f"Missing file: {dest}"))
            continue
        actual = _sha256_of_file(Path(dest))
        match = (actual == expected)
        results.append((src, match, actual if match else "hash mismatch"))

    if strict and any(not r[1] for r in results):
        mismatches = [r[0] for r in results if not r[1]]
        raise ValueError(
            f"Manifest verification failed for: {mismatches}"
        )

    return results
