"""Build the v0.1.0 source release archive plus manifest and SHA-256 sums.

Usage:
    python scripts\build_release.py [--output release]

The archive is built from an explicit include list (root packaging files,
src/captureiq, the captureiq/ mirror, tests, release scripts, docs,
benchmark JSONs, demo datasets, and screenshots). Root clutter
(analysis.db, diagnostic scripts, output logs) is deliberately excluded.

Outputs (under the release directory):
    CaptureIQ3D-0.1.0-src.zip
    CaptureIQ3D-0.1.0-manifest.json
    CaptureIQ3D-0.1.0-SHA256SUMS
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ROOT_FILES = [
    "README.md",
    "LICENSE",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CITATION.cff",
    "THIRD_PARTY_NOTICES.md",
    "pyproject.toml",
    "MANIFEST.in",
    "requirements.txt",
    "requirements-lock.txt",
    "requirements-dev.txt",
]

# Tests: include test modules and shared packages, exclude diagnostic scripts.
TEST_INCLUDES = [
    "tests/__init__.py",
    "tests/test_database_threading.py",
    "tests/test_image_quality.py",
    "tests/test_m3_matcher.py",
    "tests/test_m4_export.py",
    "tests/test_m4_readiness.py",
    "tests/test_m5_api.py",
    "tests/test_m7_benchmark.py",
    "tests/test_m7_export.py",
    "tests/test_m8_performance.py",
    "tests/test_m8_security.py",
    "tests/captureiq/__init__.py",
    "tests/captureiq/core/__init__.py",
    "tests/captureiq/core/test_config.py",
    "tests/captureiq/core/test_database.py",
    "tests/captureiq/core/test_query_engine.py",
]

# Demo datasets and per-dataset README/manifest files.
DEMO_DIRS = ["demo_project", "demo_portrait", "demo_mixed"]

DOCS_FILES = [
    "docs/ARCHITECTURE.md",
    "docs/BENCHMARK.md",
    "docs/VALIDATION.md",
]
DOCS_DIAGRAMS = [
    "docs/diagrams/system.mmd",
    "docs/diagrams/pipeline.mmd",
    "docs/diagrams/release_flow.mmd",
]

SCREENSHOTS = [
    "docs/screenshots/01-dashboard.png",
    "docs/screenshots/02-project-imported.png",
    "docs/screenshots/03-analysis-progress.png",
    "docs/screenshots/04-results.png",
    "docs/screenshots/capture_report.json",
]

BENCHMARK_FILES = [
    "benchmarks/synthetic.json",
    "benchmarks/portrait.json",
    "benchmarks/mixed.json",
]
RELEASE_FILES = [
    "release/ACCEPTANCE_REPORT.md",
]


def _walk_source_files(directory: str, skip_names: set[str] | None = None) -> list[str]:
    skip = skip_names or set()
    found: list[str] = []
    for base, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache")]
        for name in files:
            if name in skip:
                continue
            found.append(os.path.relpath(os.path.join(base, name), ROOT).replace("\\", "/"))
    return sorted(found)


def build_file_list() -> list[str]:
    files: set[str] = set()

    for name in ROOT_FILES:
        if os.path.isfile(os.path.join(ROOT, name)):
            files.add(name)

    # src tree: all Python files under src/captureiq
    for rel in _walk_source_files(os.path.join(ROOT, "src", "captureiq")):
        files.add(rel)

    # captureiq mirror: all Python files under captureiq (kept identical)
    for rel in _walk_source_files(os.path.join(ROOT, "captureiq")):
        files.add(rel)

    for rel in TEST_INCLUDES:
        if os.path.isfile(os.path.join(ROOT, rel)):
            files.add(rel)
    # Any additional test modules discovered, excluding diagnostics.
    for rel in _walk_source_files(os.path.join(ROOT, "tests")):
        if os.path.basename(rel).startswith("diag"):
            continue
        files.add(rel)

    # scripts: release-relevant scripts (generator, benchmark, screenshot
    # capture, setup, build/verify) — exclude nothing else at top level.
    for rel in _walk_source_files(os.path.join(ROOT, "scripts")):
        files.add(rel)

    for rel in DOCS_FILES + DOCS_DIAGRAMS + SCREENSHOTS + BENCHMARK_FILES + RELEASE_FILES:
        if os.path.isfile(os.path.join(ROOT, rel)):
            files.add(rel)

    for demo in DEMO_DIRS:
        demo_dir = os.path.join(ROOT, demo)
        if not os.path.isdir(demo_dir):
            continue
        for base, dirs, fs in os.walk(demo_dir):
            for name in fs:
                rel = os.path.relpath(os.path.join(base, name), ROOT).replace("\\", "/")
                files.add(rel)

    return sorted(files)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(output_dir: str) -> dict:
    files = build_file_list()
    os.makedirs(output_dir, exist_ok=True)

    archive_name = "CaptureIQ3D-0.1.0-src.zip"
    archive_path = os.path.join(output_dir, archive_name)

    manifest_entries: list[dict] = []
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in files:
            full = os.path.join(ROOT, rel)
            if not os.path.isfile(full):
                continue
            zf.write(full, rel)
            manifest_entries.append(
                {
                    "path": rel,
                    "sha256": sha256_file(full),
                    "size_bytes": os.path.getsize(full),
                }
            )

    manifest = {
        "tool": "CaptureIQ3D",
        "version": "0.1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "archive": archive_name,
        "files": manifest_entries,
    }
    manifest_path = os.path.join(output_dir, "CaptureIQ3D-0.1.0-manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    sums_path = os.path.join(output_dir, "CaptureIQ3D-0.1.0-SHA256SUMS")
    with open(sums_path, "w", encoding="utf-8") as handle:
        for entry in manifest_entries:
            handle.write(f"{entry['sha256']}  {entry['path']}\n")

    return {
        "archive": archive_path,
        "manifest": manifest_path,
        "sums": sums_path,
        "file_count": len(manifest_entries),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=os.path.join("release"), help="Output directory.")
    args = parser.parse_args(argv)

    result = build(os.path.abspath(args.output))
    print(f"Archive: {result['archive']}")
    print(f"Manifest: {result['manifest']}")
    print(f"SHA256SUMS: {result['sums']}")
    print(f"Files included: {result['file_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
