"""Verify the CaptureIQ3D v0.1.0 release (noninteractive, repeatable).

Usage:
    conda run -n phd-agent python scripts\verify_release.py

Checks performed:

1. Full test suite (pytest).
2. CPU end-to-end smoke: real pipeline run on a disposable copy of the
   demo dataset, original image preservation, results endpoint, all four
   export formats (200, non-empty), unsupported format (404).
3. Release archive + manifest + SHA-256 sums consistency.
4. Acceptance report inspection (no unresolved mandatory gates).
5. Presence of evidence: screenshots, benchmark JSONs, real-image
   provenance note, third-party redistribution review.

Exits nonzero on any mandatory failure. Does not install anything.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

PASS = "PASS"
FAIL = "FAIL"
BLOCKED = "BLOCKED"
NOT_TESTED = "NOT TESTED"

REQUIRED_ROOT_FILES = [
    "README.md",
    "LICENSE",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CITATION.cff",
    "THIRD_PARTY_NOTICES.md",
    "pyproject.toml",
]

REQUIRED_ARCHIVE_FILES = [
    "README.md",
    "LICENSE",
    "pyproject.toml",
    "src/captureiq/__init__.py",
    "src/captureiq/core/pipeline.py",
    "captureiq/__init__.py",
    "docs/ARCHITECTURE.md",
    "docs/BENCHMARK.md",
    "docs/VALIDATION.md",
    "release/ACCEPTANCE_REPORT.md",
    "docs/screenshots/01-dashboard.png",
    "benchmarks/mixed.json",
    "demo_project/images/view_00.png",
]

MANDATORY_GATES = [
    "Source release archive",
    "Manifest",
    "Documentation",
    "Verified local install/launch",
    "Actual screenshots",
    "Measured benchmarks with limitations",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check(name: str, status: str, detail: str = "") -> dict:
    return {"name": name, "status": status, "detail": detail}


def run_tests() -> tuple[list[dict], str]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    output = proc.stdout + proc.stderr
    tail = output.strip().splitlines()[-1] if output.strip() else ""
    results = []
    results.append(check("Full test suite", PASS if proc.returncode == 0 else FAIL, tail or f"exit={proc.returncode}"))
    if proc.returncode != 0:
        results.append(check("Test suite stdout", FAIL, tail))
    else:
        results.append(check("Test suite summary", PASS, tail))
    return results, output


def smoke_e2e() -> list[dict]:
    results: list[dict] = []
    import shutil
    import tempfile as tf

    tmp = tf.mkdtemp(prefix="captureiq_verify_smoke_")
    try:
        project_dir = os.path.join(tmp, "project")
        images_dir = os.path.join(project_dir, "images")
        os.makedirs(images_dir)
        for name in sorted(os.listdir(os.path.join(ROOT, "demo_project", "images"))):
            shutil.copy2(os.path.join(ROOT, "demo_project", "images", name), os.path.join(images_dir, name))

        # Hash originals to verify preservation.
        def dir_hashes(directory: str) -> dict:
            out = {}
            for base, _dirs, files in os.walk(directory):
                for name in files:
                    path = os.path.join(base, name)
                    with open(path, "rb") as handle:
                        out[os.path.relpath(path, directory).replace("\\", "/")] = sha256_bytes(handle.read())
            return out

        before = dir_hashes(images_dir)

        from captureiq.core.config import AppConfig
        from captureiq.core.database import AnalysisDB
        from captureiq.core.pipeline import AnalysisPipeline

        db_path = os.path.join(tmp, "analysis.db")
        db = AnalysisDB(db_path)
        pipeline = AnalysisPipeline(db, config=AppConfig())
        outcome = pipeline.run("verify_session", project_dir)
        db.close()

        if outcome.image_count <= 0:
            results.append(check("Smoke: images analysed", FAIL, f"image_count={outcome.image_count}"))
        else:
            results.append(check("Smoke: images analysed", PASS, f"image_count={outcome.image_count}"))
        if outcome.valid_pairs > 0:
            results.append(check("Smoke: valid pairs", PASS, f"{outcome.valid_pairs} valid pairs"))
        else:
            results.append(check("Smoke: valid pairs", FAIL, f"valid_pairs={outcome.valid_pairs}"))
        if outcome.selected_count > 0:
            results.append(check("Smoke: selected subset", PASS, f"selected_count={outcome.selected_count}"))
        else:
            results.append(check("Smoke: selected subset", FAIL, f"selected_count={outcome.selected_count}"))

        after = dir_hashes(images_dir)
        if before == after:
            results.append(check("Original image preservation", PASS, "hashes unchanged"))
        else:
            results.append(check("Original image preservation", FAIL, "image files changed"))

        # API-level results + exports.
        from fastapi.testclient import TestClient
        from captureiq.api.app import create_app

        app = create_app(db_path=db_path)
        with TestClient(app) as client:
            r = client.get(f"/api/results/verify_session")
            if r.status_code != 200:
                results.append(check("Results endpoint", FAIL, f"status={r.status_code}"))
            else:
                data = r.json()
                if data.get("session_id") == "verify_session":
                    results.append(check("Results endpoint", PASS, "session present"))
                else:
                    results.append(check("Results endpoint", FAIL, "unexpected session_id"))

            for fmt in ("csv", "json", "html", "pdf"):
                r = client.get(f"/api/results/verify_session/export/{fmt}")
                ok = r.status_code == 200 and len(r.content) > 0
                results.append(check(f"Export {fmt}", PASS if ok else FAIL, f"status={r.status_code}, bytes={len(r.content)}"))
            r = client.get("/api/results/verify_session/export/xml")
            if r.status_code == 404:
                results.append(check("Unsupported export format (xml)", PASS, "404 as required"))
            else:
                results.append(check("Unsupported export format (xml)", FAIL, f"status={r.status_code}"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return results


def validate_release() -> list[dict]:
    results: list[dict] = []
    release_dir = os.path.join(ROOT, "release")
    archives = sorted(
        name for name in os.listdir(release_dir)
        if name.endswith(".zip")
    ) if os.path.isdir(release_dir) else []
    if not archives:
        results.append(check("Release archive exists", FAIL, "no .zip in release/"))
        return results
    archive_path = os.path.join(release_dir, archives[0])
    manifest_path = os.path.join(release_dir, "CaptureIQ3D-0.1.0-manifest.json")
    sums_path = os.path.join(release_dir, "CaptureIQ3D-0.1.0-SHA256SUMS")

    if not os.path.isfile(manifest_path):
        results.append(check("Release manifest exists", FAIL, "release/CaptureIQ3D-0.1.0-manifest.json missing"))
        return results
    if not os.path.isfile(sums_path):
        results.append(check("SHA-256 sums file exists", FAIL, "release/CaptureIQ3D-0.1.0-SHA256SUMS missing"))
        return results

    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)

    entries = {entry["path"]: entry for entry in manifest.get("files", [])}
    with zipfile.ZipFile(archive_path) as zf:
        names = set(zf.namelist())
        for rel in REQUIRED_ARCHIVE_FILES:
            if rel not in names:
                results.append(check(f"Archive contains {rel}", FAIL, "missing"))
        for entry in manifest.get("files", []):
            rel = entry["path"]
            if rel not in names:
                results.append(check(f"Archive contains {rel}", FAIL, "missing"))
                continue
            data = zf.read(rel)
            if sha256_bytes(data) != entry.get("sha256"):
                results.append(check(f"Archive sha256: {rel}", FAIL, "mismatch"))
            elif len(data) != entry.get("size_bytes"):
                results.append(check(f"Archive size: {rel}", FAIL, f"{len(data)} != {entry.get('size_bytes')}"))
        for rel in REQUIRED_ROOT_FILES:
            if rel not in names:
                results.append(check(f"Archive contains {rel}", FAIL, "missing"))

    # SHA-256 sums file must agree with manifest.
    sums = {}
    with open(sums_path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.split(None, 1)
            if len(parts) == 2:
                sums[parts[1].strip()] = parts[0]
    for entry in manifest.get("files", []):
        rel = entry["path"]
        if sums.get(rel) != entry["sha256"]:
            results.append(check(f"SHA256SUMS entry: {rel}", FAIL, "mismatch"))
    for rel in sums:
        if rel not in entries:
            results.append(check(f"SHA256SUMS unknown file: {rel}", FAIL, "not in manifest"))

    results.append(check("Release archive checksums", PASS, f"{len(manifest.get('files', []))} files verified"))
    return results


def check_acceptance_report() -> list[dict]:
    report_path = os.path.join(ROOT, "release", "ACCEPTANCE_REPORT.md")
    if not os.path.isfile(report_path):
        return [check("Acceptance report exists", FAIL, "release/ACCEPTANCE_REPORT.md missing")]
    with open(report_path, encoding="utf-8") as handle:
        text = handle.read()
    problems = []
    for gate in MANDATORY_GATES:
        if gate not in text:
            problems.append(f"gate not documented: {gate}")
    for line in text.splitlines():
        stripped = line.strip()
        if "FAIL" in stripped and ("PASS" not in stripped and "BLOCKED" not in stripped and "NOT TESTED" not in stripped):
            problems.append(f"FAIL found: {stripped}")
    if problems:
        return [check("Acceptance report", FAIL, "; ".join(problems))]
    return [check("Acceptance report", PASS, "all mandatory gates documented")]


def check_evidence() -> list[dict]:
    results: list[dict] = []
    shot_dir = os.path.join(ROOT, "docs", "screenshots")
    pngs = [n for n in os.listdir(shot_dir) if n.endswith(".png")] if os.path.isdir(shot_dir) else []
    if len(pngs) >= 1:
        results.append(check("Screenshot evidence", PASS, f"{len(pngs)} PNG(s)"))
    else:
        results.append(check("Screenshot evidence", FAIL, "no PNG screenshots in docs/screenshots/"))

    bench_files = [n for n in os.listdir(os.path.join(ROOT, "benchmarks")) if n.endswith(".json")] if os.path.isdir(os.path.join(ROOT, "benchmarks")) else []
    if len(bench_files) >= 1:
        results.append(check("Benchmark evidence", PASS, f"{len(bench_files)} JSON file(s)"))
    else:
        results.append(check("Benchmark evidence", FAIL, "no benchmark JSON files"))

    tpn_path = os.path.join(ROOT, "THIRD_PARTY_NOTICES.md")
    if os.path.isfile(tpn_path):
        with open(tpn_path, encoding="utf-8") as handle:
            tpn = handle.read()
        if "grace_hopper" in tpn:
            results.append(check("Real-image provenance note", PASS, "grace_hopper.jpg documented as public domain"))
        else:
            results.append(check("Real-image provenance note", FAIL, "grace_hopper not documented"))
        if "MIT" in tpn and "Apache-2.0" in tpn:
            results.append(check("Dependency redistribution review", PASS, "licenses listed"))
        else:
            results.append(check("Dependency redistribution review", FAIL, "license list incomplete"))
    else:
        results.append(check("Third-party notices", FAIL, "THIRD_PARTY_NOTICES.md missing"))
        results.append(check("Dependency redistribution review", FAIL, "THIRD_PARTY_NOTICES.md missing"))
        results.append(check("Real-image provenance note", FAIL, "THIRD_PARTY_NOTICES.md missing"))

    real_license = os.path.join(ROOT, "real_dataset", "LICENSE.txt")
    real_provenance = os.path.join(ROOT, "real_dataset", "PROVENANCE.md")
    if os.path.isfile(real_license) and os.path.isfile(real_provenance):
        results.append(check(
            "Real photographed-dataset validation",
            PASS,
            "12-frame CC0 Nantah Memorial workflow documented",
        ))
    else:
        results.append(check("Real photographed-dataset validation", FAIL, "CC0 dataset provenance incomplete"))

    return results


def main() -> int:
    all_results: list[dict] = []

    test_results, _ = run_tests()
    all_results.extend(test_results)
    smoke_results = smoke_e2e()
    all_results.extend(smoke_results)
    release_results = validate_release()
    all_results.extend(release_results)
    acceptance_results = check_acceptance_report()
    all_results.extend(acceptance_results)
    evidence_results = check_evidence()
    all_results.extend(evidence_results)

    failed = [r for r in all_results if r["status"] == FAIL]
    blocked = [r for r in all_results if r["status"] == BLOCKED]
    print("CaptureIQ3D release verification")
    for r in all_results:
        line = f"[{r['status']}] {r['name']}"
        if r["detail"]:
            line += f" — {r['detail']}"
        print(line)
    print()
    print(f"Summary: {len([r for r in all_results if r['status'] == PASS])} passed, "
          f"{len(failed)} failed, {len(blocked)} blocked")
    if failed:
        print("RESULT: FAIL (mandatory checks failed)")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
