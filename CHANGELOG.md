# Changelog

All notable changes to CaptureIQ3D are documented here.

## [0.1.0] - 2026-12-13

### Added

- Package metadata: `captureiq.__version__`, dynamic version in
  `pyproject.toml`, `/api/status` version, web footer version.
- Real analysis pipeline wiring (`core/pipeline.py`): scan → quality
  analysis → feature extraction → pairwise matching/verification →
  coverage graph → greedy subset selection → SQLite persistence.
- Fixed RANSAC invocation bug in the pairwise matcher: `cv2.findFundamentalMat`
  now receives valid arguments; previously every pair scored 0 inliers.
- Sampson epipolar error corrected in matching.
- Export endpoints for CSV/JSON/HTML/PDF per session
  (`/api/results/{session_id}/export/{fmt}`); unsupported formats return 404.
- Web UI: export buttons (CSV, JSON, HTML, PDF) in the results step;
  analysis configuration is posted as a JSON body; results table shows real
  image fields (filename, dimensions, format, feature count).
- Demo generator with synthetic, portrait (derived from public-domain
  matplotlib sample image), and mixed (with high-contrast distractors)
  datasets; `scripts/benchmark_pipeline.py` with greedy/random/quality-only
  baselines and measured JSON output.
- Packaging: `pyproject.toml`, `requirements.txt`, `requirements-lock.txt`,
  `requirements-dev.txt`, `MANIFEST.in`.
- Release tooling: `scripts/build_release.py`, `scripts/verify_release.py`,
  `scripts/setup_windows.ps1`, `scripts/capture_screenshots.py`.
- Release docs: README, architecture docs, benchmark docs, validation docs,
  LICENSE, CONTRIBUTING, SECURITY, CITATION.cff, THIRD_PARTY_NOTICES.
- Real UI screenshots (dashboard, project import, analysis progress, results)
  captured via headless Edge/Chrome DevTools Protocol.

### Changed

- Removed unused dependencies `python-Levenshtein` (GPL), `jsonschema`,
  `pypdf`.
- Added runtime dependencies: `fastapi>=0.100`, `uvicorn>=0.23`,
  `pydantic>=2.5`.
- Project session statuses use valid `ProjectStatus` values
  (`complete` for pipeline success, `error` for failure).
- SQLite connection uses `check_same_thread=False` with a busy timeout so
  the lifespan-created connection works from FastAPI's threadpool (the real
  uvicorn server previously failed with "SQLite objects created in a thread
  can only be used in that same thread").
- The `captureiq/` mirror tree was kept in sync with `src/captureiq/`.

## [Unreleased]

### Security

- Removed the `--allow-remote` CLI capability and restricted the application
  to loopback hosts.
- Added application-level loopback peer enforcement.
- HTML-export dynamic values are escaped before rendering.
- CSV-export string values are neutralized against spreadsheet formula
  injection.
