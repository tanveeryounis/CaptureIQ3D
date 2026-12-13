# CaptureIQ3D — Technical Architecture

> Version: 0.1.0 | Date: 2026-12-13

## 1. System Overview

CaptureIQ3D is a local, CPU-only web application (Windows-first target) that
analyses a directory of images and recommends a compact subset that
preserves verified geometric coverage, to be used as a preflight for
structure-from-motion (SfM) / multi-view stereo (MVS) pipelines. It never
uploads data, never runs an external reconstruction engine, and produces no
camera poses.

```
┌──────────────────────────────────────────────────────────────┐
│ User (browser UI or CLI)                                   │
└───────────────┬──────────────────────────────────────────────┘
                │  loopback HTTP (default 127.0.0.1:8000)
┌───────────────▼──────────────────────────────────────────────┐
│ FastAPI app (create_app)                                   │
│  /api/projects, /api/analysis/*, /api/results/*, /        │
│  /api/status, static frontend at /                        │
├──────────────────────────────────────────────────────────────┤
│ core/pipeline.py (AnalysisPipeline) — scan → quality →    │
│   features → candidate pairs → matching/verification    │
│   → coverage graph → greedy selection → SQLite persist  │
├──────────────────────────────────────────────────────────────┤
│ backend/                                                  │
│   image_quality.py, feature_extractor.py,                   │
│   pairwise_matcher.py (matching + RANSAC verification)      │
├──────────────────────────────────────────────────────────────┤
│ dataset/                                                  │
│   connectivity_graph.py (CoverageGraph), greedy_selector.py,│
│   random_baseline.py, quality_only.py, articulation_finder.py,
│   component_preserver.py, readiness_scoring.py             │
├──────────────────────────────────────────────────────────────┤
│ report/                                                   │
│   csv_export.py, json_export.py, html_report.py, pdf_export.py
├──────────────────────────────────────────────────────────────┤
│ Storage: SQLite (analysis.db) + feature descriptor cache      │
└──────────────────────────────────────────────────────────────┘
```

## 2. Module Design

### 2.1 Core (`src/captureiq/core/`)

| Module | Responsibility | Key classes / functions |
|--------|---------------|------------------------|
| `config.py` | Detector/matching/selector configuration dataclasses | `AppConfig`, `SiftParams`, `OrbParams`, `MatchingParams`, `SelectorParams` |
| `database.py` | SQLite schema, session CRUD, image/pair/selection persistence | `AnalysisDB`, `Session` |
| `pipeline.py` | End-to-end analysis pipeline with progress/cancel callbacks | `AnalysisPipeline`, `PipelineOutcome`, `AnalysisCancelled` |
| `query_engine.py` | In-process query API over the database | query helpers |

### 2.2 Backend (`src/captureiq/backend/`)

| Module | Responsibility | Key classes / functions |
|--------|---------------|------------------------|
| `image_quality.py` | Image scanning, format validation (jpg/jpeg/png), Pillow metadata, quality metrics | `ImageQualityAnalyzer`, `ImageInfo`, `FileStatus`, quality thresholds |
| `feature_extractor.py` | SIFT (default) / ORB feature extraction, base64 descriptor encoding, optional disk cache | `FeatureExtractor`, `FeatureResult` |
| `pairwise_matcher.py` | Candidate pair selection, descriptor matching (BFMatcher/KNN), RANSAC geometric verification | `CandidatePairSelector`, `PairwiseMatcher`, `MatchSummary`, `VerifiedMatch` |
| `connectivity_graph.py` | Coverage graph construction (nodes = images, edges = verified matches meeting `min_inliers`) | `CoverageGraph`, `VerifiedMatch` |

### 2.3 Dataset (`src/captureiq/dataset/`)

| Module | Responsibility | Key classes / functions |
|--------|---------------|------------------------|
| `connectivity_graph.py` | `CoverageGraph` (NetworkX-based adjacency, stats, components) | `CoverageGraph`, `CoverageGraphStats` |
| `greedy_selector.py` | Greedy coverage selection with articulation-point seeds | `GreedyCoverSelector`, `GreedySelectorParams`, `SelectionResult` |
| `random_baseline.py` | Random-k baseline used by benchmarks | `RandomBaselineSelector` |
| `quality_only.py` | Quality-only (top-k by measured image quality) baseline | `QualityOnlySelector` |
| `articulation_finder.py` | Articulation points / bridges | `ArticulationPointFinder` |
| `component_preserver.py` | Preserve critical connectivity in a subset | `ConnectedComponentPreserver` |
| `readiness_scoring.py` | Interpretable dataset/image readiness scores | `ReadinessConfig`, `score_dataset_readiness`, `compute_bulk_readiness` |
| `export_manager.py` | Session export path helpers | export path resolution |

### 2.4 Report (`src/captureiq/report/`)

| Module | Responsibility |
|--------|---------------|
| `csv_export.py` | CSV export (graph stats, edge data, selection results, quality scores) |
| `json_export.py` | JSON export |
| `html_report.py` | Standalone HTML report (matplotlib-embedded plots) |
| `pdf_export.py` | PDF report via reportlab (tables, edge list, plots) |

### 2.5 API (`src/captureiq/api/`)

| Module | Responsibility |
|--------|---------------|
| `app.py` | `create_app()` FastAPI factory: routers, `/api/status`, static frontend mount, version constant from `captureiq.__version__` |
| `schemas.py` | Pydantic response models (`AnalysisJobResponse`, `AnalysisStatus`, `ErrorResponse`) |
| `routers/projects.py` | Project import/list/filter |
| `routers/analysis.py` | Analysis job start/cancel/progress; maps JSON config payload onto `AppConfig` |
| `routers/results.py` | Results, subset selection, export paths, and CSV/JSON/HTML/PDF export dispatch |
| `../__main__.py` | CLI launcher (`captureiq` / `python -m captureiq`); restricted to loopback hosts |

### 2.6 Frontend (`src/captureiq/frontend/web/`)

Static assets served by FastAPI: `index.html`, `static/styles.css`,
`static/app.js`. The UI implements the 5-step flow: import project → select
project → configure (detector, max features, contrast threshold, min
inliers) and start analysis → progress polling → results with
selected subset, analyzed images table, and export buttons
(CSV/JSON/HTML/PDF) plus copy-selected-paths.

## 3. Data Flow

Pipeline stages (see `core/pipeline.py`):

```
1. Scan directory for .jpg/.jpeg/.png
2. Quality analysis per image (status, dimensions, format, size, quality flags)
3. Feature extraction per valid image (SIFT or ORB; descriptors cached on disk)
4. Candidate pair selection:
     - <= 12 feature images: all pairs
     - > 12 feature images: greedy candidate reduction (max_pairs cap)
5. Pairwise matching: ratio test + RANSAC verification
   -> valid pair only if n_inliers >= min_inliers
6. Build CoverageGraph from verified matches (edges weighted by inliers)
7. GreedyCoverSelector: seed with articulation/endpoint nodes, greedily
   add images that cover the most new uncovered edges, stop at budget or
   coverage threshold (default greedy_coverage_thresh=0.5)
8. Persist images, pairs, selection (relative paths) to SQLite
9. Optional API layer: jobs, progress, results, exports
```

Scientific honesty rules enforced in the code:

- Only geometrically verified pairs (`n_inliers >= min_inliers`) become
  coverage-graph edges.
- Feature-match connectivity is not a guarantee of successful
  SfM/MVS reconstruction.
- Demo/benchmark datasets are synthetic or derived; they carry no camera
  poses or ground-truth geometry.
- No metric is fabricated: every persisted number comes from the run.

## 4. Algorithm Strategy

### 4.1 Feature Detection & Matching

| Step | Algorithm | Default parameters |
|------|-----------|--------------------|
| Detection | SIFT (default) / ORB | n_features=500 (0 = unlimited), contrast_threshold=0.04 (SIFT) |
| Matching | BFMatcher (FLANN index) / KNN descriptor matching | ratio_test_thresh=0.75 |
| Verification | RANSAC fundamental matrix (`cv2.findFundamentalMat`) | ransac_prob=0.995, ransac_thresh=3.0 px |

### 4.2 Candidate Pair Selection

For > 12 feature images, a greedy candidate reduction bounds the number of
matching attempts (`max_pairs = min(400, n_images * 8)`); small inputs use
all pairs. Pair order follows the `CandidatePairSelector`.

### 4.3 Coverage Graph & Connectivity

- Nodes: all images that yielded features.
- Edge (a,b) exists only if the pair is verified (inlier count ≥
  `min_inliers`, default 8; UI allows override via `match_threshold`).
- Graph statistics: n_images, n_edges, n_components, largest component,
  inlier counts/ratios.

### 4.4 Greedy Coverage Selection

`GreedyCoverSelector.select()` starts from seeds (no seed images are used by
the pipeline; selection grows greedily), repeatedly adds the candidate that
maximises new edge coverage w.r.t. the current selection, and stops when the
budget (`max_subset_size`) is reached or the selection's covered-edge
fraction reaches `greedy_coverage_thresh` (default 0.5).

### 4.5 Baselines

- **Random-k**: uniform random sample of the same subset size (benchmark
  uses 200 seeded trials).
- **Quality-only**: top-k by measured contrast score.
- Mixed benchmarks add high-contrast unrelated distractor views so the
  baselines are actually distinguished (see `benchmarks/mixed.json`).

## 5. Technology Stack Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Package layout | `src/` layout with `pyproject.toml`, setuptools backend | Standard, editable installs |
| Version | Single source `captureiq.__version__` (dynamic version in `pyproject.toml`) | No drift |
| Graph library | NetworkX | Mature algorithms (components, articulation points) |
| Image I/O | OpenCV (SIFT/ORB) + Pillow (metadata/loading) | CPU-only, no GUI backend required |
| Reports | reportlab (PDF), matplotlib (HTML plots), csv/json stdlib | No template engine dependency |
| Server | FastAPI + uvicorn | Async-ready, loopback default |
| Database | SQLite (`sqlite3`) | stdlib, no server needed; connection opened with `check_same_thread=False` so the lifespan-created connection is usable from FastAPI's threadpool |
| Frontend | Vanilla HTML/CSS/JS (no JS framework) | Zero extra dependencies |

## 6. File Layout

```
.
├── pyproject.toml            # packaging metadata, entry point, package data
├── MANIFEST.in               # sdist include list
├── requirements.txt          # runtime dependency ranges
├── requirements-lock.txt     # exact pinned versions used for verification
├── requirements-dev.txt      # dev/test dependencies
├── README.md, LICENSE, CHANGELOG.md, CONTRIBUTING.md, SECURITY.md,
│   CITATION.cff, THIRD_PARTY_NOTICES.md
├── src/captureiq/            # authoritative source tree
│   ├── __init__.py, __main__.py
│   ├── api/ (app.py, schemas.py, routers/{projects,analysis,results}.py)
│   ├── backend/ (image_quality.py, feature_extractor.py, pairwise_matcher.py, connectivity_graph.py)
│   ├── core/ (config.py, database.py, pipeline.py, query_engine.py)
│   ├── dataset/ (connectivity_graph.py, greedy_selector.py, random_baseline.py,
│   │           quality_only.py, articulation_finder.py, component_preserver.py,
│   │           readiness_scoring.py, export_manager.py)
│   ├── report/ (csv_export.py, json_export.py, html_report.py, pdf_export.py)
│   └── frontend/web/ (index.html, static/styles.css, static/app.js)
├── captureiq/                # mirror of src/captureiq (kept identical)
├── tests/
├── scripts/ (generate_demo.py, benchmark_pipeline.py, capture_screenshots.py,
│            setup_windows.ps1, build_release.py, verify_release.py)
├── benchmarks/ (synthetic.json, portrait.json, mixed.json)
├── demo_project/, demo_portrait/, demo_mixed/
├── docs/ (ARCHITECTURE.md, BENCHMARK.md, VALIDATION.md, diagrams)
└── release/ (ACCEPTANCE_REPORT.md, archives)
```

## 7. Dependency Graph

```
core/pipeline ──> core/database, core/config
core/pipeline ──> backend/image_quality, backend/feature_extractor, backend/pairwise_matcher
dataset/connectivity_graph ──> networkx
dataset/greedy_selector ──> dataset/connectivity_graph
dataset/random_baseline, dataset/quality_only ──> dataset/connectivity_graph
dataset/articulation_finder, dataset/component_preserver ──> dataset/connectivity_graph
core/pipeline ──> dataset/greedy_selector
report/* ──> graph stats dataclasses (CoverageGraphStats, SelectionResult)
api/routers/results ──> report/*, captureiq.dataset.connectivity_graph, captureiq.dataset.greedy_selector
api/routers/analysis ──> core/pipeline, core/config
api/app ──> api/routers/*, captureiq.__version__
report/pdf_export ──> reportlab
report/html_report, report/pdf_export plots ──> matplotlib
frontend/app.js ──> /api/* endpoints (fetch)
```

## 8. Runtime & Security Model

- The server is restricted to loopback hosts; CLI and ASGI application guards
  reject network peers because local project files are readable/writable.
- All processing is local (CPU-only); no network calls from the application.
- Session data is stored in SQLite; image paths are stored relative to the
  project directory for portability.
- SQLite connections are created with `check_same_thread=False` plus a
  busy timeout, because FastAPI runs synchronous endpoints in a threadpool
  while the connection is created in the lifespan thread.
