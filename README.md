# CaptureIQ3D

CaptureIQ3D is a local-first desktop-style web application for assessing an
image collection before photogrammetry, Structure-from-Motion (SfM),
multi-view stereo (MVS), NeRF or 3D Gaussian Splatting work begins. It
evaluates image quality, measures feature overlap, identifies coverage
components, and recommends an image subset with fewer redundant frames.

The application runs on the local CPU and does not upload images or send
telemetry to external services.

## What it addresses

Large capture datasets often contain blur, exposure problems, duplicate
views, weakly connected scenes and many redundant images. Running every
image through a reconstruction pipeline consumes storage and processing time
before it is clear whether the dataset supports reliable coverage.

CaptureIQ3D provides an offline preflight step:

- scan JPEG, PNG and TIFF images;
- report resolution, format, orientation and available EXIF data;
- detect blur, contrast and exposure characteristics;
- detect exact and perceptual duplicates;
- extract SIFT or ORB features;
- match and geometrically verify image pairs with RANSAC;
- build a verified-match coverage graph;
- compare greedy, random, quality-only and randomized-greedy subsets;
- export selected images, reports and session snapshots.

## What it does not do

CaptureIQ3D does not run COLMAP or another SfM/MVS system. It does not
estimate camera poses, produce sparse or dense geometry, or verify the
accuracy of a final 3D reconstruction.

Its readiness value is derived from verified feature-match connectivity and
quality measurements. A connected or highly scored graph indicates measured
image overlap; it is not a guarantee that an external reconstruction pipeline
will succeed.

## Features

- Local project import and SQLite session persistence
- SIFT and ORB feature extraction with descriptor caching
- Lowe ratio-test matching and fundamental-matrix RANSAC verification
- EXIF GPS, focal-length and orientation metadata where available
- EXIF-GPS, bounded and exhaustive candidate-pair strategies
- Coverage graph, connected components and articulation-point analysis
- Greedy, random-k, quality-only and reproducible randomized-greedy selection
- Dataset thumbnails and pair previews
- Coverage graph and baseline benchmark visualizations
- Pause/checkpoint and resume support
- CSV, JSON, HTML and PDF reports
- Physical selected-dataset export with a SHA-256 manifest
- Session export and import

## Screenshots

![CaptureIQ3D dashboard](docs/screenshots/01-dashboard.png)

![Project imported](docs/screenshots/02-project-imported.png)

![Analysis progress](docs/screenshots/03-analysis-progress.png)

![Results and exports](docs/screenshots/04-results.png)

The screenshots show the application running locally with the bundled synthetic
demo dataset. They do not represent real reconstruction measurements.

## System requirements

- Windows 11 is the primary tested platform.
- Python 3.11 or newer.
- CPU-only processing; no GPU or CUDA dependency.
- Enough disk space for SQLite data and feature caches.

macOS and Linux have not received the same installation and launch validation
as Windows.

## Installation

### From a release

Download the source archive or Python wheel attached to the release. With
Python 3.11 or newer:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install captureiq3d-0.1.0-py3-none-any.whl
captureiq --no-browser
```

Open `http://127.0.0.1:8000`.

### From a source checkout

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m captureiq
```

The server is restricted to loopback hosts. It is not an authenticated
network service.

## Quick start

1. Start CaptureIQ3D.
2. Enter or paste an image-directory path in the import field.
3. Select the imported project.
4. Choose SIFT or ORB, feature limits and matching thresholds.
5. Start analysis and wait for the progress indicator to complete.
6. Review the coverage graph, selected subset and verified pairs.
7. Export a report or copy the selected image paths.

The API can also run an analysis directly:

```python
from captureiq.core.database import AnalysisDB
from captureiq.core.pipeline import AnalysisPipeline

db = AnalysisDB("analysis.db")
pipeline = AnalysisPipeline(db)
outcome = pipeline.run("demo_session", "demo_project/images")
print(outcome)
```

## Example dataset workflow

The repository includes generated demo datasets:

```powershell
python scripts\generate_demo.py --output demo_project --scene synthetic --images 8 --seed 42
python scripts\benchmark_pipeline.py
```

These files are synthetic or derived demo assets and have no real camera
poses or ground-truth reconstruction geometry.

The project also includes a documented 12-frame subset of the public
Nantah Memorial P42 sequence under CC0-1.0. It is used for real-photograph
workflow validation. That validation measures feature extraction, matching,
graph connectivity and exports. It does not establish SfM/MVS reconstruction
accuracy.

## Metrics and reports

CaptureIQ3D reports:

- blur and sharpness measurements;
- contrast and exposure clipping fractions;
- exact duplicate groups and perceptual duplicate candidates;
- feature counts;
- raw match and RANSAC inlier counts;
- verified-edge count and inlier ratio;
- connected components and largest component;
- selected-image count and edge coverage fraction.

CSV, JSON, HTML and PDF reports contain the computed analysis values.
JSON and CSV also include graph and selection details. HTML and PDF reports
include visual summaries. The exported selected-dataset manifest records
source paths and SHA-256 hashes.

## Development

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

The authoritative source package is `src/captureiq/`. The top-level
`captureiq/` mirror is retained for compatibility and must remain synchronized.

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution expectations and
[SECURITY.md](SECURITY.md) for security scope.

## Current limitations

- Matching is a bounded candidate-pair process for larger datasets.
- Physical reconstruction success is not measured.
- The real-photo validation currently covers 12 frames from one CC0 sequence.
- macOS and Linux installation have not been independently validated.
- The public source archive does not bundle third-party dependency wheels.
- A resume operation restarts the pipeline from the last recorded stage;
  no intermediate descriptor or match state is replayed as a separate checkpoint.

## Licence

CaptureIQ3D is MIT licensed. See [LICENSE](LICENSE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
