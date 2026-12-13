# Third-Party Notices

CaptureIQ3D is MIT-licensed. The runtime dependency list is recorded in
`requirements-lock.txt`. This project does not redistribute any third-party
code; it only depends on the packages below. No third-party asset was
redistributed without permission.

## Python dependencies (runtime)

| Package | License |
|---------|---------|
| numpy | BSD-style |
| opencv-python-headless | Apache-2.0 |
| Pillow | BSD-style |
| networkx | BSD-style |
| matplotlib | Matplotlib license (PSF-based) |
| reportlab | BSD-style |
| fastapi | MIT |
| uvicorn | MIT |
| pydantic | MIT |

Development/test-only dependencies (not redistributed):

| Package | License |
|---------|---------|
| pytest | MIT |
| httpx | MIT |

## Demo dataset assets

- `demo_portrait` views are derived from "grace_hopper.jpg", a U.S. Navy
  photograph distributed with matplotlib sample data. The photograph is in
  the public domain. The derived views carry no real camera poses and no
  ground-truth geometry.

## Notes

- No source code from any third-party project is included in this
  repository.
- The synthetic demo images (`demo_project`, `demo_mixed`) are generated
  deterministically with NumPy and Pillow; no third-party imagery.

## Real validation dataset

- The validation provenance describes a 12-frame subset of the public
  `Nantah Memorial P42` sequence. Raw validation frames are not redistributed
  through this repository.
- Source: `https://github.com/chuo-v/incremental-sfm-datasets/tree/main/nantah-memorial-P42`.
- Licence: Creative Commons CC0-1.0 Universal.
- Licence text: `real_dataset/LICENSE.txt`.
- Provenance and validation limitations: `real_dataset/PROVENANCE.md`.
