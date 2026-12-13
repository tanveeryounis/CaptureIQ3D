# CaptureIQ3D demo dataset

- Scene: `synthetic`
- Images: 8
- Resolution: 640×480
- Seed: `42`
- Generated: 2026-12-11T04:37:17.812774+00:00

## Provenance

Deterministic multi-scale value-noise texture generated with NumPy and Pillow. No third-party imagery is included. Offsets simulate overlapping views; they are NOT real camera poses.

## Licence

Synthetic data generated for this project — no restrictions beyond the MIT licence.

## Reproduce

```powershell
python scripts/generate_demo.py --output demo_project --scene synthetic --images 8 --seed 42
```

## Honest limitations

These views are generated, not captured with a calibrated camera rig.
They contain no EXIF GPS, focal length or pose ground truth. Successful
feature matching on this dataset demonstrates that the pipeline runs on
real image content; it does not prove reconstruction accuracy.
