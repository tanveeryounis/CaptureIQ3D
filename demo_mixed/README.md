# CaptureIQ3D demo dataset

- Scene: `synthetic`
- Images: 8 (distractors: 2)
- Resolution: 640×480
- Seed: `123`
- Generated: 2026-12-11T04:40:04.380835+00:00

## Provenance

Deterministic multi-scale value-noise texture generated with NumPy and Pillow. No third-party imagery is included. Offsets simulate overlapping views; they are NOT real camera poses. 2 unrelated high-contrast distractor view(s) were generated from independent textures to exercise connectivity-aware selection.

## Licence

Synthetic data generated for this project — no restrictions beyond the MIT licence.

## Reproduce

```powershell
python scripts/generate_demo.py --output demo_mixed --scene synthetic --images 8 --seed 123 --distractors 2
```

## Honest limitations

These views are generated, not captured with a calibrated camera rig.
They contain no EXIF GPS, focal length or pose ground truth. Successful
feature matching on this dataset demonstrates that the pipeline runs on
real image content; it does not prove reconstruction accuracy.
