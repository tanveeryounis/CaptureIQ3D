# CaptureIQ3D demo dataset

- Scene: `portrait`
- Images: 6
- Resolution: 640×480
- Seed: `7`
- Generated: 2026-12-11T04:37:26.826825+00:00

## Provenance

Derived views of 'grace_hopper.jpg', a public-domain U.S. Navy photograph distributed with matplotlib sample data. Views were created by rotation, scaling, translation and gain changes; they are NOT an actual camera capture and carry no real camera poses.

## Licence

Source photograph: U.S. Navy, public domain. Redistributed here as derived synthetic views; see THIRD_PARTY_NOTICES.md.

## Reproduce

```powershell
python scripts/generate_demo.py --output demo_portrait --scene portrait --images 6 --seed 7
```

## Honest limitations

These views are generated, not captured with a calibrated camera rig.
They contain no EXIF GPS, focal length or pose ground truth. Successful
feature matching on this dataset demonstrates that the pipeline runs on
real image content; it does not prove reconstruction accuracy.
