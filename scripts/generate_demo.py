"""Generate a reproducible demo dataset for CaptureIQ3D.

Two modes are available:

``synthetic`` (default)
    A deterministic multi-scale noise texture rendered as overlapping
    translated crops.  Useful for automated tests, screenshots and demos
    because no third-party imagery is required.

``portrait``
    Overlapping perspective views derived from ``grace_hopper.jpg``, a
    real photograph distributed with matplotlib.  The photograph is a
    public-domain U.S. Navy portrait; see THIRD_PARTY_NOTICES.md.

Both modes are deterministic for a given ``--seed`` and write a
``README.md`` next to the images describing exactly how the data was made.

Usage:
    python scripts/generate_demo.py --output demo_project --scene synthetic
    python scripts/generate_demo.py --output demo_project --scene portrait
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from typing import List, Tuple

import numpy as np
from PIL import Image

DEFAULT_SIZE = (640, 480)  # width, height
SYNTHETIC_MARGIN = 160


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _multi_scale_texture(height: int, width: int, rng: np.random.Generator) -> np.ndarray:
    """Sum of upsampled random octaves → deterministic rocky texture."""
    accum = np.zeros((height, width), dtype=np.float32)
    amplitude = 1.0
    total = 0.0
    for cell in (2, 4, 8, 16, 32, 64):
        noise = rng.random((max(1, height // cell), max(1, width // cell))).astype(np.float32)
        up = np.asarray(
            Image.fromarray((noise * 255).astype(np.uint8)).resize((width, height), Image.BICUBIC),
            dtype=np.float32,
        )
        accum += amplitude * up
        total += amplitude
        amplitude *= 0.65
    accum /= total
    accum -= accum.min()
    span = accum.max() - accum.min()
    if span > 0:
        accum /= span
    return accum


def _synthetic_views(
    output_dir: str, count: int, size: Tuple[int, int], seed: int, distractors: int = 0
) -> List[dict]:
    width, height = size
    rng = np.random.default_rng(seed)
    base_h = height + SYNTHETIC_MARGIN
    base_w = width + SYNTHETIC_MARGIN
    texture = _multi_scale_texture(base_h, base_w, rng)

    # Tint channels differently so the scene is not grayscale.
    tint = np.stack(
        [
            np.clip(texture * 235 + 10, 0, 255),
            np.clip(np.roll(texture, 7, axis=1) * 215 + 20, 0, 255),
            np.clip(np.roll(texture, 11, axis=0) * 195 + 30, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)

    views = []
    overlapping = count - distractors
    columns = max(1, int(np.ceil(np.sqrt(overlapping))))
    for index in range(overlapping):
        row, col = divmod(index, columns)
        dy = int(round(row * (SYNTHETIC_MARGIN / max(1, columns - 1 or 1))))
        dx = int(round(col * (SYNTHETIC_MARGIN / max(1, columns - 1 or 1))))
        dy = min(dy, SYNTHETIC_MARGIN)
        dx = min(dx, SYNTHETIC_MARGIN)
        crop = tint[dy:dy + height, dx:dx + width].astype(np.int16)
        # Small exposure drift per view (±4 levels) mimics auto-exposure.
        drift = (index % 5) - 2
        crop = np.clip(crop + drift, 0, 255).astype(np.uint8)
        path = os.path.join(output_dir, f"view_{index:02d}.png")
        Image.fromarray(crop, "RGB").save(path)
        views.append({"view": index, "file": os.path.basename(path), "offset_px": [dx, dy], "exposure_drift": drift})

    # Unrelated high-contrast texture views: feature-rich but no overlap with the
    # main scene.  High contrast makes them attractive to quality-only ranking,
    # which is exactly the failure mode the coverage selector should avoid.
    for offset in range(distractors):
        drng = np.random.default_rng(seed + 1000 + offset)
        distractor = _multi_scale_texture(height, width, drng)
        binary = np.where(distractor > 0.5, 245, 12).astype(np.uint8)
        rgb = np.stack(
            [
                binary,
                np.roll(binary, 3 + offset, axis=1),
                np.roll(binary, 5 + offset, axis=0),
            ],
            axis=-1,
        ).astype(np.uint8)
        path = os.path.join(output_dir, f"distractor_{offset:02d}.png")
        Image.fromarray(rgb, "RGB").save(path)
        views.append(
            {
                "view": overlapping + offset,
                "file": os.path.basename(path),
                "offset_px": None,
                "exposure_drift": 0,
                "distractor": True,
            }
        )
    return views


def _real_image_path() -> str:
    import matplotlib

    candidate = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "sample_data", "grace_hopper.jpg")
    if not os.path.isfile(candidate):
        raise FileNotFoundError(
            "grace_hopper.jpg was not found in the installed matplotlib sample data. "
            "Install matplotlib or use --scene synthetic."
        )
    return candidate


def _portrait_views(output_dir: str, count: int, size: Tuple[int, int], seed: int) -> List[dict]:
    import cv2

    width, height = size
    rng = np.random.default_rng(seed)
    source_path = _real_image_path()
    source = cv2.imread(source_path, cv2.IMREAD_COLOR)
    if source is None:
        raise RuntimeError(f"Could not read {source_path}")
    src_h, src_w = source.shape[:2]

    views = []
    for index in range(count):
        # Mild rotation, scale and translation → overlapping but non-identical views.
        angle = float(rng.uniform(-2.5, 2.5))
        scale = float(rng.uniform(0.92, 1.05))
        tx = float(rng.uniform(-0.05, 0.05) * width)
        ty = float(rng.uniform(-0.05, 0.05) * height)

        center = (src_w / 2.0, src_h / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle, scale)
        matrix[0, 2] += tx
        matrix[1, 2] += ty
        warped = cv2.warpAffine(
            source, matrix, (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        gain = float(rng.uniform(0.96, 1.04))
        warped = np.clip(warped.astype(np.float32) * gain, 0, 255).astype(np.uint8)

        path = os.path.join(output_dir, f"portrait_{index:02d}.png")
        cv2.imwrite(path, warped)
        views.append(
            {
                "view": index,
                "file": os.path.basename(path),
                "rotation_deg": round(angle, 4),
                "scale": round(scale, 4),
                "translation_px": [round(tx, 2), round(ty, 2)],
                "gain": round(gain, 4),
            }
        )
    return views


def generate(output_dir: str, scene: str, count: int, size: Tuple[int, int], seed: int, distractors: int = 0) -> dict:
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    if scene == "synthetic":
        views = _synthetic_views(images_dir, count, size, seed, distractors)
        provenance = (
            "Deterministic multi-scale value-noise texture generated with NumPy and Pillow. "
            "No third-party imagery is included. Offsets simulate overlapping views; "
            "they are NOT real camera poses."
        )
        if distractors:
            provenance += (
                f" {distractors} unrelated high-contrast distractor view(s) were generated "
                "from independent textures to exercise connectivity-aware selection."
            )
        license_note = "Synthetic data generated for this project — no restrictions beyond the MIT licence."
    elif scene == "portrait":
        if distractors:
            raise SystemExit("--distractors is only supported for the synthetic scene")
        views = _portrait_views(images_dir, count, size, seed)
        provenance = (
            "Derived views of 'grace_hopper.jpg', a public-domain U.S. Navy photograph "
            "distributed with matplotlib sample data. Views were created by rotation, "
            "scaling, translation and gain changes; they are NOT an actual camera capture "
            "and carry no real camera poses."
        )
        license_note = (
            "Source photograph: U.S. Navy, public domain. Redistributed here as derived "
            "synthetic views; see THIRD_PARTY_NOTICES.md."
        )
    else:
        raise ValueError(f"Unknown scene: {scene}")

    manifest = {
        "generator": "scripts/generate_demo.py",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scene": scene,
        "seed": seed,
        "image_count": len(views),
        "distractor_count": distractors,
        "image_size": {"width": size[0], "height": size[1]},
        "views": views,
        "provenance": provenance,
        "license": license_note,
        "warning": "Derived/synthetic views have no real camera poses or ground-truth geometry.",
    }

    for entry in views:
        entry["sha256"] = _sha256(os.path.join(images_dir, entry["file"]))

    with open(os.path.join(output_dir, "dataset.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    readme = f"""# CaptureIQ3D demo dataset

- Scene: `{scene}`
- Images: {len(views)} (distractors: {distractors})
- Resolution: {size[0]}×{size[1]}
- Seed: `{seed}`
- Generated: {manifest['generated_at']}

## Provenance

{provenance}

## Licence

{license_note}

## Reproduce

```powershell
python scripts/generate_demo.py --output {os.path.basename(os.path.abspath(output_dir))} --scene {scene} --images {len(views)} --seed {seed}{f" --distractors {distractors}" if distractors else ""}
```

## Honest limitations

These views are generated, not captured with a calibrated camera rig.
They contain no EXIF GPS, focal length or pose ground truth. Successful
feature matching on this dataset demonstrates that the pipeline runs on
real image content; it does not prove reconstruction accuracy.
"""
    with open(os.path.join(output_dir, "README.md"), "w", encoding="utf-8") as handle:
        handle.write(readme)

    return manifest


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="demo_project", help="Output directory (default: demo_project).")
    parser.add_argument("--scene", choices=["synthetic", "portrait"], default="synthetic")
    parser.add_argument("--images", type=int, default=8, help="Number of views (default: 8).")
    parser.add_argument("--distractors", type=int, default=0, help="Unrelated synthetic views (default: 0).")
    parser.add_argument("--width", type=int, default=DEFAULT_SIZE[0])
    parser.add_argument("--height", type=int, default=DEFAULT_SIZE[1])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.images < 2:
        parser.error("--images must be at least 2")
    if args.distractors < 0 or args.distractors >= args.images:
        parser.error("--distractors must be >= 0 and less than --images")
    if args.width < 160 or args.height < 120:
        parser.error("images must be at least 160×120")

    manifest = generate(
        os.path.abspath(args.output),
        args.scene,
        args.images,
        (args.width, args.height),
        args.seed,
        distractors=args.distractors,
    )
    print(f"Generated {manifest['image_count']} '{args.scene}' views in {os.path.abspath(args.output)}")
    print(f"Manifest: {os.path.join(os.path.abspath(args.output), 'dataset.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
