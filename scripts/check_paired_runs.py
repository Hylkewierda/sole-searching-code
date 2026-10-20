"""Compare scene factors and replay labels exactly; bound numerical RGB drift."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def check(before, after, replay):
    before, after, replay = map(Path, (before, after, replay))
    compared = 0
    for path in sorted((before / "meta").glob("*.json")):
        a = json.loads(path.read_text())
        b = json.loads((after / "meta" / path.name).read_text())
        for key in ("scene", "image", "floor", "lighting", "camera", "effects", "people"):
            assert a[key] == b[key], (path.name, key)
        fields = ("name", "model", "side", "person", "stance", "pitch_deg", "legs")
        assert [[s[k] for k in fields] for s in a["shoes"]] == [[s[k] for k in fields] for s in b["shoes"]]
        compared += 1
    repeated = 0
    image_errors = []
    for path in sorted((replay / "images").glob("*.jpg")):
        for directory, ext in (("labels", ".txt"), ("meta", ".json")):
            name = path.stem + ext
            assert (after / directory / name).read_bytes() == (replay / directory / name).read_bytes(), (directory, name)
        a = np.asarray(Image.open(after / "images" / path.name), dtype=float)
        b = np.asarray(Image.open(path), dtype=float)
        delta = np.abs(a - b)
        # Cycles + denoising on Metal/CPU can differ slightly between processes.
        # Explicit bounds in 8-bit RGB units; never permit changed factors/labels.
        large_error_fraction = float((delta > 8).mean())
        assert delta.mean() <= .25 and large_error_fraction <= .001, (path.name, delta.mean(), large_error_fraction)
        image_errors.append({"image": path.name, "mean_absolute_rgb_error": float(delta.mean()),
                             "max_absolute_rgb_error": float(delta.max()),
                             "fraction_channels_over_8": large_error_fraction,
                             "pixel_identical": bool(not delta.any())})
        repeated += 1
    assert compared > 0 and repeated > 0
    report = {"paired_images": compared, "exact_replayed_labels_and_meta": repeated, "rgb_errors": image_errors}
    print(json.dumps(report, indent=2))
    dest = replay / "review"
    dest.mkdir(exist_ok=True)
    (dest / "reproducibility.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("replay")
    args = parser.parse_args()
    check(args.before, args.after, args.replay)
