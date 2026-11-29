"""
Sample Bosch Small Traffic Lights test frames for checking the lit-lamp
state of the pipeline's traffic-light boxes.

  python evaluation/bosch/prepare.py ~/datasets/bstld/dataset_test_rgb.zip OUT_DIR [N=300] [SEED=2026]

Frames with at least one unoccluded light of 20 px or more are sampled and
extracted from the zip to OUT_DIR/frames/<n>.png; OUT_DIR/gt.json holds
every light in the format of evaluation/vistas/score_groups.py (group
"traffic_light", name = Bosch state: Red, Yellow, Green, off), with
occluded lights as "ignore" regions. Bosch labels only vehicle lights.
"""

from __future__ import annotations

import io
import json
import random
import sys
import zipfile
from pathlib import Path

import yaml


def main() -> None:
    zpath, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 2026
    z = zipfile.ZipFile(zpath)
    entries = yaml.safe_load(io.TextIOWrapper(z.open("dataset_test_rgb/test.yaml")))
    ok = [e for e in entries if any(not b.get("occluded") and b["y_max"] - b["y_min"] >= 20 for b in e["boxes"])]
    random.seed(seed)
    sample = random.sample(ok, min(n, len(ok)))
    (out / "frames").mkdir(parents=True, exist_ok=True)
    gt = {}
    for e in sample:
        stem = Path(e["path"]).stem
        data = z.read(f"dataset_test_rgb/rgb/test/{stem}.png")
        (out / "frames" / f"{stem}.png").write_bytes(data)
        boxes = [
            {"group": "ignore" if b.get("occluded") else "traffic_light", "name": b["label"],
             "bbox": [b["x_min"], b["y_min"], b["x_max"], b["y_max"]]}
            for b in e["boxes"]
        ]
        gt[stem] = {"width": 1280, "height": 720, "boxes": boxes}
    (out / "gt.json").write_text(json.dumps(gt))
    (out / "frames.txt").write_text("\n".join(gt) + "\n")
    print(f"{len(gt)} of {len(ok)} eligible frames, {sum(len(v['boxes']) for v in gt.values())} lights -> {out}")


if __name__ == "__main__":
    main()
