"""
Sample IDD Fine-Grained Vehicle Detection (FGVD) test frames for checking the
vehicle type the pipeline gives (car, motorcycle vs scooter, autorickshaw,
truck, minibus).

  python evaluation/fgvd/prepare.py ~/datasets/idd/IDD_FGVD OUT_DIR [N=200] [SEED=2026]

Writes OUT_DIR/frames/<n>.jpg, OUT_DIR/frames.txt and OUT_DIR/gt.json in the
format of evaluation/vistas/score_groups.py ({frame: {width, height, boxes:
[{group, name, bbox}]}}); name is the FGVD type (the part of the label before
the make and model), group its coarse group.
"""

from __future__ import annotations

import json
import random
import re
import shutil
import sys
from pathlib import Path

GROUP = {"car": "car", "motorcycle": "motorcycle", "scooter": "motorcycle", "autorickshaw": "other_vehicle",
         "truck": "truck", "bus": "bus", "mini-bus": "bus"}


def read(xml: str) -> tuple[int, int, list[dict]]:
    boxes = []
    for obj in re.findall(r"<object>(.*?)</object>", xml, re.S):
        kind = re.search(r"<name>([^<]+)</name>", obj).group(1).strip().split("_")[0]
        v = {k: float(re.search(rf"<{k}>([^<]+)</{k}>", obj).group(1)) for k in ("xmin", "ymin", "xmax", "ymax")}
        if kind in GROUP:
            boxes.append({"group": GROUP[kind], "name": kind, "bbox": [v["xmin"], v["ymin"], v["xmax"], v["ymax"]]})
    w = int(re.search(r"<width>(\d+)</width>", xml).group(1))
    h = int(re.search(r"<height>(\d+)</height>", xml).group(1))
    return w, h, boxes


def main() -> None:
    root, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 2026
    stems = sorted(p.stem for p in (root / "test" / "annos").glob("*.xml"))
    random.seed(seed)
    stems = sorted(random.sample(stems, min(n, len(stems))))
    (out / "frames").mkdir(parents=True, exist_ok=True)
    gt = {}
    for s in stems:
        w, h, boxes = read((root / "test" / "annos" / f"{s}.xml").read_text())
        shutil.copyfile(root / "test" / "images" / f"{s}.jpg", out / "frames" / f"{s}.jpg")
        gt[s] = {"width": w, "height": h, "boxes": boxes}
    (out / "gt.json").write_text(json.dumps(gt))
    (out / "frames.txt").write_text("\n".join(gt) + "\n")
    print(f"{len(gt)} frames, {sum(len(v['boxes']) for v in gt.values())} vehicles -> {out}")


if __name__ == "__main__":
    main()
