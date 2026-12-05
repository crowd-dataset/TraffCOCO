"""
Sample IDD Detection validation images and write their ground truth in the
format of evaluation/vistas/score_groups.py, so the pipeline and the
baselines are scored on Indian roads the same way as on Vistas.

  python evaluation/idd/prepare.py ~/datasets/idd/IDD_Detection OUT_DIR [N=500] [SEED=2026]
  python evaluation/idd/prepare.py ~/datasets/idd/IDD_Detection OUT_DIR IDS.txt   (a list of val ids)

Writes OUT_DIR/frames/<name>.jpg (IDD's path with "/" replaced by "__"),
OUT_DIR/gt.json ({frame: {width, height, boxes: [{group, name, bbox}]}})
and OUT_DIR/frames.txt. Frames keep IDD's size (mostly 1920 px wide).
IDD's "vehicle fallback" (a vehicle of no listed type) becomes an ignore
region. IDD labels no streetlights, signs boards, markings or other
roadside objects, so score only GROUPS (score_groups.py's last argument).
"""

from __future__ import annotations

import json
import random
import re
import shutil
import sys
from pathlib import Path

IDD_GROUP = {
    "car": "car", "truck": "truck", "caravan": "truck", "trailer": "truck", "bus": "bus",
    "motorcycle": "motorcycle", "bicycle": "bicycle", "autorickshaw": "other_vehicle",
    "rider": "rider", "person": "person", "animal": "animal", "traffic sign": "traffic_sign",
    "traffic light": "traffic_light", "train": "tram", "vehicle fallback": "ignore",
}
# Groups IDD labels; IDD does not split pedestrian from vehicle signals, so a
# prediction in ped_bike_signal is scored as traffic_light (see to_idd_groups).
GROUPS = ["car", "truck", "bus", "motorcycle", "bicycle", "other_vehicle", "rider", "person", "animal",
          "traffic_sign", "traffic_light", "tram"]


def to_idd_groups(pred: dict) -> dict:
    """Prediction file in group format -> IDD's groups (pedestrian/bicycle signals count as lights)."""
    return {
        k: [dict(b, group="traffic_light") if b["group"] == "ped_bike_signal" else b for b in v]
        for k, v in pred.items()
    }


def main() -> None:
    root, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2])
    if len(sys.argv) > 3 and Path(sys.argv[3]).is_file():
        # A list of IDD ids (as in val.txt, with "/") instead of a random sample.
        ids = sorted(line.strip() for line in Path(sys.argv[3]).read_text().splitlines() if line.strip())
    else:
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 500
        seed = int(sys.argv[4]) if len(sys.argv) > 4 else 2026
        ids = [line.strip() for line in (root / "val.txt").read_text().splitlines() if line.strip()]
        random.seed(seed)
        ids = sorted(random.sample(ids, n))
    (out / "frames").mkdir(parents=True, exist_ok=True)
    gt = {}
    for i in ids:
        xml = (root / "Annotations" / f"{i}.xml").read_text()
        name = i.replace("/", "__")
        shutil.copyfile(root / "JPEGImages" / f"{i}.jpg", out / "frames" / f"{name}.jpg")
        boxes = []
        for obj in re.findall(r"<object>(.*?)</object>", xml, re.S):
            label = re.search(r"<name>([^<]+)</name>", obj).group(1).strip()
            v = {k: float(re.search(rf"<{k}>([^<]+)</{k}>", obj).group(1)) for k in ("xmin", "ymin", "xmax", "ymax")}
            if label in IDD_GROUP:
                boxes.append({"group": IDD_GROUP[label], "name": label,
                              "bbox": [v["xmin"], v["ymin"], v["xmax"], v["ymax"]]})
        w = int(re.search(r"<width>(\d+)</width>", xml).group(1))
        h = int(re.search(r"<height>(\d+)</height>", xml).group(1))
        gt[name] = {"width": w, "height": h, "boxes": boxes}
    (out / "gt.json").write_text(json.dumps(gt))
    (out / "frames.txt").write_text("\n".join(gt) + "\n")
    print(f"{len(gt)} frames, {sum(len(v['boxes']) for v in gt.values())} boxes -> {out}")


if __name__ == "__main__":
    main()
