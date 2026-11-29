"""
Score the lit-lamp state of the pipeline's vehicle traffic-light boxes
against the Bosch Small Traffic Lights labels (evaluation/bosch/prepare.py).

  python evaluation/bosch/light_state.py gt.json instances_final.json [more instances ...]

Each pipeline box of a vehicle light is matched to the unused Bosch light of
highest IoU (>= 0.5). For matched boxes it reports how often the state is
right, and how often the pipeline gave no state ("traffic_light_3_phase":
seen, but no lit lamp told apart), which counts as abstaining rather than
wrong. Bosch labels no pedestrian signals; boxes labelled as those are left
out.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

STATE = {
    "traffic_light_red": "Red", "traffic_light_yellow": "Yellow", "traffic_light_green": "Green",
    "traffic_light_off": "off", "traffic_light_3_phase": None, "traffic_light_2_phase": None,
}


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main() -> None:
    gt = json.loads(Path(sys.argv[1]).read_text())
    conf: Counter = Counter()
    matched = unmatched_gt = 0
    for path in sys.argv[2:]:
        coco = json.loads(Path(path).read_text())
        cat = {c["id"]: c["name"].replace(" ", "_") for c in coco["categories"]}
        img = {i["id"]: Path(i["file_name"]).stem for i in coco["images"]}
        preds: dict = {}
        for a in coco["annotations"]:
            name = cat[a["category_id"]]
            if name in STATE:
                x, y, w, h = a["bbox"]
                preds.setdefault(img[a["image_id"]], []).append((name, [x, y, x + w, y + h]))
        for frame in set(img.values()):
            G = [b for b in gt[frame]["boxes"] if b["group"] == "traffic_light"]
            used = set()
            pairs = sorted(((iou(p[1], g["bbox"]), i, j) for i, p in enumerate(preds.get(frame, []))
                            for j, g in enumerate(G)), reverse=True)
            taken = set()
            for v, i, j in pairs:
                if v < 0.5:
                    break
                if i in taken or j in used:
                    continue
                taken.add(i)
                used.add(j)
                said = STATE[preds[frame][i][0]]
                conf[(G[j]["name"], said or "no state")] += 1
                matched += 1
            unmatched_gt += len(G) - len(used)
    stated = sum(v for (t, s), v in conf.items() if s != "no state")
    right = sum(v for (t, s), v in conf.items() if s == t)
    print(f"lights matched {matched}, Bosch lights not found {unmatched_gt}")
    print(f"state given for {stated} of {matched} ({stated / max(1, matched):.1%}); "
          f"right {right} of {stated} ({right / max(1, stated):.1%})")
    for truth in ("Red", "Green", "Yellow", "off"):
        row = {s: v for (t, s), v in conf.items() if t == truth}
        print(f"  {truth:6s} {sum(row.values()):4d}  {dict(sorted(row.items(), key=lambda kv: -kv[1]))}")


if __name__ == "__main__":
    main()
