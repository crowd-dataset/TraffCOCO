"""
Score the vehicle type of the pipeline's boxes against FGVD
(evaluation/fgvd/prepare.py).

  python evaluation/fgvd/vehicle_type.py gt.json instances_final.json [more instances ...] [--min-side 24]

Each FGVD vehicle is matched to the unused pipeline vehicle box of highest
IoU (>= 0.5), whatever its class. Reported: the share of FGVD vehicles found,
type accuracy over the matched ones, and the confusion table (rows FGVD,
columns pipeline). FGVD labels only motor vehicles of its seven types, so
precision is not reported.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

# pipeline fine class -> FGVD type; vehicle classes FGVD has no type for map to "other"
TYPE = {
    "car": "car", "suv": "car", "van": "car", "taxi": "car", "kei_car": "car", "police_vehicle": "car",
    "willys_jeep": "car", "london_black_cab": "car", "ambulance": "car",
    "motorcycle": "motorcycle", "scooter": "scooter",
    "auto_rickshaw": "autorickshaw", "electric_tempo": "autorickshaw", "qingqi_rickshaw": "autorickshaw",
    "nosimon": "autorickshaw",
    "truck": "truck", "pickup_truck": "truck", "tanker_truck": "truck", "concrete_mixer": "truck",
    "tow_truck": "truck", "semi_trailer": "truck", "jingle_truck": "truck", "fire_truck": "truck",
    "minibus": "mini-bus", "city_bus": "bus", "school_bus": "bus", "double_decker_bus": "bus",
}
VEHICLE_OTHER = {"bicycle", "cycle_rickshaw", "handcart", "bullock_cart", "tonga", "becak", "tricycle_ph",
                 "tram", "jeepney", "songthaew", "chiva_bus", "diablo_rojo", "transmilenio_bus", "road_train",
                 "mining_truck", "snowplow"}
ORDER = ["car", "motorcycle", "scooter", "autorickshaw", "truck", "bus", "mini-bus", "other"]


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gt")
    ap.add_argument("instances", nargs="+")
    ap.add_argument("--min-side", type=float, default=0)
    a = ap.parse_args()
    gt = json.loads(Path(a.gt).read_text())
    conf: Counter = Counter()
    total = 0
    for path in a.instances:
        coco = json.loads(Path(path).read_text())
        cat = {c["id"]: c["name"].replace(" ", "_") for c in coco["categories"]}
        img = {i["id"]: Path(i["file_name"]).stem for i in coco["images"]}
        preds: dict = {}
        for ann in coco["annotations"]:
            name = cat[ann["category_id"]]
            if name in TYPE or name in VEHICLE_OTHER:
                x, y, w, h = ann["bbox"]
                preds.setdefault(img[ann["image_id"]], []).append((TYPE.get(name, "other"), [x, y, x + w, y + h]))
        for frame in set(img.values()) & set(gt):
            G = [b for b in gt[frame]["boxes"]
                 if min(b["bbox"][2] - b["bbox"][0], b["bbox"][3] - b["bbox"][1]) >= a.min_side]
            total += len(G)
            P = preds.get(frame, [])
            pairs = sorted(((iou(p[1], g["bbox"]), i, j) for i, p in enumerate(P) for j, g in enumerate(G)),
                           reverse=True)
            taken, used = set(), set()
            for v, i, j in pairs:
                if v < 0.5:
                    break
                if i in taken or j in used:
                    continue
                taken.add(i)
                used.add(j)
                conf[(G[j]["name"], P[i][0])] += 1
    matched = sum(conf.values())
    right = sum(v for (g, p), v in conf.items() if g == p)
    print(f"FGVD vehicles {total}, found {matched} ({100 * matched / max(total, 1):.1f}%), "
          f"type right {right} ({100 * right / max(matched, 1):.1f}% of found)")
    cols = [c for c in ORDER if any(p == c for (_, p) in conf)]
    print("FGVD \\ pipeline".ljust(16) + "".join(c[:10].rjust(11) for c in cols))
    for g in ORDER:
        if any(gg == g for (gg, _) in conf):
            row = [conf[(g, c)] for c in cols]
            acc = 100 * conf[(g, g)] / sum(row)
            print(g.ljust(16) + "".join(str(v).rjust(11) for v in row) + f"   acc {acc:.1f}%")


if __name__ == "__main__":
    main()
