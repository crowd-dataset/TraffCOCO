"""Write frames and ground-truth boxes for a given list of Mapillary Vistas images, from their polygon labels.

usage: prepare_ids.py VISTAS_ROOT OUT_DIR IDS.txt [--split training] [--max-w 1920]

Like prepare.py (same group mapping, same 1920 px frames saved as PNG, same gt.json format
{frame: {width, height, boxes: [{group, name, bbox}]}}), but for a fixed list of image ids from any split, and
with each box taken from the object's polygon (``<split>/v2.0/polygons``) instead of its instance mask, for
copies of Vistas that hold no instance masks for that split. A polygon box and the instance-mask box of the same
object can differ by about a pixel. A label without instances in the Vistas config (person groups, vehicle
groups) has one region per image in the instance masks, so its polygons are merged into one box, as there.
Also writes OUT_DIR/frames.txt.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from groups import vistas_group  # noqa: E402


def frame_boxes(polygons: dict, scale: float, merged: frozenset = frozenset()) -> tuple[list[dict], set[str]]:
    """Ground-truth boxes of one image from its polygon file, scaled; and the labels that map to no group.

    The polygons of a label in ``merged`` become one box."""
    boxes, unmapped, regions = [], set(), {}
    for obj in polygons.get("objects", []):
        name = obj["label"]
        group = vistas_group(name)
        if group is None:
            unmapped.add(name)
            continue
        xs = [p[0] for p in obj["polygon"]]
        ys = [p[1] for p in obj["polygon"]]
        if name in merged:
            r = regions.setdefault(name, [min(xs), min(ys), max(xs), max(ys)])
            regions[name] = [min(r[0], min(xs)), min(r[1], min(ys)), max(r[2], max(xs)), max(r[3], max(ys))]
            continue
        boxes.append(dict(group=group, name=name,
                          bbox=[min(xs) * scale, min(ys) * scale, (max(xs) + 1) * scale, (max(ys) + 1) * scale]))
    for name, (x1, y1, x2, y2) in regions.items():
        boxes.append(dict(group=vistas_group(name), name=name,
                          bbox=[x1 * scale, y1 * scale, (x2 + 1) * scale, (y2 + 1) * scale]))
    return boxes, unmapped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("ids", type=Path)
    ap.add_argument("--split", default="training")
    ap.add_argument("--max-w", type=int, default=1920)
    a = ap.parse_args(argv)
    cfg = json.loads((a.root / "config_v2.0.json").read_text())
    merged = frozenset(lab["name"] for lab in cfg["labels"] if not lab.get("instances", True))
    ids = [line.strip() for line in a.ids.read_text().splitlines() if line.strip()]
    (a.out / "frames").mkdir(parents=True, exist_ok=True)
    gt, unmapped = {}, set()
    for i in ids:
        im = Image.open(a.root / a.split / "images" / f"{i}.jpg").convert("RGB")
        s = min(1.0, a.max_w / im.width)
        if s < 1:
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        im.save(a.out / "frames" / f"{i}.png")
        poly = json.loads((a.root / a.split / "v2.0" / "polygons" / f"{i}.json").read_text())
        boxes, miss = frame_boxes(poly, s, merged)
        unmapped |= miss
        gt[i] = dict(width=im.width, height=im.height, boxes=boxes)
    (a.out / "gt.json").write_text(json.dumps(gt))
    (a.out / "frames.txt").write_text("\n".join(gt) + "\n")
    print(len(gt), "images;", sum(len(v["boxes"]) for v in gt.values()), "boxes ->", a.out)
    print("Vistas labels not scored:", sorted(unmapped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
