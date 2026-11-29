"""
Build a YOLO detection dataset over the Vistas evaluation groups, from
either teacher labels (TraffCOCO COCO exports) or human labels (Mapillary
Vistas v2.0 polygons), for the student experiment: the same detector is
trained on each and scored on the Vistas validation images.

  # teacher: one or more exports of runs over Vistas training images
  python evaluation/student/make_yolo_dataset.py teacher --out data/teacher \
      --instances run*/outputs/COCO_FORMAT/annotations/instances_final.json \
      --images run*/random_frames --ontology annotation_pipeline/models/ontology/traffic_ontology_v2.json
  # human labels for the same images
  python evaluation/student/make_yolo_dataset.py vistas --out data/human \
      --vistas ~/datasets/mapillary-vistas --ids data/teacher/ids.txt

Frames are the Vistas images at 1920 px width (as the pipeline saw them).
Classes are the evaluation groups (evaluation/vistas/groups.py) in a
fixed order; Vistas "ignore" regions are left out. 10% of the images
(by a hash of the image id) form the validation split used to pick the
epoch; the Vistas validation set is never used here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vistas"))
from groups import pred_groups, primary_group, vistas_group  # noqa: E402

GROUPS = [
    "car", "truck", "bus", "motorcycle", "bicycle", "person", "rider", "traffic_light", "ped_bike_signal",
    "traffic_sign", "commercial_sign", "streetlight", "crosswalk", "stop_line", "arrow", "manhole",
    "traffic_cone", "temp_barrier", "camera", "parking_meter", "animal", "tram", "other_vehicle", "give_way",
]
MAX_W = 1920


def split_of(image_id: str) -> str:
    return "val" if int(hashlib.sha1(image_id.encode()).hexdigest(), 16) % 10 == 0 else "train"


def write_labels(out: Path, image_id: str, w: int, h: int, boxes: list[tuple[str, list[float]]]) -> int:
    lines = []
    for group, (x1, y1, x2, y2) in boxes:
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        cx, cy, bw, bh = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{GROUPS.index(group)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    split = split_of(image_id)
    (out / "labels" / split / f"{image_id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def prepare(out: Path) -> None:
    for d in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {g}\n" for i, g in enumerate(GROUPS))
    )


def teacher(args) -> None:
    out = Path(args.out)
    prepare(out)
    sup = {c["class_name"]: c.get("super_category") for c in json.loads(Path(args.ontology).read_text())["classes"]}
    frames = {}
    for d in args.images:
        for p in Path(d).iterdir():
            frames[p.stem] = p
    ids, n_boxes = [], 0
    for path in args.instances:
        coco = json.loads(Path(path).read_text())
        cat = {c["id"]: c["name"].replace(" ", "_") for c in coco["categories"]}
        by_img: dict = {i["id"]: [] for i in coco["images"]}
        for a in coco["annotations"]:
            cls = cat[a["category_id"]]
            g = pred_groups(cls, sup.get(cls))
            if not g:
                continue
            g = primary_group(g)
            x, y, w, h = a["bbox"]
            by_img[a["image_id"]].append((g, [x, y, x + w, y + h]))
        for im in coco["images"]:
            stem = Path(im["file_name"]).stem
            src = frames[stem]
            dst = out / "images" / split_of(stem) / src.name
            if not dst.exists():
                os.symlink(src.resolve(), dst)
            n_boxes += write_labels(out, stem, im["width"], im["height"], by_img[im["id"]])
            ids.append(stem)
    (out / "ids.txt").write_text("\n".join(ids) + "\n")
    print(f"teacher: {len(ids)} images, {n_boxes} boxes -> {out}")


def vistas(args) -> None:
    out = Path(args.out)
    prepare(out)
    root = Path(args.vistas).expanduser()
    ids = Path(args.ids).read_text().split()
    n_boxes = 0
    for stem in ids:
        dst = out / "images" / split_of(stem) / f"{stem}.jpg"
        poly = json.loads((root / "training/v2.0/polygons" / f"{stem}.json").read_text())
        W = poly.get("width")
        s = min(1.0, MAX_W / W) if W else 1.0
        if not dst.exists():
            im = Image.open(root / "training/images" / f"{stem}.jpg").convert("RGB")
            s = min(1.0, MAX_W / im.width)
            if s < 1:
                im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
            im.save(dst, quality=95)
        w, h = Image.open(dst).size
        boxes = []
        for o in poly.get("objects", []):
            g = vistas_group(o["label"])
            if not g or g == "ignore":
                continue
            xs = [p[0] * s for p in o["polygon"]]
            ys = [p[1] * s for p in o["polygon"]]
            boxes.append((g, [min(xs), min(ys), max(xs), max(ys)]))
        n_boxes += write_labels(out, stem, w, h, boxes)
    print(f"vistas: {len(ids)} images, {n_boxes} boxes -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="source", required=True)
    p = sub.add_parser("teacher")
    p.add_argument("--out", required=True)
    p.add_argument("--instances", nargs="+", required=True)
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--ontology", required=True)
    p = sub.add_parser("vistas")
    p.add_argument("--out", required=True)
    p.add_argument("--vistas", required=True)
    p.add_argument("--ids", required=True)
    args = parser.parse_args()
    teacher(args) if args.source == "teacher" else vistas(args)


if __name__ == "__main__":
    main()
