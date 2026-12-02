"""
Supervised closed-set baselines on the evaluation images: the two detectors
the pipeline takes proposals from, run alone over every class they know.

  python tools/supervised_baselines.py --model yolo --weights yolo11x.pt --images DIR --out yolo.json
  python tools/supervised_baselines.py --model m2f --images DIR --out m2f.json [--frames frames.txt]
  python tools/supervised_baselines.py --model union --inputs yolo.json m2f.json --out both.json

* yolo: YOLO11x trained on COCO (cars, people, lights, stop signs, ...).
* m2f: Mask2Former Swin-L panoptic trained on Mapillary Vistas v1.2
  (signs, riders, streetlights, billboards, crosswalks, ...), run at up to
  1,920 px on the long side as in the pipeline. On Vistas validation images
  it is in domain; on IDD it is not.
* union: both, merged by per-group NMS.

Writes the group format of evaluation/vistas/score_groups.py ({frame:
[{group, bbox, score, cls}]}) with every box down to a low score, so that
evaluation/score_sweep.py --sweep can pick the threshold as for the
zero-shot baselines.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from baseline_detectors import _frame, _frames, _nms  # noqa: E402

# COCO name -> evaluation group (evaluation/vistas/groups.py)
YOLO_GROUP = {
    "car": "car", "truck": "truck", "bus": "bus", "motorcycle": "motorcycle", "bicycle": "bicycle",
    "person": "person", "traffic light": "traffic_light", "stop sign": "traffic_sign", "train": "tram",
    **{a: "animal" for a in ("dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "cat")},
}
# Vistas v1.2 name -> evaluation group
M2F_GROUP = {
    "Car": "car", "Truck": "truck", "Trailer": "truck", "Caravan": "truck", "Bus": "bus",
    "Motorcycle": "motorcycle", "Bicycle": "bicycle", "On Rails": "tram",
    "Other Vehicle": "other_vehicle", "Wheeled Slow": "other_vehicle",
    "Person": "person", "Bicyclist": "rider", "Motorcyclist": "rider", "Other Rider": "rider",
    "Traffic Light": "traffic_light", "Traffic Sign (Front)": "traffic_sign", "Street Light": "streetlight",
    "Billboard": "commercial_sign", "Banner": "commercial_sign",
    "Crosswalk - Plain": "crosswalk", "Lane Marking - Crosswalk": "crosswalk", "Manhole": "manhole",
    "Ground Animal": "animal", "CCTV Camera": "camera",
}
M2F_ID = "facebook/mask2former-swin-large-mapillary-vistas-panoptic"
MAX_SIDE = 1920


def run_yolo(args, images) -> dict:
    from ultralytics import YOLO

    model = YOLO(args.weights)
    keep = {i for i, n in model.names.items() if n in YOLO_GROUP}
    out = {}
    for k, path in enumerate(images):
        image = _frame(path)
        res = model.predict(image, imgsz=1920, conf=0.05, classes=sorted(keep), verbose=False)[0]
        boxes = []
        for box, score, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            name = model.names[int(c)]
            boxes.append({"group": YOLO_GROUP[name], "bbox": box, "score": round(score, 4), "cls": name})
        out[path.stem] = boxes
        if k % 100 == 0:
            print(k, len(images), flush=True)
    return out


def run_m2f(args, images) -> dict:
    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    processor = AutoImageProcessor.from_pretrained(M2F_ID)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(M2F_ID).to("cuda").eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    out = {}
    for k, path in enumerate(images):
        image = _frame(path)
        w, h = image.size
        s = min(1.0, MAX_SIDE / max(w, h))
        size = {"height": max(32, round(h * s / 32) * 32), "width": max(32, round(w * s / 32) * 32)}
        inputs = processor(images=image, size=size, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = model(**inputs)
        pan = processor.post_process_panoptic_segmentation(
            outputs, threshold=0.1, label_ids_to_fuse=set(), target_sizes=[(h, w)])[0]
        seg = pan["segmentation"]
        boxes = []
        for segment in pan["segments_info"]:
            name = id2label.get(int(segment["label_id"]), "")
            if name not in M2F_GROUP:
                continue
            ys, xs = torch.nonzero(seg == segment["id"], as_tuple=True)
            if len(xs) == 0:
                continue
            boxes.append({"group": M2F_GROUP[name], "score": round(float(segment["score"]), 4), "cls": name,
                          "bbox": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]})
        out[path.stem] = boxes
        if k % 100 == 0:
            print(k, len(images), flush=True)
    return out


def union(paths) -> dict:
    parts = [json.loads(Path(p).read_text()) for p in paths]
    frames = set().union(*parts)
    return {f: _nms([b for p in parts for b in p.get(f, [])]) for f in frames}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["yolo", "m2f", "union"], required=True)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--frames", help="file listing the frame stems to run (default: all)")
    parser.add_argument("--weights", default="yolo11x.pt")
    parser.add_argument("--inputs", nargs="+", help="union: group-format files to merge")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.model == "union":
        out = union(args.inputs)
    else:
        images = _frames(args)
        out = run_yolo(args, images) if args.model == "yolo" else run_m2f(args, images)
    args.out.write_text(json.dumps(out))
    print(f"{sum(len(v) for v in out.values())} boxes on {len(out)} frames -> {args.out}")


if __name__ == "__main__":
    main()
