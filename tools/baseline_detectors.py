"""
Zero-shot open-vocabulary baselines on the evaluation images.

Runs Grounding DINO, OWLv2 or YOLO-World with one text prompt per
evaluation group and writes every box with its score, in the group format
that eval/score_groups.py reads ({frame: [{group, bbox, score, cls}]}).
tools/sweep_baseline.py then picks the score threshold.

  python tools/baseline_detectors.py --model gdino --images DIR --out gdino.json
  python tools/baseline_detectors.py --model owlv2 --images DIR --out owlv2.json --frames frames.txt
  python tools/baseline_detectors.py --model yoloworld --images DIR --out yw.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

# Evaluation group -> text prompt. Groups are those of the Vistas evaluation
# (eval/groups.py); prompts are plain names an open-vocabulary detector knows.
PROMPTS = {
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
    "person": "pedestrian",
    "rider": "cyclist",
    "traffic_light": "traffic light",
    "ped_bike_signal": "pedestrian traffic signal",
    "traffic_sign": "traffic sign",
    "commercial_sign": "billboard",
    "streetlight": "street lamp",
    "crosswalk": "zebra crossing",
    "stop_line": "stop line",
    "arrow": "road arrow marking",
    "manhole": "manhole cover",
    "traffic_cone": "traffic cone",
    "temp_barrier": "construction barrier",
    "camera": "surveillance camera",
    "parking_meter": "parking meter",
    "animal": "animal",
    "tram": "tram",
    "other_vehicle": "rickshaw",
    "give_way": "give way road marking",
}
GROUPS = list(PROMPTS)
# Boxes are written in the coordinates of the evaluation frames, which are
# the Vistas images resized to this width (as gt.json is).
FRAME_W = 1920


def _frames(args) -> list[Path]:
    images = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".png"))
    if args.frames:
        keep = set(Path(args.frames).read_text().split())
        images = [p for p in images if p.stem in keep]
    return images


def _frame(path: Path) -> Image.Image:
    """The image as the pipeline saw it: at most FRAME_W wide (evaluation/vistas/prepare.py)."""

    image = Image.open(path).convert("RGB")
    s = min(1.0, FRAME_W / image.width)
    if s < 1:
        image = image.resize((round(image.width * s), round(image.height * s)), Image.LANCZOS)
    return image


def run_hf(args, images) -> dict:
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    model_id = {
        "gdino": "IDEA-Research/grounding-dino-base",
        "owlv2": "google/owlv2-base-patch16-ensemble",
    }[args.model]
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to("cuda").eval()
    out = {}
    # Grounding DINO reads at most 256 text tokens: ask in chunks of groups.
    chunks = [GROUPS[i:i + 8] for i in range(0, len(GROUPS), 8)] if args.model == "gdino" else [GROUPS]
    for k, path in enumerate(images):
        image = _frame(path)
        if max(image.size) > args.max_side:
            s = args.max_side / max(image.size)
            small = image.resize((round(image.width * s), round(image.height * s)))
        else:
            s, small = 1.0, image
        boxes = []
        for groups in chunks:
            texts = [PROMPTS[g] for g in groups]
            if args.model == "gdino":
                inputs = processor(images=small, text=". ".join(texts) + ".", return_tensors="pt").to("cuda")
            else:
                inputs = processor(images=small, text=[texts], return_tensors="pt").to("cuda")
            with torch.no_grad():
                outputs = model(**inputs)
            size = torch.tensor([[small.height, small.width]], device="cuda")
            if args.model == "gdino":
                res = processor.post_process_grounded_object_detection(
                    outputs, inputs.input_ids, threshold=0.05, text_threshold=0.05, target_sizes=size)[0]
                labels = res.get("text_labels", res.get("labels"))
                for box, score, label in zip(res["boxes"].tolist(), res["scores"].tolist(), labels):
                    g = next((gg for gg in groups if PROMPTS[gg] == str(label).strip()), None)
                    if g is None:
                        g = next((gg for gg in groups if PROMPTS[gg] in str(label)), None)
                    if g:
                        boxes.append({"group": g, "bbox": [v / s for v in box], "score": round(score, 4), "cls": g})
            else:
                res = processor.post_process_object_detection(outputs, threshold=0.05, target_sizes=size)[0]
                for box, score, label in zip(res["boxes"].tolist(), res["scores"].tolist(), res["labels"].tolist()):
                    g = groups[int(label)]
                    boxes.append({"group": g, "bbox": [v / s for v in box], "score": round(score, 4), "cls": g})
        out[path.stem] = boxes
        if k % 100 == 0:
            print(k, len(images), flush=True)
    return out


def run_yoloworld(args, images) -> dict:
    from ultralytics import YOLOWorld

    model = YOLOWorld("yolov8x-worldv2.pt")
    model.set_classes([PROMPTS[g] for g in GROUPS])
    out = {}
    for k, path in enumerate(images):
        res = model.predict(_frame(path), conf=0.05, imgsz=args.max_side, verbose=False)[0]
        out[path.stem] = [
            {"group": GROUPS[int(c)], "bbox": b, "score": round(float(sc), 4), "cls": GROUPS[int(c)]}
            for b, sc, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist())
        ]
        if k % 100 == 0:
            print(k, len(images), flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["gdino", "owlv2", "yoloworld"], required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--frames", help="file listing the frame stems to run (default: all)")
    parser.add_argument("--max-side", type=int, default=1280)
    args = parser.parse_args()
    images = _frames(args)
    out = run_yoloworld(args, images) if args.model == "yoloworld" else run_hf(args, images)
    Path(args.out).write_text(json.dumps(out))
    print(f"{sum(len(v) for v in out.values())} boxes on {len(out)} frames -> {args.out}")


if __name__ == "__main__":
    main()
