"""
Zero-shot open-vocabulary baselines on the evaluation images.

Runs Grounding DINO, OWLv2, YOLO-World, LLMDet, MM-Grounding-DINO, OWLv2 large, Florence-2 or YOLOE with a few
text prompts per evaluation group and writes every box with its score, in the group format that
evaluation/vistas/score_groups.py reads ({frame: [{group, bbox, score, cls}]}). evaluation/score_sweep.py --sweep
then picks the score threshold, the same way for every model.

  python tools/baseline_detectors.py --model gdino --images DIR --out gdino.json
  python tools/baseline_detectors.py --model owlv2 --images DIR --out owlv2.json --frames frames.txt
  python tools/baseline_detectors.py --model yoloworld --images DIR --out yw.json
  python tools/baseline_detectors.py --model llmdet --model-path LOCAL_COPY --images DIR --out llmdet.json

``--model-path`` loads the weights from a local, pinned copy (the large models are not fetched by name).
LLMDet and MM-Grounding-DINO are asked like Grounding DINO (one group per batch item); OWLv2 large like OWLv2 (all
prompts at once). Florence-2 is asked once per prompt with its open-vocabulary detection task and returns boxes
without scores: every box gets score 1, so it has one operating point and no threshold to choose. YOLOE takes the
prompts as its class names (its text encoder must be next to the weights or in the working folder).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

# Evaluation group (evaluation/vistas/groups.py) -> text prompts (several per group, so that each group is
# found under its common names: IDD riders are mostly on motorcycles, and its
# three-wheelers are "auto rickshaws"). Boxes of one group found by several
# prompts are merged by NMS.
PROMPTS = {
    "car": ["car", "taxi", "jeep"],
    "truck": ["truck", "lorry"],
    "bus": ["bus", "minibus"],
    "motorcycle": ["motorcycle", "scooter"],
    "bicycle": ["bicycle"],
    "person": ["pedestrian", "person walking"],
    "rider": ["motorcyclist", "cyclist", "person riding a motorcycle"],
    "traffic_light": ["traffic light"],
    "ped_bike_signal": ["pedestrian traffic signal"],
    "traffic_sign": ["traffic sign", "road sign"],
    "commercial_sign": ["billboard", "shop sign"],
    "streetlight": ["street lamp"],
    "crosswalk": ["zebra crossing"],
    "stop_line": ["stop line"],
    "arrow": ["road arrow marking"],
    "manhole": ["manhole cover"],
    "traffic_cone": ["traffic cone"],
    "temp_barrier": ["construction barrier"],
    "camera": ["surveillance camera"],
    "parking_meter": ["parking meter"],
    "animal": ["animal", "cow", "dog"],
    "tram": ["tram", "train"],
    "other_vehicle": ["auto rickshaw", "tuk-tuk", "cart"],
    "give_way": ["give way road marking"],
}
GROUPS = list(PROMPTS)
TEXTS = [t for g in GROUPS for t in PROMPTS[g]]
GROUP_OF = {t: g for g in GROUPS for t in PROMPTS[g]}
NMS_IOU = 0.7
# Boxes are written in the coordinates of the evaluation frames, which are
# the Vistas images resized to this width (as gt.json is).
FRAME_W = 1920


def _frames(args) -> list[Path]:
    images = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".png"))
    if args.frames:
        keep = set(Path(args.frames).read_text().split())
        images = [p for p in images if p.stem in keep]
    return images


def _iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def _nms(boxes: list[dict]) -> list[dict]:
    """Per group, drop a box that overlaps a higher-scoring one by NMS_IOU or more."""

    kept: list[dict] = []
    for b in sorted(boxes, key=lambda b: -b["score"]):
        if not any(k["group"] == b["group"] and _iou(k["bbox"], b["bbox"]) >= NMS_IOU for k in kept):
            kept.append(b)
    return kept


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

    model_id = args.model_path or {
        "gdino": "IDEA-Research/grounding-dino-base",
        "owlv2": "google/owlv2-base-patch16-ensemble",
    }[args.model]
    grounding_style = args.model in ("gdino", "llmdet", "mmgdino")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to("cuda").eval()
    out = {}
    # Grounding DINO blends similar prompts asked together ("motorcycle" boxes
    # come back as "person riding a motorcycle"), so it is asked one group at a time.
    chunks = [PROMPTS[g] for g in GROUPS]
    for k, path in enumerate(images):
        image = _frame(path)
        if max(image.size) > args.max_side:
            s = args.max_side / max(image.size)
            small = image.resize((round(image.width * s), round(image.height * s)))
        else:
            s, small = 1.0, image
        boxes = []
        if grounding_style:
            # one image, one group per batch item (args.batch groups per forward pass)
            for b in range(0, len(chunks), args.batch):
                part = chunks[b:b + args.batch]
                inputs = processor(images=[small] * len(part), text=[". ".join(t) + "." for t in part],
                                   padding=True, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    outputs = model(**inputs)
                size = torch.tensor([[small.height, small.width]] * len(part), device="cuda")
                results = processor.post_process_grounded_object_detection(
                    outputs, inputs.input_ids, threshold=0.05, text_threshold=0.05, target_sizes=size)
                for texts, res in zip(part, results):
                    g = GROUP_OF[texts[0]]
                    for box, score in zip(res["boxes"].tolist(), res["scores"].tolist()):
                        boxes.append({"group": g, "bbox": [v / s for v in box], "score": round(score, 4), "cls": g})
        else:
            inputs = processor(images=small, text=[TEXTS], return_tensors="pt").to("cuda")
            with torch.no_grad():
                outputs = model(**inputs)
            size = torch.tensor([[small.height, small.width]], device="cuda")
            res = processor.post_process_object_detection(outputs, threshold=0.05, target_sizes=size)[0]
            for box, score, label in zip(res["boxes"].tolist(), res["scores"].tolist(), res["labels"].tolist()):
                g = GROUP_OF[TEXTS[int(label)]]
                boxes.append({"group": g, "bbox": [v / s for v in box], "score": round(score, 4), "cls": g})
        out[path.stem] = _nms(boxes)
        if k % 100 == 0:
            print(k, len(images), flush=True)
    return out


def run_florence(args, images) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    # Florence-2's own code (read at the pinned revision: no network, file or process access) predates this
    # transformers version: it runs with eager attention and without the generation cache.
    model = AutoModelForCausalLM.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True,
                                                 torch_dtype=torch.float16,
                                                 attn_implementation="eager").to("cuda").eval()
    task = "<OPEN_VOCABULARY_DETECTION>"
    out = {}
    for k, path in enumerate(images):
        image = _frame(path)
        boxes = []
        for b in range(0, len(TEXTS), 16):
            part = TEXTS[b:b + 16]
            inputs = processor(text=[task + t for t in part], images=[image] * len(part), return_tensors="pt",
                               padding=True).to("cuda", torch.float16)
            with torch.no_grad():
                ids = model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                                     max_new_tokens=1024, num_beams=1, do_sample=False, use_cache=False)
            texts = processor.batch_decode(ids, skip_special_tokens=False)
            for t, text in zip(part, texts):
                parsed = processor.post_process_generation(text, task=task, image_size=image.size)[task]
                for box in parsed.get("bboxes", []):
                    boxes.append({"group": GROUP_OF[t], "bbox": [float(v) for v in box], "score": 1.0,
                                  "cls": GROUP_OF[t]})
        out[path.stem] = _nms(boxes)
        if k % 100 == 0:
            print(k, len(images), flush=True)
    return out


def run_yoloe(args, images) -> dict:
    from ultralytics import YOLOE

    model = YOLOE(args.model_path)
    model.set_classes(TEXTS, model.get_text_pe(TEXTS))
    out = {}
    for k, path in enumerate(images):
        res = model.predict(_frame(path), conf=0.05, imgsz=args.max_side, verbose=False)[0]
        out[path.stem] = _nms([
            {"group": GROUP_OF[TEXTS[int(c)]], "bbox": b, "score": round(float(sc), 4), "cls": TEXTS[int(c)]}
            for b, sc, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist())
        ])
        if k % 100 == 0:
            print(k, len(images), flush=True)
    return out


def run_yoloworld(args, images) -> dict:
    from ultralytics import YOLOWorld

    model = YOLOWorld("yolov8x-worldv2.pt")
    model.set_classes(TEXTS)
    out = {}
    for k, path in enumerate(images):
        res = model.predict(_frame(path), conf=0.05, imgsz=args.max_side, verbose=False)[0]
        out[path.stem] = _nms([
            {"group": GROUP_OF[TEXTS[int(c)]], "bbox": b, "score": round(float(sc), 4), "cls": TEXTS[int(c)]}
            for b, sc, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist())
        ])
        if k % 100 == 0:
            print(k, len(images), flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["gdino", "owlv2", "yoloworld", "llmdet", "mmgdino", "owlv2l", "florence2",
                                            "yoloe"], required=True)
    parser.add_argument("--model-path", help="local copy of the weights (needed for the large models)")
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--frames", help="file listing the frame stems to run (default: all)")
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=8,
                        help="groups per forward pass of the Grounding DINO family (less on a small GPU)")
    args = parser.parse_args()
    images = _frames(args)
    if args.model in ("llmdet", "mmgdino", "owlv2l", "florence2", "yoloe") and not args.model_path:
        parser.error(f"--model {args.model} needs --model-path (a local, pinned copy)")
    if args.model == "owlv2l":
        args.model = "owlv2"
    runner = {"yoloworld": run_yoloworld, "florence2": run_florence, "yoloe": run_yoloe}.get(args.model, run_hf)
    out = runner(args, images)
    Path(args.out).write_text(json.dumps(out))
    print(f"{sum(len(v) for v in out.values())} boxes on {len(out)} frames -> {args.out}")


if __name__ == "__main__":
    main()
