"""
detector_proposals.py

Object boxes from two street-scene detectors, used as proposals next to
the VLM -> LocateAnything boxes.

LocateAnything finds few instances per prompt: on 200 human-labelled
Mapillary Vistas validation images (2026-11-22) its raw boxes covered 26%
of the labelled objects, and the exported boxes reached 71% precision but
24% recall. Two detectors trained for this find far more:

* YOLO26x (COCO) for cars, people, vehicle traffic lights and motorcycles
  (YOLO11x until 2026-12-02, see DEFAULT_YOLO_CLASSES);
* Mask2Former panoptic (Mapillary Vistas) for traffic signs, trucks,
  buses, billboards, riders, crosswalks and manholes, which COCO lacks.

Taking these groups from the detectors (classes and thresholds below)
raised F1 on 160 held-out Vistas images from 0.36 to 0.54 (precision 67%,
recall 46%; 0.49 -> 0.65 for objects at least 16 px across). The Vistas
model was trained on Vistas, so on CROWD frames it was also compared with
the reviewed boxes of the fifth global run: it found 68% of the boxes
reviewers marked right and 31% of those marked wrong, and about 70% of the
boxes it added were real objects the pipeline had missed.

Each proposal carries an ontology class (a general one, such as ``car`` or
``unreadable_traffic_sign``); the conflict check later asks the scene VLM
for the class, light state or sign type, as for any other box.

The Vistas model's hub config resizes every image to 384 x 384, which
loses most signs, lights and people in a street scene; images are run at
up to ``panoptic_max_side`` pixels on the long side instead.

Outputs (under ``outputs/detector_proposals``)
----------------------------------------------
<stem>.json   the proposals of one image (reused when the stage runs again
              with the same detector classes and YOLO weights)
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from custom_logger import CustomLogger

logger = CustomLogger(__name__)


# COCO class name -> (ontology class, minimum confidence). YOLO11x's
# thresholds were the per-group best F1 on 40 Vistas dev images (car 0.35,
# person 0.15, traffic light 0.15, motorcycle 0.25). YOLO26x scores boxes
# differently, so on 2026-12-02 its thresholds were set to give the
# precision YOLO11x had on the 143 Vistas tuning images (motorcycle kept:
# too few there). With them the proposals score as with YOLO11x on the
# 1,397 held-out Vistas images (F1 0.730 vs 0.731, objects >= 24 px) and a
# little better on IDD (0.619 vs 0.611); alone, YOLO26x is ahead on people,
# traffic lights and motorcycles.
DEFAULT_YOLO_CLASSES: dict[str, tuple[str, float]] = {
    "car": ("car", 0.40),
    "person": ("pedestrian", 0.20),
    "traffic light": ("traffic_light_3_phase", 0.25),
    "motorcycle": ("motorcycle", 0.25),
}

# Vistas v1.2 class name -> (ontology class, minimum score). Vistas labels
# a street light's lamp head only, while the pipeline boxes the whole lamp
# post, so "Street Light" boxes are not added as objects: fusion uses them
# as evidence that a streetlight box holds a lamp (see detector_fusion.py).
DEFAULT_PANOPTIC_CLASSES: dict[str, tuple[str, float]] = {
    "Traffic Sign (Front)": ("unreadable_traffic_sign", 0.7),
    "Truck": ("truck", 0.7),
    "Bus": ("city_bus", 0.7),
    "Billboard": ("billboard", 0.5),
    "Banner": ("billboard", 0.5),
    "Bicyclist": ("cyclist", 0.5),
    "Motorcyclist": ("motorcyclist", 0.5),
    "Crosswalk - Plain": ("zebra_crossing", 0.5),
    "Lane Marking - Crosswalk": ("zebra_crossing", 0.5),
    "Manhole": ("manhole_cover", 0.9),
    "Street Light": ("streetlight", 0.5),
}

# Panoptic label of a lamp head.
LAMP_HEAD_LABEL = "Street Light"

# Bicycles, animals and other vehicles (rickshaws, carts, ...): added with
# detector_proposals.extra_groups. The pipeline otherwise takes no detector
# boxes for them, so only the scene VLM finds them. Simulated on the
# existing runs (2026-12-02, adding detector boxes no teacher box covers,
# objects of at least 24 px), F1 on held-out Vistas went from 0.58 to 0.68
# for bicycles, 0.23 to 0.61 for animals and 0.13 to 0.42 for other
# vehicles, and on IDD from 0.56 to 0.64 for other vehicles. The threshold
# is the one of the other panoptic vehicle classes. Fusion keeps teacher
# boxes of these groups that no detector confirms (detector_fusion
# ADD_ONLY_GROUPS), and verification picks the fine class of an added box
# among its group's classes.
EXTRA_YOLO_CLASSES: dict[str, tuple[str, float]] = {
    "bicycle": ("bicycle", 0.7),
    "cow": ("cow_on_road", 0.7),
    "sheep": ("sheep_on_road", 0.7),
    "elephant": ("elephant_on_road", 0.7),
    "horse": ("wildlife_on_road", 0.7),
    "dog": ("wildlife_on_road", 0.7),
    "cat": ("wildlife_on_road", 0.7),
    "bear": ("wildlife_on_road", 0.7),
    "zebra": ("wildlife_on_road", 0.7),
    "giraffe": ("wildlife_on_road", 0.7),
}
EXTRA_PANOPTIC_CLASSES: dict[str, tuple[str, float]] = {
    "Bicycle": ("bicycle", 0.7),
    "Ground Animal": ("wildlife_on_road", 0.7),
    "Other Vehicle": ("auto_rickshaw", 0.7),
    "Wheeled Slow": ("handcart", 0.7),
}


# Further box sources, off unless named in ``detector_proposals.detectors``:
#
# * ``trained``: a YOLO model trained on the evaluation groups (its class names are group names, such as one
#   trained on the human labels of Mapillary Vistas, evaluation/student/), run at ``trained_image_size``;
# * ``precomputed``: boxes already made by any detector for these frames, read from group-format files
#   ({frame stem: [{group, bbox, score}]}, the format of evaluation/vistas/score_groups.py), one table each.
#
# A precomputed box may carry its own ontology class ("class_name", as the present proposals have it), which then
# replaces the table's class; and its "source". Both take a table {group: [ontology class, minimum score]}; the
# scores should be chosen on images that are never reported (evaluation/proposal_sources.py chooses them per
# group). Only the groups that detector fusion knows can become proposals (with such a source on, fusion also
# knows the further groups of SOURCE_ADD_ONLY_GROUPS; streetlight boxes become lamp-head evidence). When one of
# these sources is on, a proposal that overlaps a proposal of the same group with a higher score by
# IoU >= SOURCE_DEDUP_IOU is dropped (as in the unions of proposal_sources.py), so that one object found by two
# sources is proposed once.
DEFAULT_GROUP_CLASSES: dict[str, tuple[str, float]] = {
    "car": ("car", 0.5),
    "truck": ("truck", 0.5),
    "bus": ("city_bus", 0.5),
    "motorcycle": ("motorcycle", 0.5),
    "person": ("pedestrian", 0.5),
    "rider": ("motorcyclist", 0.5),
    "traffic_light": ("traffic_light_3_phase", 0.5),
    "traffic_sign": ("unreadable_traffic_sign", 0.5),
    "commercial_sign": ("billboard", 0.5),
    "crosswalk": ("zebra_crossing", 0.5),
    "manhole": ("manhole_cover", 0.5),
    "bicycle": ("bicycle", 0.5),
    "animal": ("wildlife_on_road", 0.5),
    "other_vehicle": ("auto_rickshaw", 0.5),
    "ped_bike_signal": ("pedestrian_signal", 0.5),
    "camera": ("traffic_camera", 0.5),
    "traffic_cone": ("traffic_cone", 0.5),
    "temp_barrier": ("construction_barrier", 0.5),
    "arrow": ("turn_arrow", 0.5),
    "stop_line": ("stop_line", 0.5),
    "give_way": ("give_way_line", 0.5),
    "parking_meter": ("parking_meter", 0.5),
    "tram": ("tram", 0.5),
    # lamp head only (Vistas): used as evidence for the streetlight check, never added as an object
    "streetlight": ("streetlight", 0.5),
}
SOURCE_DEDUP_IOU = 0.5
NEW_SOURCES = ("trained", "precomputed")

# Group of a proposal of the YOLO26x and panoptic sources, by detector label (for the de-duplication above).
LABEL_GROUPS: dict[str, str] = {
    "car": "car", "person": "person", "traffic light": "traffic_light", "motorcycle": "motorcycle",
    "bicycle": "bicycle", "Traffic Sign (Front)": "traffic_sign", "Truck": "truck", "Bus": "bus",
    "Billboard": "commercial_sign", "Banner": "commercial_sign", "Bicyclist": "rider", "Motorcyclist": "rider",
    "Crosswalk - Plain": "crosswalk", "Lane Marking - Crosswalk": "crosswalk", "Manhole": "manhole",
    "Bicycle": "bicycle", "Ground Animal": "animal", "Other Vehicle": "other_vehicle",
    "Wheeled Slow": "other_vehicle",
    **{k: "animal" for k in ("cow", "sheep", "elephant", "horse", "dog", "cat", "bear", "zebra", "giraffe")},
}


def _iou(a: list[float], b: list[float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def dedup_across_sources(boxes: list[dict]) -> list[dict]:
    """Drop a proposal that overlaps a higher-scored proposal of the same group (lamp heads are kept)."""

    def group(b: dict) -> str | None:
        return b.get("group") or LABEL_GROUPS.get(str(b.get("detector_label")))

    order = sorted(range(len(boxes)), key=lambda i: -float(boxes[i].get("detector_confidence") or 0))
    kept: list[int] = []
    for i in order:
        g = group(boxes[i])
        if g and any(group(boxes[k]) == g and _iou(boxes[k]["bbox"], boxes[i]["bbox"]) >= SOURCE_DEDUP_IOU
                     for k in kept):
            continue
        kept.append(i)
    return [boxes[i] for i in sorted(kept)]


def proposal_output_dir(outputs_dir: Path) -> Path:

    return Path(outputs_dir) / "detector_proposals"


def _class_table(raw: Any, default: dict[str, tuple[str, float]]) -> dict[str, tuple[str, float]]:
    """Config table {detector class: [ontology class, threshold]}; empty = default."""

    if not raw:
        return dict(default)
    return {str(k): (str(v[0]), float(v[1])) for k, v in dict(raw).items()}


class DetectorProposalEngine:
    """YOLO26x and Vistas panoptic Mask2Former boxes for one run."""

    def __init__(
        self,
        output_dir: Path,
        yolo_weights: str = "yolo26x.pt",
        yolo_image_size: int = 1920,
        yolo_classes: dict | None = None,
        panoptic_model_id: str = "facebook/mask2former-swin-large-mapillary-vistas-panoptic",
        panoptic_max_side: int = 1920,
        panoptic_classes: dict | None = None,
        device: str | None = None,
        extra_groups: bool = False,
        detectors: tuple | list = ("yolo", "panoptic"),
        trained_weights: str | None = None,
        trained_image_size: int = 1280,
        trained_classes: dict | None = None,
        precomputed: list | None = None,
    ) -> None:

        self.output_dir = Path(output_dir)
        self.yolo_weights = yolo_weights
        self.yolo_image_size = int(yolo_image_size)
        self.yolo_classes = _class_table(yolo_classes, DEFAULT_YOLO_CLASSES)
        self.panoptic_model_id = panoptic_model_id
        self.panoptic_max_side = int(panoptic_max_side)
        self.panoptic_classes = _class_table(panoptic_classes, DEFAULT_PANOPTIC_CLASSES)
        if extra_groups:
            # Classes the config already sets keep their own entry.
            self.yolo_classes = {**EXTRA_YOLO_CLASSES, **self.yolo_classes}
            self.panoptic_classes = {**EXTRA_PANOPTIC_CLASSES, **self.panoptic_classes}
        # Detectors left out (for ablations) get no classes, so they are not run and give no proposals; without
        # the panoptic model there is no lamp-head check.
        unknown = set(detectors) - {"yolo", "panoptic", *NEW_SOURCES}
        if unknown:
            raise ValueError(
                f"detector_proposals.detectors: unknown {sorted(unknown)}; use yolo, panoptic, trained, precomputed"
            )
        self.trained_weights = trained_weights if "trained" in detectors else None
        self.trained_image_size = int(trained_image_size)
        self.trained_classes = _class_table(trained_classes, DEFAULT_GROUP_CLASSES) if self.trained_weights else {}
        if "trained" in detectors and not trained_weights:
            raise ValueError("detector_proposals: the trained source needs trained_weights")
        self.precomputed = []
        if "precomputed" in detectors:
            if not precomputed:
                raise ValueError("detector_proposals: the precomputed source needs a list of {file, classes}")
            for item in precomputed:
                self.precomputed.append({
                    "file": str(item["file"]),
                    "name": str(item.get("name") or Path(item["file"]).stem),
                    "classes": _class_table(item.get("classes"), DEFAULT_GROUP_CLASSES),
                })
        self.dedup = bool(self.trained_weights or self.precomputed)
        if "yolo" not in detectors:
            self.yolo_classes = {}
        if "panoptic" not in detectors:
            self.panoptic_classes = {}
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # Detectors (each loaded, run over all images and released in turn)
    # ------------------------------------------------------------------

    def _run_yolo(self, image_paths: list[Path]) -> dict[str, list[dict]]:

        from ultralytics import YOLO

        model = YOLO(self.yolo_weights)
        names = model.names
        wanted = {i for i, n in names.items() if n in self.yolo_classes}
        lowest = min((t for _, t in self.yolo_classes.values()), default=0.25)
        results: dict[str, list[dict]] = {}

        try:
            for path in image_paths:
                prediction = model.predict(
                    str(path),
                    imgsz=self.yolo_image_size,
                    conf=lowest,
                    classes=sorted(wanted),
                    device=self.device,
                    verbose=False,
                )[0]
                boxes = []
                for xyxy, cls, conf in zip(
                    prediction.boxes.xyxy.tolist(),
                    prediction.boxes.cls.tolist(),
                    prediction.boxes.conf.tolist(),
                ):
                    label = names[int(cls)]
                    class_name, threshold = self.yolo_classes[label]
                    if conf < threshold:
                        continue
                    boxes.append({
                        "bbox": [round(float(v), 1) for v in xyxy],
                        "class_name": class_name,
                        "detector": Path(self.yolo_weights).stem,
                        "detector_label": label,
                        "detector_confidence": round(float(conf), 3),
                    })
                results[path.name] = boxes
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return results

    def _group_box(self, group: str, xyxy: list[float], score: float, table: dict, detector: str,
                   class_name: str | None = None) -> dict | None:
        if group not in table:
            return None
        default_class, threshold = table[group]
        if score < threshold:
            return None
        return {
            "bbox": [round(float(v), 1) for v in xyxy],
            "class_name": class_name or default_class,
            "group": group,
            "detector": detector,
            # a lamp head (Vistas streetlight) is evidence for the streetlight check, as the panoptic model's
            "detector_label": LAMP_HEAD_LABEL if group == "streetlight" else group,
            "detector_confidence": round(float(score), 3),
        }

    def _run_trained(self, image_paths: list[Path]) -> dict[str, list[dict]]:

        from ultralytics import YOLO

        model = YOLO(self.trained_weights)
        names = model.names
        lowest = min((t for _, t in self.trained_classes.values()), default=0.25)
        detector = Path(self.trained_weights).stem
        results: dict[str, list[dict]] = {}
        try:
            for path in image_paths:
                prediction = model.predict(str(path), imgsz=self.trained_image_size, conf=lowest,
                                           device=self.device, verbose=False)[0]
                boxes = []
                for xyxy, cls, conf in zip(prediction.boxes.xyxy.tolist(), prediction.boxes.cls.tolist(),
                                           prediction.boxes.conf.tolist()):
                    box = self._group_box(names[int(cls)], xyxy, conf, self.trained_classes, detector)
                    if box:
                        boxes.append(box)
                results[path.name] = boxes
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return results

    def _run_precomputed(self, image_paths: list[Path]) -> dict[str, list[dict]]:

        results: dict[str, list[dict]] = {path.name: [] for path in image_paths}
        for item in self.precomputed:
            data = json.loads(Path(item["file"]).read_text())
            for path in image_paths:
                for b in data.get(Path(path).stem, []):
                    box = self._group_box(str(b["group"]), b["bbox"], float(b.get("score", 1.0)), item["classes"],
                                          str(b.get("source") or item["name"]), b.get("class_name"))
                    if box:
                        results[path.name].append(box)
        return results

    def _panoptic_size(self, width: int, height: int) -> dict[str, int]:
        """Long side at most panoptic_max_side, multiples of 32."""

        scale = min(1.0, self.panoptic_max_side / max(width, height))
        return {
            "height": max(32, int(round(height * scale / 32)) * 32),
            "width": max(32, int(round(width * scale / 32)) * 32),
        }

    def _run_panoptic(self, image_paths: list[Path]) -> dict[str, list[dict]]:

        from transformers import (
            AutoImageProcessor,
            Mask2FormerForUniversalSegmentation,
        )

        processor = AutoImageProcessor.from_pretrained(self.panoptic_model_id)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(
            self.panoptic_model_id,
        ).to(self.device).eval()
        id2label = {int(k): v for k, v in model.config.id2label.items()}
        lowest = min((t for _, t in self.panoptic_classes.values()), default=0.5)
        results: dict[str, list[dict]] = {}

        try:
            for path in image_paths:
                image = Image.open(path).convert("RGB")
                width, height = image.size
                inputs = processor(
                    images=image,
                    size=self._panoptic_size(width, height),
                    return_tensors="pt",
                ).to(self.device)
                with torch.no_grad():
                    outputs = model(**inputs)
                panoptic = processor.post_process_panoptic_segmentation(
                    outputs,
                    threshold=lowest,
                    label_ids_to_fuse=set(),
                    target_sizes=[(height, width)],
                )[0]
                segmentation = panoptic["segmentation"]
                boxes = []
                for segment in panoptic["segments_info"]:
                    label = id2label.get(int(segment["label_id"]), "")
                    if label not in self.panoptic_classes:
                        continue
                    class_name, threshold = self.panoptic_classes[label]
                    score = float(segment["score"])
                    if score < threshold:
                        continue
                    ys, xs = torch.nonzero(segmentation == segment["id"], as_tuple=True)
                    if len(xs) == 0:
                        continue
                    boxes.append({
                        "bbox": [
                            float(xs.min()), float(ys.min()),
                            float(xs.max() + 1), float(ys.max() + 1),
                        ],
                        "class_name": class_name,
                        "detector": "mask2former_vistas_panoptic",
                        "detector_label": label,
                        "detector_confidence": round(score, 3),
                    })
                results[path.name] = boxes
        finally:
            del model, processor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return results

    # ------------------------------------------------------------------
    # Stage entry point
    # ------------------------------------------------------------------

    @property
    def checks_lamp_heads(self) -> bool:
        """Whether the proposals include lamp heads for the streetlight check."""

        return (LAMP_HEAD_LABEL in self.panoptic_classes or "streetlight" in self.trained_classes
                or any("streetlight" in p["classes"] for p in self.precomputed))

    @property
    def more_groups(self) -> bool:
        """Whether a further source is on, so that fusion also takes its further groups."""

        return self.dedup

    def _labels(self) -> dict[str, list[str]]:

        labels: dict[str, Any] = {
            "yolo": sorted(self.yolo_classes),
            "panoptic": sorted(self.panoptic_classes),
            "yolo_weights": Path(self.yolo_weights).name,
        }
        # Only with a further source on, so that the cache of the present proposals stays valid.
        if self.trained_weights:
            labels["trained"] = {"weights": Path(self.trained_weights).name,
                                 "classes": {k: list(v) for k, v in sorted(self.trained_classes.items())}}
        if self.precomputed:
            labels["precomputed"] = [
                {"name": p["name"], "classes": {k: list(v) for k, v in sorted(p["classes"].items())}}
                for p in self.precomputed
            ]
        return labels

    def process_images(self, image_paths: list[Path]) -> dict[str, list[dict]]:
        """Return {image name: proposals}; cached per image under output_dir.

        A cached file is reused only if it was made with the same detector
        classes and YOLO weights, so adding a class (such as lamp heads) or
        changing the weights runs the detectors again.
        """

        self.output_dir.mkdir(parents=True, exist_ok=True)
        proposals: dict[str, list[dict]] = {}
        todo = []
        labels = self._labels()

        for path in image_paths:
            cached = self.output_dir / f"{Path(path).stem}.json"
            if cached.exists():
                try:
                    data = json.loads(cached.read_text())
                    if data.get("labels") == labels:
                        proposals[path.name] = data["proposals"]
                        continue
                except (OSError, ValueError, KeyError):
                    pass
            todo.append(Path(path))

        if todo:
            start = time.perf_counter()
            yolo = self._run_yolo(todo) if self.yolo_classes else {}
            panoptic = self._run_panoptic(todo) if self.panoptic_classes else {}
            trained = self._run_trained(todo) if self.trained_weights else {}
            precomputed = self._run_precomputed(todo) if self.precomputed else {}
            for path in todo:
                boxes = yolo.get(path.name, []) + panoptic.get(path.name, [])
                if self.dedup:
                    boxes = dedup_across_sources(
                        boxes + trained.get(path.name, []) + precomputed.get(path.name, [])
                    )
                proposals[path.name] = boxes
                (self.output_dir / f"{path.stem}.json").write_text(json.dumps({
                    "image": path.name,
                    "labels": labels,
                    "proposals": boxes,
                }, indent=1))
            logger.info(
                "Detector proposals for {} image(s) in {:.0f} s ({} cached).",
                len(todo),
                time.perf_counter() - start,
                len(image_paths) - len(todo),
            )

        return proposals
