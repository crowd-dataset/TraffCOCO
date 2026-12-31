"""
Replay a finished teacher run without the GPU: rebuild its final labels from what the run saved.

A run folder keeps the expensive results of the teacher: the grounding (``outputs/pipeline_cache``, and the boxes
after the size rules in ``outputs/semantic_verification/inputs``), the detector proposals
(``outputs/detector_proposals``), every verification question with both parsed replies
(``outputs/conflict_check/*.json``), the run log, which holds the sign-type and occupant replies
(``outputs/logs``), the SAM 2 masks (``outputs/segmentation``) and the surface maps
(``outputs/surface_segmentation``). This tool runs the steps that turn them into labels again, in the order of
``main.py``:

  annotation and size rules -> detector fusion -> de-duplication -> surface-covered markings -> verification
  (decision rules on the stored replies, sign type) -> signal-type, lamp-state and two-wheeler classifiers (small
  models, run on the CPU) -> rider rule -> occupant check -> stored masks -> upright-shape and mask-duplicate
  rules -> surface rules -> the same checks once more before the export, as the pipeline does -> COCO export.

The steps are the pipeline's own functions, imported from ``--code``: by default the code inside the run folder,
which is the code that made it; give a checkout of the repository to see what its rules do with the same replies.
Nothing asks the scene VLM. A step that would ask it gets the stored reply; where a reply is missing the run's
stored decision is kept, and a box the run never asked about is left as it is. Both are counted in the report and
listed in ``notes.json``. A box the run never segmented has no stored mask: it is exported with its box only and
skips the mask rules (SAM 2 needs the GPU). The run folder is only read.

Usage:
  python tools/replay_export.py --run RUN_FOLDER --out NEW_FOLDER
  python tools/replay_export.py --run RUN_FOLDER --out NEW_FOLDER --off rider
  python tools/replay_export.py --run RUN_FOLDER --out NEW_FOLDER --set conflict_check.DETECTOR_KEEP_CONFIDENCE=0.5
  python tools/replay_export.py --run RUN_FOLDER --out NEW_FOLDER --drop-grounding-retry
  python tools/replay_export.py --run RUN_FOLDER --out NEW_FOLDER --drop-scene-follow-up
  python tools/replay_export.py --run RUN_FOLDER --out NEW_FOLDER --drop-detector yolo26x
  python tools/replay_export.py --diff A/instances_final.json B/instances_final.json \
      --events A/events.jsonl --step rider       (or: --records A/conflict_check --action kept_detector_box)

``--off`` takes steps (postprocess, fusion, dedup, surface_markings, conflict_check, sign_type, signal_type,
light_state, two_wheeler, rider, occupants, masks, upright_shape, mask_duplicates, flat_barriers, roadside_support,
second_pass; ``masks`` off exports every box without its stored mask, as if SAM 2 had not run) and single rules
(fusion_replace, billboard, streetlight_lamp, video_overlay, detector_keep, neighbour_answer, pedestrian_rider).
``--set`` changes a number of a pipeline module for this replay; names that are bound when the module is loaded
(function defaults) are refused, since the change would do nothing.

Written to ``--out``: ``COCO_FORMAT/annotations/instances_final.json`` (and the split and ``_v3`` files, as the
pipeline writes them), ``conflict_check/<frame>.json``, ``events.jsonl`` (what every step did to every box),
``notes.json``, ``replay.log`` (the pipeline's own log lines), ``replay_report.json`` and, when the run has its own
export, ``differences.json`` (the box-by-box comparison with it). The copies of the frames, the YOLO text files and
the per-frame files are not written again, and neither is ``surfaces_final.json``, which no rule changes (the image
ids stay the same, so the run's file still fits). The high-precision export is made from the replay's file as from
any other: ``python -m tools.quality_gate --instances NEW_FOLDER/COCO_FORMAT/annotations/instances_final.json``.

Two parts of main.py cannot be imported and are mirrored here: the loop that asks the questions
(``run_conflict_check`` and ``check_sign_types`` create the VLM themselves) and the export records
(``export_final_datasets`` is defined inside ``main()``). The decisions inside them are the pipeline's functions.
"""

from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import importlib
import json
import logging
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

# The code of a run folder is imported from that folder and must not be written to.
sys.dont_write_bytecode = True

STEPS = (
    "postprocess", "fusion", "dedup", "surface_markings", "conflict_check", "sign_type", "signal_type",
    "light_state", "two_wheeler", "rider", "occupants", "masks", "upright_shape", "mask_duplicates", "flat_barriers",
    "roadside_support", "second_pass",
)
# Single rules: a pipeline constant set so that the rule never fires, or a fusion argument (None).
RULES: dict[str, tuple[str, str, float] | None] = {
    "fusion_replace": None,
    "streetlight_lamp": None,
    "video_overlay": None,
    "billboard": ("detector_fusion", "BILLBOARD_INSIDE", float("inf")),
    "detector_keep": ("conflict_check", "DETECTOR_KEEP_CONFIDENCE", float("inf")),
    "neighbour_answer": ("conflict_check", "NEIGHBOUR_INSIDE", float("inf")),
    "pedestrian_rider": ("conflict_check", "PEDESTRIAN_ON_VEHICLE", float("inf")),
}
MODULES = {
    "conflict_check": "annotation_pipeline.pipeline.conflict_check",
    "detector_fusion": "annotation_pipeline.pipeline.detector_fusion",
    "deduplication": "annotation_pipeline.pipeline.deduplication",
    "shape_check": "annotation_pipeline.pipeline.shape_check",
    "signal_type": "annotation_pipeline.pipeline.signal_type",
    "light_state": "annotation_pipeline.pipeline.light_state",
    "two_wheeler": "annotation_pipeline.pipeline.two_wheeler",
    "occupants": "annotation_pipeline.pipeline.occupants",
    "surface_segmenter": "annotation_pipeline.models.segmentation.surface_segmenter",
    "annotation": "annotation_pipeline.pipeline.annotation",
    "frame_location": "annotation_pipeline.pipeline.frame_location",
    "ontology_v3": "annotation_pipeline.models.ontology.ontology_v3",
    "main": "main",
}
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
SPLITS = ("train", "val", "test")
SCORE_KEYS = (
    "scene_confidence", "yolopv2_confidence", "detector_confidence", "ontology_score", "grounding_confidence",
)
VIDEO_FRAME_NAME = re.compile(r"^([A-Za-z0-9_-]{11})_\d+(?:_\d+)?$")
LOG_FORMAT = "%(asctime)s - %(levelname)-8s - %(name)s - %(message)s"
LOG_STAMP = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - \S+\s+- (\S+) - ")
LOG_SIGN = re.compile(
    r"Sign type \| (\S+) box (\[[^\]]*\]) \| '(.*)' \| options (\[[^\]]*\]) \| replies (\[[^\]]*\]) -> (\S*)\s*$",
    re.S,
)
LOG_OCCUPANT = re.compile(r"Occupant check \| (.+?) box (\([^)]*\)) \| answers (\[[^\]]*\]) -> (\w+)\s*$")
LOG_CONFLICT = re.compile(
    r"Conflict check \| (\w+) \| (\S*) box (\[[^\]]*\]) \| options (\[[^\]]*\]) \| answer (\S+) -> (\w+)\s*$"
)
LOG_SUMMARY = re.compile(
    r"^(Conflict check|Signal type|Light state|Two-wheeler type|Occupant check|Detector proposal fusion"
    r"|Upright shape check|Mask duplicate check): (\{.*\})\s*$",
    re.S,
)
# Per-box decision lines of the pipeline's log, compared between the run and the replay.
LOG_FAMILIES = (
    "Conflict check |", "Sign type |", "Signal type |", "Light state |", "Two-wheeler type |", "Rider label |",
    "Occupant check |", "Shape check |", "Duplicate check |", "Duplicate detections merged", "Removed ",
)

logger = logging.getLogger("replay")


class MissingReply(Exception):
    """A step asked for a reply the run did not store."""


class StoredQuestion:
    """The stored replies of one two-order question, given back in the order they were asked."""

    def __init__(self, replies: list[Any] | None):
        self.replies = list(replies or [])
        self.first: list[str] | None = None

    def reply(self, options: list[str]) -> Any:
        options = list(options)
        if self.first is None:
            self.first = options
        if options == self.first:
            index = 0
        elif options == self.first[::-1]:
            index = 1
        else:
            raise MissingReply("the run did not ask the options in this order")
        if index >= len(self.replies):
            raise MissingReply("the run asked this box in one order only")
        return self.replies[index]


class Crop:
    """Stands for a crop file the replay does not write: the path it would have and its box."""

    def __init__(self, path: Path, box: Any):
        self.path = Path(path)
        self.box = box


def _no_crop(image: Any, box: Any, out_path: Path, min_window: float = 0) -> Crop:
    return Crop(out_path, box)


def _stored_ask(model: Any, crop_path: Any, options: list[str], kind: str | None = None) -> Any:
    return model.reply(options)


def _stored_ask_sign(model: Any, crop_path: Any, options: list[str], hints: Any = None) -> Any:
    return model.reply(options)


def _stored_ask_occupant(model: Any, crop: Crop) -> list[Any]:
    return model.occupant_answers(crop)


class _NoVisualizer:
    def visualize(self, *args: Any, **kwargs: Any) -> None:
        return None


class _ClassifierNeeded(Exception):
    pass


class _Probe:
    """A classifier that only tells whether a step has boxes to classify."""

    threshold = 1.0

    def predict(self, image: Any, boxes: Any) -> list:
        raise _ClassifierNeeded()


def box_key(bbox: Any) -> tuple[float, ...] | None:
    try:
        key = tuple(round(float(v), 3) for v in bbox)
    except (TypeError, ValueError):
        return None
    return key if len(key) == 4 else None


def label_of(detection: dict[str, Any]) -> str:
    return str(detection.get("class_name") or detection.get("final_label") or "").strip().lower().replace(" ", "_")


def coco_box(bbox: Any, width: float, height: float) -> tuple[list[float], float] | None:
    """[x1, y1, x2, y2] -> COCO [x, y, w, h] clamped to the image, and its area (as main._coco_bbox)."""

    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4 or width <= 0 or height <= 0:
        return None
    try:
        x1, y1, x2, y2 = map(float, bbox)
    except (TypeError, ValueError):
        return None
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1, x2 = max(0.0, min(x1, float(width))), max(0.0, min(x2, float(width)))
    y1, y2 = max(0.0, min(y1, float(height))), max(0.0, min(y2, float(height)))
    w, h = x2 - x1, y2 - y1
    if w <= 0.0 or h <= 0.0:
        return None
    return [round(x1, 3), round(y1, 3), round(w, 3), round(h, 3)], w * h


def category_name(detection: dict[str, Any]) -> str:
    """The COCO category of a detection (as main._coco_normalize_category_name)."""

    label = ""
    for key in ("class_name", "final_label", "object_name", "grounding_label", "grounding_prompt"):
        value = detection.get(key)
        if isinstance(value, str) and value.strip():
            label = value.strip().lower()
            break
    return re.sub(r"\s+", " ", (label or "unidentified").replace("_", " ").replace("-", " ")).strip()


def detection_group(detection: dict[str, Any]) -> str:
    """The supercategory of a detection (as main._detection_group)."""

    keys = ("object_group", "group", "superclass", "super_class", "parent_class")
    for key in keys:
        value = detection.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    for outer in ("ontology_reasoning", "ontology"):
        prediction = (detection.get(outer) or {}).get("prediction") if isinstance(detection.get(outer), dict) else None
        if isinstance(prediction, dict):
            for key in ("superclass", "super_class", "parent_class", "object_group", "group"):
                value = prediction.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip().lower()
    return ""


def rle_counts(binary: np.ndarray) -> list[int]:
    """Uncompressed COCO run lengths, column by column, starting with the zeros (as main._coco_uncompressed_rle)."""

    flat = np.asarray(binary, dtype=bool).T.reshape(-1)
    if flat.size == 0:
        return [0]
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], change, [flat.size]))).tolist()
    return [0] + counts if flat[0] else counts


def mask_segmentation(detection: dict[str, Any], width: int, height: int) -> tuple[Any, int | None, float | None]:
    """COCO RLE, mask area and SAM score of a detection's stored mask (as main._coco_segmentation_from_detection)."""

    segmentation = detection.get("segmentation")
    if not isinstance(segmentation, dict) or not segmentation.get("mask_path"):
        return None, None, None
    path = Path(str(segmentation["mask_path"]))
    if not path.exists():
        return None, None, None
    try:
        with Image.open(path) as image:
            mask = np.asarray(image.convert("L"), dtype=np.uint8)
        if mask.shape != (height, width):
            mask = np.asarray(Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST), dtype=np.uint8)
    except Exception as exc:
        logger.warning("Could not read the mask %s: %s", path, exc)
        return None, None, None
    binary = mask > 0
    area = int(binary.sum())
    if area <= 0:
        return None, 0, None
    try:
        score = float(segmentation["score"]) if segmentation.get("score") is not None else None
    except (TypeError, ValueError):
        score = None
    return {"size": [int(height), int(width)], "counts": rle_counts(binary)}, area, score


def sam_box(bbox: Any, width: int, height: int) -> list[float] | None:
    """The box prompt SAM 2 got for ``bbox`` (as SAM2SegmentationEngine._valid_bbox)."""

    try:
        values = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    if len(values) != 4 or not all(np.isfinite(values)):
        return None
    x1, y1, x2, y2 = values
    if all(0.0 <= v <= 1.0 for v in values):
        x1, x2, y1, y2 = x1 * width, x2 * width, y1 * height, y2 * height
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1, y1 = max(0.0, min(x1, float(width - 1))), max(0.0, min(y1, float(height - 1)))
    x2, y2 = max(1.0, min(x2, float(width))), max(1.0, min(y2, float(height)))
    return None if x2 <= x1 or y2 <= y1 else [x1, y1, x2, y2]


def split_of(file_name: str, pattern: re.Pattern = VIDEO_FRAME_NAME) -> str:
    """The export's split: SHA-256 of the video id (or of the frame name), 80/10/10."""

    stem = Path(file_name).stem
    match = pattern.match(stem)
    bucket = int(hashlib.sha256((match.group(1) if match else stem).encode("utf-8")).hexdigest()[:8], 16) / 0x100000000
    return "train" if bucket < 0.80 else "val" if bucket < 0.90 else "test"


def ontology_entries(path: Path) -> list[dict]:
    """Every class entry of the ontology file, in the order main._ontology_entries gives them."""

    entries, stack = [], [json.loads(Path(path).read_text(encoding="utf-8"))]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if "class_name" in node:
                entries.append(node)
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return entries


def _literal(text: str) -> Any:
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None


def log_records(path: Path) -> list[tuple[str, str]]:
    """(logger name, message) of every record of a pipeline log; lines without a time stamp continue a message."""

    records: list[tuple[str, str]] = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = LOG_STAMP.match(line)
            if match:
                records.append((match.group(1), line[match.end():].rstrip("\n")))
            elif records:
                records[-1] = (records[-1][0], records[-1][1] + "\n" + line.rstrip("\n"))
    return records


class RunLog:
    """The replies and decisions a run wrote only into its log."""

    def __init__(self, path: Path | None):
        self.path = path
        self.available = bool(path and Path(path).exists())
        self.sign: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        self.occupant: dict[tuple, list[list[Any]]] = defaultdict(list)
        self.conflict: dict[tuple, list[Any]] = defaultdict(list)
        self.summary: dict[str, list[Any]] = defaultdict(list)
        self.lines: Counter = Counter()
        if self.available:
            for _, message in log_records(Path(path)):
                self._read(message)

    def _read(self, message: str) -> None:
        for family in LOG_FAMILIES:
            if message.startswith(family):
                self.lines[(family, message)] += 1
                break
        match = LOG_SIGN.match(message)
        if match:
            box, options, replies = (_literal(match.group(i)) for i in (2, 4, 5))
            if isinstance(box, list) and isinstance(options, list) and isinstance(replies, list):
                self.sign[(match.group(1), tuple(box))].append({
                    "description": match.group(3), "candidates": options, "replies": replies,
                    "answer": None if match.group(6) in ("", "unchanged") else match.group(6),
                })
            return
        match = LOG_OCCUPANT.match(message)
        if match:
            box, answers = _literal(match.group(2)), _literal(match.group(3))
            if isinstance(box, tuple) and isinstance(answers, list):
                self.occupant[(Path(match.group(1)).stem, box_key(box))].append(answers)
            return
        match = LOG_CONFLICT.match(message)
        if match:
            box, options = _literal(match.group(3)), _literal(match.group(4))
            if isinstance(box, list) and isinstance(options, list):
                answer = None if match.group(5) == "None" else match.group(5)
                self.conflict[(match.group(1), match.group(2), tuple(box), tuple(options))].append(answer)
            return
        match = LOG_SUMMARY.match(message)
        if match:
            self.summary[match.group(1)].append(_literal(match.group(2)))


class ConflictStore:
    """The verification records of a run (``outputs/conflict_check/<frame>.json``), by frame, box and label."""

    def __init__(self, folder: Path):
        self.by_image: dict[str, dict[tuple, list[dict[str, Any]]]] = {}
        self.records = 0
        for path in sorted(Path(folder).glob("*.json")) if Path(folder).is_dir() else []:
            try:
                records = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            table: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
            for record in records if isinstance(records, list) else []:
                table[(box_key(record.get("bbox")), record.get("label_before"))].append(record)
                self.records += 1
            self.by_image[path.stem] = table

    def find(self, stem: str, bbox: Any, label: str, kind: Any, candidates: Any) -> dict[str, Any] | None:
        found = self.by_image.get(stem, {}).get((box_key(bbox), label)) or []
        for record in found:
            if record.get("kind") == kind and record.get("candidates") == candidates:
                return record
        return found[0] if found else None


class Trace:
    """What every step did to every box, found by comparing the boxes before and after the step."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.counts: dict[str, Counter] = defaultdict(Counter)

    @staticmethod
    def snapshot(dets: dict[str, list[dict[str, Any]]]) -> dict[str, list[tuple]]:
        return {
            name: [(box_key(d.get("bbox")), label_of(d)) for d in ds if isinstance(d, dict)]
            for name, ds in dets.items()
        }

    def add(self, step: str, image: str, box: Any, action: str, label: str, to: Any = None) -> None:
        self.events.append({"step": step, "image": image, "bbox": list(box) if box else None, "action": action,
                            "label": label, "to": list(to) if isinstance(to, tuple) else to})
        self.counts[step][action] += 1

    def record(self, step: str, before: dict[str, list[tuple]], dets: dict[str, list[dict[str, Any]]]) -> None:
        after = self.snapshot(dets)
        for name in sorted(set(before) | set(after)):
            old, new = before.get(name, []), after.get(name, [])
            if old == new:
                continue
            old_map: dict[Any, list[str]] = defaultdict(list)
            new_map: dict[Any, list[str]] = defaultdict(list)
            for box, label in old:
                old_map[box].append(label)
            for box, label in new:
                new_map[box].append(label)
            moved = {
                box_key(d["grounding_bbox"]): box_key(d.get("bbox"))
                for d in dets.get(name, []) if isinstance(d, dict) and d.get("grounding_bbox")
            } if step.endswith("fusion") else {}
            for box, labels in old_map.items():
                if box in new_map:
                    if sorted(labels) != sorted(new_map[box]):
                        self.add(step, name, box, "relabelled", labels[0], new_map[box][0])
                elif box in moved and moved[box] in new_map:
                    self.add(step, name, box, "moved", labels[0], moved[box])
                else:
                    for label in labels:
                        self.add(step, name, box, "dropped", label)
            targets = set(moved.values())
            for box, labels in new_map.items():
                if box not in old_map and box not in targets:
                    for label in labels:
                        self.add(step, name, box, "added", label)


class Pipeline:
    """The pipeline's modules, imported from one code folder, with the VLM calls replaced by stored replies."""

    def __init__(self, code: Path):
        self.code = Path(code).resolve()
        if not (self.code / "annotation_pipeline").is_dir():
            raise SystemExit(f"No annotation_pipeline/ in {self.code}; give --code a run folder or a checkout.")
        loaded = sys.modules.get("annotation_pipeline")
        if loaded is not None and self.code not in Path(getattr(loaded, "__file__", "") or ".").resolve().parents:
            for name in [n for n in sys.modules if n.split(".")[0] in ("annotation_pipeline", "main", "tools")]:
                del sys.modules[name]
        sys.path.insert(0, str(self.code))
        if (self.code / "_stub").is_dir() and str(self.code / "_stub") not in sys.path:
            sys.path.append(str(self.code / "_stub"))
        self.modules: dict[str, Any] = {}
        self.missing: dict[str, str] = {}
        for key, name in MODULES.items():
            try:
                self.modules[key] = importlib.import_module(name)
            except Exception as exc:  # a module of another code version, or one that needs torch
                self.missing[key] = f"{type(exc).__name__}: {exc}"
        for key in ("conflict_check", "detector_fusion", "deduplication", "shape_check"):
            if key not in self.modules:
                raise SystemExit(f"Could not import {MODULES[key]} from {self.code}: {self.missing[key]}")
        self._saved: list[tuple[Any, str, Any]] = []

    def get(self, key: str) -> Any:
        return self.modules.get(key)

    def need(self, key: str, step: str) -> Any:
        if key not in self.modules:
            raise SystemExit(
                f"The step '{step}' needs {MODULES[key]}, which could not be imported from {self.code} "
                f"({self.missing.get(key)}). Use the pipeline's Python environment, or switch the step off (--off)."
            )
        return self.modules[key]

    def patch(self, key: str, name: str, value: Any, must_exist: bool = True) -> None:
        module = self.modules.get(key)
        if module is None:
            return
        if must_exist and not hasattr(module, name):
            raise SystemExit(f"{MODULES[key]} of {self.code} has no '{name}'; the replay tool must be adapted to it.")
        self._saved.append((module, name, getattr(module, name, None)))
        setattr(module, name, value)

    def use_stored_replies(self) -> None:
        self.patch("conflict_check", "_ask", _stored_ask)
        self.patch("conflict_check", "_ask_sign_type", _stored_ask_sign, must_exist=False)
        self.patch("occupants", "make_crop", _no_crop)
        self.patch("occupants", "_ask_occupant", _stored_ask_occupant)

    def set_number(self, target: str, value: float) -> None:
        """Change a module-level number; refuse names that the functions do not read when they run."""

        key, _, name = target.partition(".")
        module = self.modules.get(key)
        if module is None or not isinstance(getattr(module, name, None), (int, float)):
            raise SystemExit(f"--set {target}: no such number (modules: {', '.join(sorted(self.modules))}).")

        def reads(code: Any) -> bool:
            return name in code.co_names or any(reads(c) for c in code.co_consts if hasattr(c, "co_names"))

        functions = [f for f in vars(module).values() if getattr(f, "__module__", None) == module.__name__]
        if not any(reads(f.__code__) for f in functions if hasattr(f, "__code__")):
            raise SystemExit(
                f"--set {target}: no function reads this name when it runs (it is a default value fixed when "
                "the module is loaded), so the change would do nothing. Change the code and replay with --code."
            )
        self.patch(key, name, value)

    def restore(self) -> None:
        for module, name, value in reversed(self._saved):
            setattr(module, name, value)
        self._saved = []


class Replay:
    """One replay of one run folder."""

    def __init__(self, run: Path, out: Path, code: Path | None = None, start: str = "auto", off: Any = (),
                 numbers: dict[str, float] | None = None, checkpoints: dict[str, str] | None = None,
                 log: Path | None = None, limit: int = 0, classifiers: dict[str, Any] | None = None,
                 skip_detector_added: Any = (), drop_grounding_retry: bool = False,
                 drop_scene_follow_up: bool = False, drop_detectors: Any = ()):
        self.skip_detector_added = set(skip_detector_added)
        self.drop_detectors = set(drop_detectors)
        self.drop_grounding_retry = drop_grounding_retry
        self.retry_dropped = 0
        self.drop_scene_follow_up = drop_scene_follow_up
        self.follow_up_dropped = 0
        self.follow_up_objects_found = 0
        self.run = Path(run).resolve()
        self.outputs = self.run / "outputs"
        self.out = Path(out).resolve()
        if self.out == self.run or self.run in self.out.parents:
            raise SystemExit("--out must be outside the run folder: a replay never writes into a run.")
        if not self.outputs.is_dir():
            raise SystemExit(f"No outputs/ in {self.run}.")
        self.off = set(off)
        unknown = self.off - set(STEPS) - set(RULES)
        if unknown:
            raise SystemExit(f"--off: unknown {sorted(unknown)}; steps {STEPS}, rules {tuple(RULES)}.")
        own_code = (self.run / "annotation_pipeline").is_dir()
        self.code = Path(code).resolve() if code else self.run if own_code else Path(__file__).resolve().parents[1]
        self.pipe = Pipeline(self.code)
        self.numbers = dict(numbers or {})
        self.checkpoints = dict(checkpoints or {})
        self.classifiers = dict(classifiers or {})  # for tests: {"signal_type": object with predict()}
        self.limit = limit
        raw = json.loads((self.run / "config").read_text(encoding="utf-8")) if (self.run / "config").exists() else {}
        self.config = raw.get("annotation_pipeline", raw)
        self.start = start
        logs = sorted((self.outputs / "logs").glob("*.log")) if (self.outputs / "logs").is_dir() else []
        self.log = RunLog(log or (logs[-1] if logs else self.run / "run.log"))
        self.logs_found = len(logs)
        self.conflicts = ConflictStore(self.outputs / "conflict_check")
        self.trace = Trace()
        self.notes: list[dict[str, Any]] = []
        self.used: dict[str, Counter] = defaultdict(Counter)
        self.counts: dict[str, Any] = {}
        self.records: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.sign_used: Counter = Counter()
        self.occupant_asked: Counter = Counter()
        self.sizes: dict[str, tuple[int, int]] = {}
        self.pass_no = 1
        stored = self.outputs / "COCO_FORMAT" / "annotations" / "instances_final.json"
        self.stored_path = stored if stored.exists() else None
        self.stored_boxes: dict[str, set] | None = None
        self._load_ontology()

    # ------------------------------------------------------------------ setup

    def enabled(self, key: str, default: bool = True) -> bool:
        return bool(self.config.get(key, default))

    def _load_ontology(self) -> None:
        name = (self.config.get("ontology_reasoning") or {}).get("ontology_file") or "traffic_ontology_v2.json"
        path = self.code / "annotation_pipeline" / "models" / "ontology" / name
        main = self.pipe.get("main")
        if main is not None and hasattr(main, "_ontology_entries"):
            entries = main._ontology_entries(SimpleNamespace(paths=SimpleNamespace(ontology_file=path)))
        else:
            entries = ontology_entries(path)
        self.ontology_file = path
        self.entries = entries
        self.class_ids = {e["class_name"]: e.get("class_id") for e in entries}
        self.class_groups = {e["class_name"]: e.get("super_category") or "" for e in entries}
        self.class_confusions = {}
        self.sign_classes = {}
        for entry in entries:
            confusions = entry.get("common_confusions") or (entry.get("relationships") or {}).get("common_confusions")
            self.class_confusions[entry["class_name"]] = [
                item["class"] for item in confusions or [] if isinstance(item, dict) and item.get("class")
            ]
            if entry.get("super_category") == "traffic_sign":
                visual = entry.get("visual_attributes") or {}
                looks = visual.get("visual_characteristics") if isinstance(visual, dict) else None
                hint = looks[0] if isinstance(looks, list) and looks and isinstance(looks[0], str) else ""
                self.sign_classes[entry["class_name"]] = {
                    "text": entry.get("embedding_text") or entry.get("description") or "", "hint": hint,
                }

    def images(self) -> list[Path]:
        folder = self.run / "random_frames"
        found = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        count = int(self.config.get("num_images") or 0)
        found = found[:count] if count > 0 else found
        return found[:self.limit] if self.limit > 0 else found

    def note(self, step: str, what: str, image: str, bbox: Any, label: str, detail: str = "") -> None:
        self.notes.append({"pass": self.pass_no, "step": step, "what": what, "image": image,
                           "bbox": list(bbox) if isinstance(bbox, (list, tuple)) else None, "label": label,
                           "detail": detail})
        self.used[step][what] += 1

    def step(self, name: str, dets: dict[str, list[dict[str, Any]]], function: Any) -> Any:
        if name.split(":")[0] in self.off:
            return None
        before = self.trace.snapshot(dets)
        started = time.time()
        result = function()
        self.trace.record(f"{self.pass_no}.{name}", before, dets)
        self.counts.setdefault("seconds", {})[f"{self.pass_no}.{name}"] = round(time.time() - started, 1)
        return result

    # ------------------------------------------------------------------ stored replies

    def conflict_answer(self, stem: str, detection: dict[str, Any], conflict: dict[str, Any]) -> tuple[Any, list]:
        cc = self.pipe.get("conflict_check")
        label, bbox = label_of(detection), detection.get("bbox")
        kind, candidates = conflict.get("kind"), conflict["candidates"]
        record = self.conflicts.find(stem, bbox, label, kind, candidates)
        same = record is not None and record.get("kind") == kind and record.get("candidates") == candidates
        if same and record.get("replies"):
            try:
                answer, replies = cc._consistent_answer(
                    StoredQuestion(record["replies"]), None, candidates, kind, conflict.get("extra"),
                )
            except MissingReply as exc:
                self.note("conflict_check", "stored_decision_kept", stem, bbox, label, str(exc))
                return record.get("answer"), list(record["replies"])
            self.used["conflict_check"]["replayed"] += 1
            if answer != record.get("answer"):
                self.note("conflict_check", "answer_differs_from_stored", stem, bbox, label,
                          f"stored {record.get('answer')}, now {answer}")
            return answer, replies
        if record is not None:
            why = "the run stored no reply for this box" if same else "the question differs from the one the run asked"
            self.note("conflict_check", "stored_decision_kept", stem, bbox, label, why)
            return record.get("answer"), []
        rounded = tuple(round(float(v)) for v in bbox) if box_key(bbox) else ()
        logged = self.log.conflict.get((kind, label, rounded, tuple(candidates))) or []
        if logged and len(set(logged)) == 1:
            self.note("conflict_check", "stored_decision_kept", stem, bbox, label,
                      "answer from the run log; the replies were overwritten by the second pass")
            return logged[0], []
        self.note("conflict_check", "no_stored_reply", stem, bbox, label, f"{kind}: the VLM was never asked")
        return None, []

    def occupant_answers(self, crop: Crop) -> list[Any]:
        stem = re.sub(r"_occ\d+\.png$", "", crop.path.name)
        key = (stem, box_key(crop.box))
        stored = self.log.occupant.get(key)
        if stored:
            asked = self.occupant_asked[key]
            self.occupant_asked[key] += 1
            self.used["occupants"]["replayed" if asked < len(stored) else "reused_last_reply"] += 1
            return list(stored[min(asked, len(stored) - 1)])
        if not self.log.available and self.stored_boxes is not None and stem in self.sizes:
            box = coco_box(list(crop.box), *self.sizes[stem])
            kept = box is not None and tuple(box[0]) in self.stored_boxes.get(stem, set())
            self.note("occupants", "stored_decision_kept", stem, crop.box, "pedestrian",
                      "no run log: kept because the run's export has the box" if kept
                      else "no run log: dropped because the run's export does not have the box")
            return [None, None] if kept else ["occupant", "occupant"]
        self.note("occupants", "no_stored_reply", stem, crop.box, "pedestrian", "the VLM was never asked; box kept")
        return [None, None]

    # ------------------------------------------------------------------ steps

    def stage_annotation(self, images: list[Path]) -> dict[str, list[dict[str, Any]]]:
        inputs = self.outputs / "semantic_verification" / "inputs"
        start = self.start
        if start == "auto":
            can = self.pipe.get("main") is not None and self.pipe.get("annotation") is not None
            start = "annotation" if can and (self.outputs / "pipeline_cache").is_dir() else "inputs"
        self.counts["start"] = start
        if start == "inputs" and "postprocess" in self.off:
            raise SystemExit("--off postprocess needs --start annotation: the saved inputs are after the size rules.")
        dets: dict[str, list[dict[str, Any]]] = {}
        failed: list[str] = []
        check = Counter()
        if start == "inputs":
            for path in images:
                saved = inputs / f"{path.stem}.json"
                if saved.exists():
                    saved_dets = json.loads(saved.read_text(encoding="utf-8"))["detections"]
                    dets[path.name] = self.without_retry(path, saved_dets)
                else:
                    failed.append(path.name)
        else:
            main = self.pipe.need("main", "annotation (--start annotation)")
            engine = self.pipe.need("annotation", "annotation").AnnotationEngine(
                pipeline_cache_dir=self.outputs / "pipeline_cache", output_dir=self.out / "scratch",
                visualizer=_NoVisualizer(),
            )
            for path in images:
                try:
                    found = self.without_retry(path, engine.annotate_image(path))
                    if "postprocess" not in self.off:
                        found = main.postprocess_detections(image_path=path, detections=found)
                    dets[path.name] = found
                except Exception as exc:
                    failed.append(path.name)
                    logger.info("Annotation failed for %s: %s", path.name, exc)
                saved = inputs / f"{path.stem}.json"
                if path.name in dets and saved.exists():
                    same = json.loads(saved.read_text(encoding="utf-8")).get("detections") == json.loads(
                        json.dumps(dets[path.name]))
                    check["same_as_saved" if same else "differs_from_saved"] += 1
                elif path.name in dets or saved.exists():
                    check["only_replay" if path.name in dets else "only_saved"] += 1
        self.counts["annotation"] = {"frames": len(images), "with_boxes": len(dets), "failed": len(failed),
                                     "boxes": sum(len(v) for v in dets.values()), **check}
        if self.drop_grounding_retry:
            self.counts["annotation"]["grounding_retry_dropped"] = self.retry_dropped
        if self.drop_scene_follow_up:
            self.counts["annotation"]["scene_follow_up_objects"] = self.follow_up_objects_found
            self.counts["annotation"]["scene_follow_up_dropped"] = self.follow_up_dropped
        self.trace.record("1.annotation", {}, dets)
        return dets

    def retry_objects(self, path: Path) -> set[int]:
        """Scene objects whose boxes come from the grounding retry of this frame.

        The pipeline's targeted retry asks the grounder again only for scene objects that got no box in the first
        pass and saves what it found in ``outputs/locate_anything/retry/<frame>_missing_classes_parsed.json``;
        every box of those objects is therefore a retry box. (The full retry of a frame with more than 30 boxes
        replaces the whole first pass and leaves no such file; its boxes cannot be told apart and are kept.)
        """

        saved = self.outputs / "locate_anything" / "retry" / f"{path.stem}_missing_classes_parsed.json"
        if not saved.exists():
            return set()
        ids = set()
        for detection in json.loads(saved.read_text(encoding="utf-8")) or []:
            try:
                ids.add(int(detection.get("object_id")))
            except (TypeError, ValueError):
                continue
        return ids

    @staticmethod
    def _answer_entries(text: str) -> list[dict[str, Any]]:
        """The complete entries of a saved scene answer (a JSON array, possibly fenced or cut off)."""

        text = text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else ""
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), None)
        if not isinstance(data, list):
            data, start = [], text.find("[")
            decoder, pos = json.JSONDecoder(), start + 1
            while start >= 0:
                while pos < len(text) and text[pos] in " \t\r\n,":
                    pos += 1
                if pos >= len(text) or text[pos] == "]":
                    break
                try:
                    item, pos = decoder.raw_decode(text, pos)
                except json.JSONDecodeError:
                    break
                data.append(item)
        return [item for item in data if isinstance(item, dict)]

    @staticmethod
    def _entry_key(entry: dict[str, Any]) -> tuple[str, str]:
        """Name and description of a scene entry, as the scene stage compares entries."""

        name = next((entry[k] for k in ("observed_object", "object", "name", "label") if k in entry), "")
        return str(name).strip().lower(), str(entry.get("description", "")).strip().lower()

    def follow_up_objects(self, path: Path) -> set[int]:
        """Scene objects of this frame that the scene stage's second question (the follow-up) added.

        The scene stage saves its first answer in ``outputs/scene_cache/raw/<frame>.txt``, the follow-up's answer in
        ``<frame>_follow_up.txt`` and the merged objects in ``outputs/scene_cache/parsed/<frame>.json`` (first
        answer, then the kept follow-up entries, then the generic sweep entries). An object comes from the follow-up
        when its name and description are in the follow-up's answer and not in the first answer.
        """

        cache = self.outputs / "scene_cache"
        follow = cache / "raw" / f"{path.stem}_follow_up.txt"
        parsed = cache / "parsed" / f"{path.stem}.json"
        if not follow.exists() or not parsed.exists():
            return set()
        first = cache / "raw" / f"{path.stem}.txt"
        first_keys = {self._entry_key(e) for e in self._answer_entries(first.read_text(encoding="utf-8"))} \
            if first.exists() else set()
        follow_keys = {self._entry_key(e) for e in self._answer_entries(follow.read_text(encoding="utf-8"))}
        ids = set()
        for obj in json.loads(parsed.read_text(encoding="utf-8")) or []:
            if not isinstance(obj, dict) or obj.get("sweep"):
                continue
            key = self._entry_key(obj)
            if key in follow_keys and key not in first_keys:
                try:
                    ids.add(int(obj.get("object_id")))
                except (TypeError, ValueError):
                    continue
        return ids

    def without_retry(self, path: Path, found: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The grounding boxes of a frame without the retry's boxes (only with ``drop_grounding_retry``) and
        without the boxes of the scene objects the follow-up added (only with ``drop_scene_follow_up``)."""

        if not self.drop_grounding_retry and not self.drop_scene_follow_up:
            return found

        def object_id(detection: dict[str, Any]) -> int | None:
            try:
                return int(detection.get("object_id"))
            except (TypeError, ValueError):
                return None

        if self.drop_grounding_retry:
            ids = self.retry_objects(path)
            kept = [d for d in found if object_id(d) not in ids]
            self.retry_dropped += len(found) - len(kept)
            found = kept
        if self.drop_scene_follow_up:
            ids = self.follow_up_objects(path)
            self.follow_up_objects_found += len(ids)
            kept = [d for d in found if object_id(d) not in ids]
            self.follow_up_dropped += len(found) - len(kept)
            found = kept
        return found

    def stage_fusion(self, images: list[Path], dets: dict[str, list[dict[str, Any]]]) -> None:
        settings = dict(self.config.get("detector_proposals") or {})
        if not settings.get("enabled") or not any(dets.values()) or "fusion" in self.off:
            return
        fusion = self.pipe.get("detector_fusion")
        mode = "add" if "fusion_replace" in self.off else settings.get("mode") or "replace"
        totals: Counter = Counter()
        missing = 0
        for path in images:
            stored = self.outputs / "detector_proposals" / f"{path.stem}.json"
            data = json.loads(stored.read_text(encoding="utf-8")) if stored.exists() else {}
            if not stored.exists():
                missing += 1
                self.note("fusion", "no_stored_proposals", path.name, None, "", "the detectors need the GPU")
            proposals = [p for p in data.get("proposals") or [] if p.get("detector") not in self.drop_detectors]
            # The lamp heads come from the panoptic model: without its proposals there is no lamp check.
            panoptic = not any(name.startswith("mask2former") for name in self.drop_detectors)
            lamps = panoptic and fusion.LAMP_HEAD_LABEL in ((data.get("labels") or {}).get("panoptic") or [])
            fused, counts = fusion.fuse_proposals(
                dets.get(path.name, []), proposals, class_groups=self.class_groups,
                class_ids=self.class_ids, mode=mode, image_name=path.name,
                check_lamps=lamps and "streetlight_lamp" not in self.off,
                image_size=None if "video_overlay" in self.off else self.size(path),
            )
            dets[path.name] = fused
            totals.update(counts)
        self.counts["fusion"] = {**totals, "frames_without_stored_proposals": missing}
        logger.info("Detector proposal fusion: %s", dict(totals))

    def size(self, path: Path) -> tuple[int, int]:
        if path.stem not in self.sizes:
            with Image.open(path) as image:
                self.sizes[path.stem] = image.size
        return self.sizes[path.stem]

    def conflict_pass(self, images: list[Path], dets: dict[str, list[dict[str, Any]]]) -> None:
        cc = self.pipe.get("conflict_check")
        counts = Counter()
        for path in images:
            detections = dets.get(path.name, [])
            conflicts = cc.find_conflicts(detections, self.class_groups, self.class_confusions)
            if self.skip_detector_added:
                # As the pipeline's verification_skip_detector_added: these questions are not asked, the box keeps
                # its label. Defined here too, because the run folder's own code may not have the option.
                skipped = [i for i, c in conflicts.items() if c.get("kind") in self.skip_detector_added
                           and str(detections[i].get("object_id", "")).startswith("det_")
                           and self.class_groups.get(label_of(detections[i])) != cc.SIGN_GROUP
                           and label_of(detections[i]) not in ("shop_sign", "billboard")]
                for i in skipped:
                    del conflicts[i]
                counts["skipped_detector_added"] += len(skipped)
            # As the pipeline: a frame without a question still has its sign types asked.
            if not conflicts and not any(self.class_groups.get(label_of(d)) == cc.SIGN_GROUP for d in detections):
                continue
            answers, raw = {}, {}
            for index, conflict in conflicts.items():
                answers[index], replies = self.conflict_answer(path.stem, detections[index], conflict)
                if replies:
                    raw[index] = replies
            kept = cc.decide(detections, conflicts, answers, self.class_ids, self.class_groups)
            for index, replies in raw.items():
                detections[index]["conflict_check"]["replies"] = replies
            counts["checked"] += len(conflicts)
            counts["dropped"] += len(detections) - len(kept)
            dets[path.name] = kept
            if "sign_type" not in self.off and any(
                self.class_groups.get(label_of(d)) == cc.SIGN_GROUP for d in kept
            ):
                counts["sign_type_changed"] += self.sign_types(path.stem, kept)
            self.records[path.stem] += [
                {"label": label_of(d), "bbox": d.get("bbox"), **d["conflict_check"]}
                for d in (detections[i] for i in sorted(conflicts))
            ]
        self.counts.setdefault("conflict_check", []).append(dict(counts))
        logger.info("Conflict check: %s", dict(counts))

    def sign_types(self, stem: str, detections: list[dict[str, Any]]) -> int:
        """check_sign_types of the pipeline, with the description, the nearest classes and both replies from
        the run log instead of the VLM and the embedding model."""

        cc = self.pipe.get("conflict_check")
        hints = {name: entry.get("hint", "") for name, entry in self.sign_classes.items()}
        changed = 0
        for detection in detections:
            own, box = label_of(detection), cc._box(detection)
            if (
                box is None or "sign_type" in detection or self.class_groups.get(own) != cc.SIGN_GROUP
                or own not in self.sign_classes
            ):
                continue
            key = (own, tuple(round(v) for v in box))
            stored = self.log.sign.get(key) or []
            if self.sign_used[key] >= len(stored):
                self.note("sign_type", "no_stored_reply", stem, detection.get("bbox"), own,
                          "the VLM never described this sign; label kept")
                continue
            line = stored[self.sign_used[key]]
            self.sign_used[key] += 1
            try:
                answer, replies = cc._sign_type_answer(
                    StoredQuestion(line["replies"]), None, own, line["candidates"], hints)
                self.used["sign_type"]["replayed"] += 1
            except MissingReply as exc:
                answer, replies = line["answer"], line["replies"]
                self.note("sign_type", "stored_decision_kept", stem, detection.get("bbox"), own, str(exc))
            detection["sign_type"] = {"label_before": own, "description": line["description"],
                                      "candidates": line["candidates"], "replies": replies, "answer": answer}
            if answer:
                alternatives = [a for a in (detection.get("alternative_labels") or []) if a != answer]
                if own not in alternatives:
                    alternatives.append(own)
                detection["alternative_labels"] = alternatives
                detection["class_name"] = answer
                detection["final_label"] = answer.replace("_", " ")
                if self.class_ids.get(answer):
                    detection["class_id"] = self.class_ids[answer]
                changed += 1
            logging.getLogger(cc.__name__).info(
                "Sign type | %s box %s | '%s' | options %s | replies %s -> %s", own, [round(v) for v in box],
                line["description"], line["candidates"], replies, answer or "unchanged",
            )
        return changed

    def checkpoint(self, key: str) -> Path | None:
        configured = self.checkpoints.get(key) or (self.config.get(key) or {}).get("checkpoint")
        if configured:
            return Path(configured)
        for root in (self.code, self.run):
            path = root / "annotation_pipeline" / "models" / key / f"{key}.pt"
            if path.exists():
                return path
        return None

    def classify(self, key: str, function: str, images: list[Path], dets: dict[str, list[dict[str, Any]]]) -> None:
        module = self.pipe.get(key)
        if module is None or not self.enabled(f"run_{key}"):
            return  # this code version has no such step, or the run's config turns it off
        classifier = self.classifiers.get(key)
        path = None if classifier is not None else self.checkpoint(key)
        if classifier is None and (path is None or not path.exists()):
            try:  # without boxes to classify the step needs no checkpoint
                getattr(module, function)(images, dets, self.class_ids, classifier=_Probe())
            except _ClassifierNeeded:
                raise SystemExit(
                    f"No checkpoint for the {key} classifier ({path}). Give --checkpoint {key}=FILE, or switch "
                    f"the step off with --off {key}; the pipeline would skip it silently and change the labels."
                ) from None
            return
        counts = getattr(module, function)(images, dets, self.class_ids, classifier=classifier, checkpoint=path)
        self.counts.setdefault(key, []).append(counts)
        logger.info("%s: %s", key, counts)

    def occupants(self, images: list[Path], dets: dict[str, list[dict[str, Any]]]) -> None:
        module = self.pipe.get("occupants")
        if module is None or not self.enabled("run_occupant_check"):
            return
        if not any(module.occupant_candidates(dets.get(p.name) or []) for p in images):
            return
        for path in images:
            if module.occupant_candidates(dets.get(path.name) or []):
                self.size(path)
        counts = module.drop_vehicle_occupants(self, images, dets, crop_dir=self.out / "scratch")
        self.counts.setdefault("occupants", []).append(counts)
        logger.info("Occupant check: %s", counts)

    def attach_masks(self, images: list[Path], dets: dict[str, list[dict[str, Any]]]) -> None:
        counts = Counter()
        for path in images:
            detections = dets.get(path.name) or []
            if not detections:
                continue
            stored = self.outputs / "segmentation" / f"{path.stem}.json"
            records = json.loads(stored.read_text(encoding="utf-8")).get("detections", []) if stored.exists() else []
            by_box: dict[Any, list[dict[str, Any]]] = defaultdict(list)
            for record in records:
                if record.get("status") == "segmented" and record.get("mask"):
                    by_box[tuple(round(float(v), 2) for v in record["bbox"])].append(record)
            width, height = self.size(path)
            for detection in detections:
                prompt = sam_box(detection.get("bbox"), width, height) if isinstance(detection, dict) else None
                if prompt is None:
                    continue
                found = by_box.get(tuple(round(v, 2) for v in prompt))
                if not found:
                    counts["no_stored_mask"] += 1
                    self.note("masks", "no_stored_mask", path.name, detection.get("bbox"), label_of(detection),
                              "the run never segmented this box; SAM 2 needs the GPU")
                    continue
                record = found.pop(0) if len(found) > 1 else found[0]
                detection["segmentation"] = {
                    "mask_path": str(self.outputs / "segmentation" / "masks" / Path(record["mask"]).name),
                    "score": record.get("score"), "mask_area_pixels": record.get("mask_area_pixels"),
                    "status": "segmented", "bbox_prompt": prompt,
                }
                counts["attached"] += 1
        self.counts["masks"] = dict(counts)

    def verification(self, images: list[Path], dets: dict[str, list[dict[str, Any]]]) -> None:
        """The checks main.py runs before SAM 2 and again before the export."""

        pipe, surface = self.pipe, self.enabled("run_surface_segmentation", False)
        self.step("dedup", dets, lambda: pipe.get("deduplication").deduplicate_detections_by_image(dets))
        if surface:
            classes = (self.config.get("surface_segmentation") or {}).get("marking_classes") or ()
            self.step("surface_markings", dets, lambda: pipe.need(
                "surface_segmenter", "surface_markings").remove_surface_covered_markings(dets, tuple(classes)))
        if self.enabled("run_conflict_check"):
            self.step("conflict_check", dets, lambda: self.conflict_pass(images, dets))
        self.step("signal_type", dets, lambda: self.classify("signal_type", "assign_signal_types", images, dets))
        self.step("light_state", dets, lambda: self.classify("light_state", "assign_light_states", images, dets))
        self.step("two_wheeler", dets, lambda: self.classify("two_wheeler", "assign_two_wheeler_types", images, dets))
        self.step("rider", dets, lambda: pipe.get("conflict_check").align_rider_labels(dets, self.class_ids))
        self.step("occupants", dets, lambda: self.occupants(images, dets))

    def replay(self) -> dict[str, list[dict[str, Any]]]:
        pipe = self.pipe
        images = self.images()
        if self.stored_path is not None:
            stored = json.loads(self.stored_path.read_text(encoding="utf-8"))
            files = {i["id"]: Path(i["file_name"]).stem for i in stored.get("images", [])}
            self.stored_boxes = defaultdict(set)
            for annotation in stored.get("annotations", []):
                self.stored_boxes[files.get(annotation["image_id"])].add(tuple(annotation["bbox"]))
            del stored
        for rule in sorted(self.off & set(RULES)):
            if RULES[rule] is not None:
                key, name, value = RULES[rule]
                pipe.set_number(f"{key}.{name}", value)
        for target, value in self.numbers.items():
            pipe.set_number(target, value)
        pipe.use_stored_replies()
        try:
            dets = self.stage_annotation(images)
            self.step("fusion", dets, lambda: self.stage_fusion(images, dets))
            if self.enabled("run_segmentation"):
                self.verification(images, dets)
                self.step("masks", dets, lambda: self.attach_masks(images, dets))
                shape = pipe.get("shape_check")
                post = next((e.get("class_id") for e in self.entries if e.get("class_name") == shape.POST_CLASS), None)
                self.step("upright_shape", dets, lambda: self.counts.update(
                    upright_shape=_brief(shape.check_upright_shapes(dets, post_class_id=post))))
                self.step("mask_duplicates", dets, lambda: self.counts.update(
                    mask_duplicates=_brief(shape.remove_mask_duplicates(dets, class_groups=self.class_groups))))
            if self.enabled("run_surface_segmentation", False):
                self.step("flat_barriers", dets, lambda: pipe.need(
                    "surface_segmenter", "flat_barriers").remove_barriers_on_flat_ground(dets, self.outputs))
                self.step("roadside_support", dets, lambda: pipe.need(
                    "surface_segmenter", "roadside_support").remove_unsupported_roadside(dets, self.outputs))
            if "second_pass" not in self.off:
                self.pass_no = 2
                self.verification(images, dets)
        finally:
            pipe.restore()
        return dets

    # ------------------------------------------------------------------ export

    def export(self, images: list[Path], dets: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        """The records of main.export_final_datasets (which is defined inside main() and cannot be imported)."""

        main = self.pipe.get("main")
        to_box = getattr(main, "_coco_bbox", coco_box)
        to_name = getattr(main, "_coco_normalize_category_name", category_name)
        to_group = getattr(main, "_detection_group", detection_group)
        pattern = getattr(main, "_VIDEO_FRAME_NAME_RE", VIDEO_FRAME_NAME)
        locations = None
        location_module = self.pipe.get("frame_location")
        mapping = Path(self.config.get("mapping") or "mapping.csv")
        mapping = next((r / mapping for r in (self.run, self.code) if (r / mapping).exists()), mapping)
        if location_module is not None and mapping.exists():
            try:
                locations = location_module.FrameLocations(mapping)
            except Exception as exc:
                logger.warning("No frame locations (%s): %s", mapping, exc)
        valid = []
        for path in sorted(images, key=lambda p: p.name.lower()):
            try:
                with Image.open(path) as image:
                    image.verify()
                valid.append((path, self.size(path)))
            except Exception as exc:
                logger.warning("Export skipped unreadable image %s: %s", path, exc)
        names: dict[str, dict[str, Any]] = {}
        for path, (width, height) in valid:
            for detection in dets.get(path.name, []):
                if isinstance(detection, dict):
                    name = to_name(detection)
                    if name not in names:
                        names[name] = {"first": detection, "boxed": False}
                    if not names[name]["boxed"] and to_box(detection.get("bbox"), width, height) is not None:
                        names[name]["boxed"] = True
        categories = {
            name: {"id": index, "name": name, "supercategory": to_group(names[name]["first"]) or "traffic"}
            for index, name in enumerate(sorted(n for n in names if names[n]["boxed"]), start=1)
        }
        images_by_split: dict[str, list] = {s: [] for s in SPLITS}
        annotations_by_split: dict[str, list] = {s: [] for s in SPLITS}
        image_id = annotation_id = 1
        helper_mismatch = 0
        for path, (width, height) in valid:
            split = split_of(path.name, pattern)
            record = {"id": image_id, "file_name": path.name, "width": int(width), "height": int(height)}
            location = locations.lookup(path.name) if locations else None
            if location:
                record["location"] = location
            images_by_split[split].append(record)
            for detection in dets.get(path.name, []):
                box = to_box(detection.get("bbox"), width, height) if isinstance(detection, dict) else None
                if box is None:
                    continue
                helper_mismatch += box != coco_box(detection.get("bbox"), width, height)
                helper_mismatch += to_name(detection) != category_name(detection)
                segmentation, mask_area, sam_score = mask_segmentation(detection, width, height)
                annotation: dict[str, Any] = {
                    "id": annotation_id, "image_id": image_id, "category_id": categories[to_name(detection)]["id"],
                    "bbox": box[0],
                    "area": int(mask_area) if mask_area is not None and mask_area > 0 else round(box[1], 3),
                    "iscrowd": 0,
                }
                if segmentation is not None:
                    annotation["segmentation"] = segmentation
                if detection.get("object_id") is not None:
                    annotation["object_id"] = detection.get("object_id")
                if detection.get("source"):
                    annotation["source"] = str(detection["source"])
                for key in SCORE_KEYS:
                    if detection.get(key) is not None:
                        try:
                            annotation[key] = float(detection[key])
                        except (TypeError, ValueError):
                            pass
                if sam_score is not None:
                    annotation["sam_score"] = float(sam_score)
                sign_text = detection.get("sign_text")
                if isinstance(sign_text, dict) and sign_text.get("text"):
                    annotation["attributes"] = {
                        k: str(sign_text[k]) for k in ("text", "language", "meaning") if sign_text.get(k)
                    }
                if detection.get("alternative_labels"):
                    annotation["alternative_labels"] = [str(a) for a in detection["alternative_labels"]]
                annotations_by_split[split].append(annotation)
                annotation_id += 1
            image_id += 1
        self.counts["export"] = {
            "images": image_id - 1, "annotations": annotation_id - 1, "categories": len(categories),
            "helper_mismatch": helper_mismatch, "export_helpers": "main.py" if main else "built in",
        }
        return {"images": images_by_split, "annotations": annotations_by_split,
                "categories": sorted(categories.values(), key=lambda c: c["id"])}

    def write(self, export: dict[str, Any], indent: int | None = None) -> tuple[Path, dict[str, Any]]:
        folder = self.out / "COCO_FORMAT" / "annotations"
        folder.mkdir(parents=True, exist_ok=True)
        stored_info = {}
        if self.stored_path is not None:
            with open(self.stored_path, encoding="utf-8") as handle:
                head = handle.read(4000)
            match = re.search(r'"pipeline":\s*("(?:[^"\\]|\\.)*")', head)
            stored_info = {"pipeline": json.loads(match.group(1))} if match else {}
        replay = {"tool": "tools/replay_export.py", "run": str(self.run), "code": str(self.code),
                  "off": sorted(self.off), "set": self.numbers, "date": datetime.date.today().isoformat()}
        if self.drop_grounding_retry:
            replay["drop_grounding_retry"] = True
        if self.drop_scene_follow_up:
            replay["drop_scene_follow_up"] = True
        if self.drop_detectors:
            replay["drop_detectors"] = sorted(self.drop_detectors)
        v3 = self.pipe.get("ontology_v3")
        for split in SPLITS + (None,):
            name = f"instances_{split or 'final'}"
            payload = {
                "info": {
                    "description": "TraffCOCO VLM-First final annotations" + (f" ({split} split)" if split else ""),
                    "version": "1.0", "year": 2026, **stored_info, "replay": replay,
                },
                "licenses": [],
                "images": [i for s in SPLITS if split in (None, s) for i in export["images"][s]],
                "annotations": [a for s in SPLITS if split in (None, s) for a in export["annotations"][s]],
                "categories": export["categories"],
            }
            (folder / f"{name}.json").write_text(
                json.dumps(payload, indent=indent, ensure_ascii=False), encoding="utf-8")
            if v3 is not None:
                try:
                    converted, stats = v3.load_ontology_v3().convert_coco(payload)
                    (folder / f"{name}_v3.json").write_text(
                        json.dumps(converted, indent=indent, ensure_ascii=False), encoding="utf-8")
                    if split is None:
                        self.counts["v3"] = {"boxes_in": stats["boxes_in"], "boxes_out": stats["boxes_out"],
                                             "classes": len(converted["categories"])}
                except Exception as exc:
                    logger.warning("v3 box-class export failed: %s", exc)
        return folder / "instances_final.json", payload


def _brief(counts: dict[str, Any]) -> dict[str, Any]:
    return {key: len(value) if isinstance(value, list) else value for key, value in counts.items()}


# ---------------------------------------------------------------------- comparison

def _index(coco: dict[str, Any]) -> dict[str, dict[tuple, list[tuple[str, dict]]]]:
    names = {c["id"]: c["name"] for c in coco.get("categories", [])}
    files = {i["id"]: i["file_name"] for i in coco.get("images", [])}
    table: dict[str, dict[tuple, list]] = defaultdict(lambda: defaultdict(list))
    for annotation in coco.get("annotations", []):
        table[files.get(annotation["image_id"])][tuple(annotation["bbox"])].append(
            (names.get(annotation["category_id"]), annotation))
    return table


def compare_exports(stored: dict[str, Any], replay: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Box by box: identical (same frame, box and class), class changes, missing and extra boxes."""

    left, right = _index(stored), _index(replay)
    counts: Counter = Counter()
    fields: Counter = Counter()
    differences: list[dict[str, Any]] = []
    skip = ("id", "image_id", "category_id")
    for file in sorted(set(left) | set(right), key=str):
        for box in sorted(set(left.get(file, {})) | set(right.get(file, {}))):
            a = list(left.get(file, {}).get(box, []))
            b = list(right.get(file, {}).get(box, []))
            for item in list(a):
                twin = next((other for other in b if other[0] == item[0]), None)
                if twin is None:
                    continue
                a.remove(item)
                b.remove(twin)
                counts["identical"] += 1
                keys = sorted((set(item[1]) | set(twin[1])) - set(skip))
                differing = [k for k in keys if item[1].get(k) != twin[1].get(k)]
                counts["identical_in_every_field"] += not differing
                fields.update(differing)
            while a and b:
                differences.append({"type": "class_change", "image": file, "bbox": list(box),
                                    "stored": a.pop(0)[0], "replay": b.pop(0)[0]})
            differences += [{"type": "missing", "image": file, "bbox": list(box), "stored": x[0]} for x in a]
            differences += [{"type": "extra", "image": file, "bbox": list(box), "replay": x[0]} for x in b]
    counts.update(d["type"] for d in differences)
    summary = {
        "stored_boxes": len(stored.get("annotations", [])), "replay_boxes": len(replay.get("annotations", [])),
        "identical": counts["identical"], "identical_in_every_field": counts["identical_in_every_field"],
        "class_change": counts["class_change"], "missing": counts["missing"], "extra": counts["extra"],
        "fields_that_differ_on_identical_boxes": dict(fields),
        "images_stored": len(stored.get("images", [])), "images_replay": len(replay.get("images", [])),
        "same_image_records": sorted(stored.get("images", []), key=lambda i: i["id"])
        == sorted(replay.get("images", []), key=lambda i: i["id"]),
        "same_categories": stored.get("categories") == replay.get("categories"),
    }
    return summary, differences


def explain(differences: list[dict[str, Any]], events: list[dict[str, Any]], notes: list[dict[str, Any]],
            sizes: dict[str, tuple[float, float]], off: Any = ()) -> Counter:
    """Add to every difference what the replay did to that box; return the kinds of difference."""

    def key(image: str, bbox: Any) -> tuple | None:
        size = sizes.get(Path(image).stem)
        box = coco_box(list(bbox), *size) if size and bbox else None
        return (Path(image).stem, tuple(box[0])) if box else None

    history: dict[Any, list[str]] = defaultdict(list)
    for event in events:
        text = f"{event['step']}:{event['action']}" + (f"->{event['to']}" if event["action"] == "relabelled" else "")
        history[key(event["image"], event["bbox"])].append(text)
        if event["action"] == "moved":
            history[key(event["image"], event["to"])].append(f"{event['step']}:moved_here")
    remarks: dict[Any, list[str]] = defaultdict(list)
    for note in notes:
        remarks[key(note["image"], note["bbox"])].append(f"{note['step']}:{note['what']}")
    kinds: Counter = Counter()
    for difference in differences:
        where = (Path(difference["image"]).stem, tuple(difference["bbox"]))
        difference["replay_events"] = history.get(where, [])
        difference["replay_notes"] = remarks.get(where, [])
        drops = [e for e in difference["replay_events"] if e.endswith(":dropped")]
        if difference["replay_notes"]:
            why = sorted(set(difference["replay_notes"]))[0]
        elif difference["type"] == "missing":
            why = drops[-1] if drops else "never made by the replay"
        elif difference["type"] == "class_change":
            why = next((e.split("->")[0] for e in reversed(difference["replay_events"]) if ":relabelled" in e),
                       "relabelled by the run only")
        else:
            why = f"a step that is off here ({', '.join(sorted(off))})" if off else "dropped by the run only"
        difference["why"] = why
        kinds[f"{difference['type']} | {why}"] += 1
    return kinds


def touched(events: list[dict[str, Any]], step: str, sizes: dict[str, tuple[float, float]]) -> set:
    """The boxes (frame, COCO box) a step changed, from an events file."""

    boxes = set()
    for event in events:
        if event["step"].split(".", 1)[-1] != step:
            continue
        for bbox in (event["bbox"], event["to"] if event["action"] == "moved" else None):
            size = sizes.get(Path(event["image"]).stem)
            box = coco_box(list(bbox), *size) if size and bbox else None
            if box:
                boxes.add((Path(event["image"]).stem, tuple(box[0])))
    return boxes


def log_check(run_log: RunLog, replay_log: Path) -> dict[str, Any]:
    """The per-box decision lines of the pipeline's log: the run's against the replay's.

    A classifier line ends with its probabilities, which differ in the last digit between the GPU and the CPU;
    ``same_decision`` compares these lines without them.
    """

    mine = RunLog(replay_log).lines
    result = {}
    for family in LOG_FAMILIES:
        ours = Counter({m: n for (f, m), n in run_log.lines.items() if f == family})
        theirs = Counter({m: n for (f, m), n in mine.items() if f == family})
        if not ours and not theirs:
            continue
        counts = {"run": sum(ours.values()), "replay": sum(theirs.values()), "same": sum((ours & theirs).values())}
        if family in ("Signal type |", "Light state |", "Two-wheeler type |"):
            short = [Counter(), Counter()]
            for index, lines in enumerate((ours, theirs)):
                for message, number in lines.items():
                    short[index][message.rsplit(" | ", 1)[0]] += number
            counts["same_decision"] = sum((short[0] & short[1]).values())
        result[family.strip(" |")] = counts
    return result


def touched_by_action(folder: Path, action: str, sizes: dict[str, tuple[float, float]]) -> set:
    """The boxes (frame, COCO box) whose verification record in ``folder`` has this action."""

    boxes = set()
    for path in sorted(Path(folder).glob("*.json")):
        for record in json.loads(path.read_text(encoding="utf-8")):
            size = sizes.get(path.stem)
            box = coco_box(record.get("bbox"), *size) if size and record.get("action") == action else None
            if box:
                boxes.add((path.stem, tuple(box[0])))
    return boxes


def diff_main(args: argparse.Namespace) -> None:
    first = json.loads(Path(args.diff[0]).read_text(encoding="utf-8"))
    second = json.loads(Path(args.diff[1]).read_text(encoding="utf-8"))
    summary, differences = compare_exports(first, second)
    print(json.dumps(summary, indent=1))
    sizes = {Path(i["file_name"]).stem: (i["width"], i["height"]) for i in first.get("images", [])}
    boxes, what = set(), ""
    if args.events and args.step:
        events = [json.loads(line) for line in Path(args.events).read_text(encoding="utf-8").splitlines() if line]
        boxes, what = touched(events, args.step, sizes), f"step '{args.step}'"
    elif args.records and args.action:
        boxes, what = touched_by_action(args.records, args.action, sizes), f"verification action '{args.action}'"
    if what:
        inside = [d for d in differences if (Path(d["image"]).stem, tuple(d["bbox"])) in boxes]
        print(f"{what} touched {len(boxes)} box(es) of the first replay; {len(inside)} of the "
              f"{len(differences)} differing box(es) are among them")
        for difference in differences:
            if difference not in inside:
                print("  not touched by it:", json.dumps(difference))
    elif differences:
        print(json.dumps(differences[:20], indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, help="finished run folder (holds outputs/, random_frames/, config)")
    parser.add_argument("--out", type=Path, help="new folder for the replay (never inside the run folder)")
    parser.add_argument("--code", type=Path, help="pipeline code to follow (default: the run folder's own)")
    parser.add_argument("--start", choices=("auto", "annotation", "inputs"), default="auto",
                        help="annotation: rebuild the boxes from pipeline_cache; inputs: read the saved "
                             "outputs/semantic_verification/inputs (auto: annotation when main.py can be imported)")
    parser.add_argument("--off", default="", help="comma-separated steps and rules to switch off")
    parser.add_argument("--set", action="append", default=[], metavar="MODULE.NAME=NUMBER",
                        help="change a number of a pipeline module, e.g. shape_check.DUPLICATE_MASK_SHARE=0.8")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="STEP=FILE",
                        help="classifier checkpoint for signal_type, light_state or two_wheeler")
    parser.add_argument("--log", type=Path, help="the run's log (default: the last one in outputs/logs)")
    parser.add_argument("--limit", type=int, default=0, help="replay only the first N frames")
    parser.add_argument("--skip-detector-added", default="", metavar="KINDS",
                        help="verification kinds not asked for boxes the detectors added (verify,mover_verify)")
    parser.add_argument("--drop-grounding-retry", action="store_true",
                        help="leave out the boxes the grounding retry added (scene objects named in "
                             "outputs/locate_anything/retry/*_missing_classes_parsed.json)")
    parser.add_argument("--drop-scene-follow-up", action="store_true",
                        help="leave out the boxes of the scene objects the scene stage's follow-up question added "
                             "(entries of outputs/scene_cache/raw/*_follow_up.txt that are not in the first answer)")
    parser.add_argument("--drop-detector", default="", metavar="NAMES",
                        help="leave out the stored proposals of these detectors (comma separated, as named in "
                             "outputs/detector_proposals: yolo26x, mask2former_vistas_panoptic)")
    parser.add_argument("--indent", type=int, help="indent the JSON files as the pipeline does (2)")
    parser.add_argument("--no-compare", action="store_true", help="do not compare with the run's own export")
    parser.add_argument("--diff", nargs=2, metavar="INSTANCES", help="compare two exports instead of replaying")
    parser.add_argument("--events", type=Path, help="with --diff: events.jsonl of the first export's replay")
    parser.add_argument("--step", help="with --diff and --events: the step whose boxes may differ")
    parser.add_argument("--records", type=Path, help="with --diff: conflict_check/ of the first export's replay")
    parser.add_argument("--action", help="with --diff and --records: the verification action whose boxes may differ")
    args = parser.parse_args()
    if args.diff:
        diff_main(args)
        return
    if not args.run or not args.out:
        parser.error("--run and --out are needed")

    started = time.time()
    numbers = {}
    for item in args.set:
        target, _, value = item.partition("=")
        numbers[target] = float(value)
    replay = Replay(
        args.run, args.out, code=args.code, start=args.start, off=[s for s in args.off.split(",") if s],
        numbers=numbers, checkpoints=dict(item.split("=", 1) for item in args.checkpoint), log=args.log,
        limit=args.limit, skip_detector_added=[s for s in args.skip_detector_added.split(",") if s],
        drop_grounding_retry=args.drop_grounding_retry, drop_scene_follow_up=args.drop_scene_follow_up,
        drop_detectors=[s for s in args.drop_detector.split(",") if s],
    )
    replay.out.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(replay.out / "replay.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    console = logging.StreamHandler()
    console.setLevel(logging.ERROR)  # the pipeline's warnings (every box a size rule removes) go to replay.log
    logging.getLogger().handlers = [handler, console]
    logging.getLogger().setLevel(logging.INFO)

    images = replay.images()
    dets = replay.replay()
    export = replay.export(images, dets)
    path, produced = replay.write(export, args.indent)
    handler.flush()
    scratch = replay.out / "scratch"
    if scratch.is_dir() and not any(scratch.iterdir()):
        scratch.rmdir()
    (replay.out / "conflict_check").mkdir(exist_ok=True)
    for stem, records in replay.records.items():
        (replay.out / "conflict_check" / f"{stem}.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (replay.out / "events.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in replay.trace.events), encoding="utf-8")
    (replay.out / "notes.json").write_text(json.dumps(replay.notes, indent=1), encoding="utf-8")

    report: dict[str, Any] = {
        "run": str(replay.run), "code": str(replay.code), "off": sorted(replay.off), "set": numbers,
        "frames": len(images), "counts": replay.counts,
        "steps": {step: dict(counts) for step, counts in replay.trace.counts.items()},
        "stored_replies": {
            "conflict_records": replay.conflicts.records,
            "run_log": str(replay.log.path) if replay.log.available else None,
            "logs_in_run": replay.logs_found, "sign_type_lines": sum(len(v) for v in replay.log.sign.values()),
            "sign_type_keys_with_several_lines": sum(len(v) > 1 for v in replay.log.sign.values()),
            "occupant_lines": sum(len(v) for v in replay.log.occupant.values()),
            "use": {step: dict(counts) for step, counts in replay.used.items()},
        },
        "run_log_summaries": {key: value for key, value in replay.log.summary.items()},
        "modules_not_imported": replay.pipe.missing,
    }
    if replay.log.available:
        report["decision_lines"] = log_check(replay.log, replay.out / "replay.log")
    if replay.stored_path is not None and not args.no_compare:
        stored = json.loads(replay.stored_path.read_text(encoding="utf-8"))
        if args.limit:  # compare only the frames that were replayed
            names = {image["file_name"] for image in produced["images"]}
            stored["images"] = [image for image in stored["images"] if image["file_name"] in names]
            ids = {image["id"] for image in stored["images"]}
            stored["annotations"] = [a for a in stored["annotations"] if a["image_id"] in ids]
        summary, differences = compare_exports(stored, produced)
        kinds = explain(differences, replay.trace.events, replay.notes, replay.sizes, replay.off)
        report["comparison"] = {**summary, "kinds_of_difference": dict(kinds)}
        (replay.out / "differences.json").write_text(json.dumps(differences, indent=1), encoding="utf-8")
    report["seconds"] = round(time.time() - started, 1)
    (replay.out / "replay_report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("frames", "stored_replies", "comparison", "seconds") if k in report},
                     indent=1, default=str))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
