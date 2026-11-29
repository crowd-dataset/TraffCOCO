"""
Who a signal head is for: vehicles, pedestrians or cyclists.

Runs after the conflict check. Every traffic-signal box (a vehicle light
with or without its lit lamp, a pedestrian or a bicycle signal) is given
to the signal-head classifier (models/signal_type). When the classifier
is sure of another type, the box moves to that type and keeps the lamp
the VLM read: a "traffic_light_red" box that is a pedestrian head becomes
"traffic_light_pedestrian_red". The old label goes to
``alternative_labels`` and the probabilities to ``signal_type``.

Why: on 1,540 Mapillary Vistas validation images (2026-11-28), 491 of the
~570 pedestrian heads the pipeline boxed were labelled vehicle lights and
all 11 bicycle-signal labels were vehicle heads; the VLM, even asked only
"pedestrians or vehicles?", found fewer than half of the pedestrian heads.
Turn arrows, countdowns and other special signals are left alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from custom_logger import CustomLogger

logger = CustomLogger(__name__)

VEHICLE = {
    "traffic_light_3_phase": None, "traffic_light_2_phase": None, "traffic_light_off": "off",
    "traffic_light_red": "red", "traffic_light_yellow": "yellow", "traffic_light_green": "green",
}
PEDESTRIAN = {
    "pedestrian_signal": None, "ampelmann_signal": None,
    "traffic_light_pedestrian_red": "red", "traffic_light_pedestrian_green": "green",
}
BICYCLE = {
    "bicycle_signal": None, "traffic_light_bicycle_red": "red",
    "traffic_light_bicycle_yellow": "yellow", "traffic_light_bicycle_green": "green",
}
TYPE_OF = {**{k: "vehicle" for k in VEHICLE}, **{k: "pedestrian" for k in PEDESTRIAN},
           **{k: "bicycle" for k in BICYCLE}}
STATE_OF = {**VEHICLE, **PEDESTRIAN, **BICYCLE}

# Minimum probability to move a box to each type, fitted on the pipeline's
# light boxes in Vistas validation chunks 00-01 (2026-11-28). On chunks
# 02-04 (612 boxes) the signal type went from 77.8% to 90.9% right:
# pedestrian heads found 11 -> 103 of 134 (91% of the boxes moved there
# are pedestrian heads), vehicle-light labels right 79% -> 93%. Bicycle
# heads stay rare and weak (1 of 5).
MOVE_TO = {"pedestrian": 0.7, "bicycle": 0.9, "vehicle": 0.7}


def label_for(kind: str, state: str | None) -> str:
    """The class for a head of ``kind`` showing ``state`` (the lit lamp, if any)."""

    if kind == "pedestrian":
        return {"red": "traffic_light_pedestrian_red", "green": "traffic_light_pedestrian_green"}.get(
            state or "", "pedestrian_signal")
    if kind == "bicycle":
        return {"red": "traffic_light_bicycle_red", "yellow": "traffic_light_bicycle_yellow",
                "green": "traffic_light_bicycle_green"}.get(state or "", "bicycle_signal")
    return {"red": "traffic_light_red", "yellow": "traffic_light_yellow", "green": "traffic_light_green",
            "off": "traffic_light_off"}.get(state or "", "traffic_light_3_phase")


def new_label(label: str, probs: dict[str, float], move_to: dict[str, float] = MOVE_TO) -> str | None:
    """The label a box should get from the classifier's ``probs``, or None to keep it."""

    kind = TYPE_OF.get(label)
    if kind is None:
        return None
    best = max(probs, key=probs.get)
    if best == kind or probs[best] < move_to.get(best, 1.0):
        return None
    return label_for(best, STATE_OF.get(label))


def _label(d: dict[str, Any]) -> str:
    return str(d.get("class_name") or d.get("final_label") or "").strip().lower().replace(" ", "_")


def assign_signal_types(
    image_paths: list[Path],
    detections_by_image: dict[str, list[dict[str, Any]]],
    class_ids: dict[str, Any],
    classifier: Any = None,
    checkpoint: str | Path | None = None,
) -> dict[str, int]:
    """Classify every signal head and relabel the ones of another type. Changes detections in place."""

    counts = {"checked": 0, "changed": 0}
    todo = {
        p: [d for d in detections_by_image.get(p.name, []) if _label(d) in TYPE_OF and d.get("bbox")]
        for p in image_paths
    }
    todo = {p: ds for p, ds in todo.items() if ds}
    if not todo:
        return counts
    if classifier is None:
        from annotation_pipeline.models.signal_type.signal_type_classifier import (
            DEFAULT_CHECKPOINT, SignalTypeClassifier,
        )
        path = Path(checkpoint or DEFAULT_CHECKPOINT)
        if not path.exists():
            logger.warning("Signal type: no classifier at {}; signal heads keep their VLM type.", path)
            return counts
        classifier = SignalTypeClassifier(path)
    for image_path, dets in todo.items():
        with Image.open(image_path) as image:
            probs = classifier.predict(image.convert("RGB"), [d["bbox"] for d in dets])
        for d, p in zip(dets, probs):
            counts["checked"] += 1
            d["signal_type"] = {k: round(v, 3) for k, v in p.items()}
            old = _label(d)
            new = new_label(old, p)
            if not new:
                continue
            alternatives = [a for a in (d.get("alternative_labels") or []) if a != new]
            if old not in alternatives:
                alternatives.append(old)
            d["alternative_labels"] = alternatives
            d["class_name"] = new
            d["final_label"] = new.replace("_", " ")
            if class_ids.get(new):
                d["class_id"] = class_ids[new]
            counts["changed"] += 1
            logger.info("Signal type | {} | {} -> {} | {}", image_path.name, old, new, d["signal_type"])
    return counts
