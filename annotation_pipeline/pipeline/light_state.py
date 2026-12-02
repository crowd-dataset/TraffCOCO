"""
Which lamp of a vehicle traffic light is lit: red, yellow, green or off.

Runs after the signal-head type (pipeline/signal_type.py). Every upright
vehicle-light box is given to the lamp-state classifier
(models/light_state); when it is at least as sure as its threshold (fitted
on held-out Bosch training sequences) of another state, the box takes that
state: a "traffic_light_yellow" box the classifier calls red becomes
"traffic_light_red", and a "traffic_light_3_phase" box (no lamp read)
gets one. The old label goes to ``alternative_labels`` and the
probabilities to ``light_state``. Horizontal heads, pedestrian and bicycle
signals keep the VLM's state.

Why: on 300 Bosch Small Traffic Lights test frames (2026-11-30) the VLM
called 58 of 136 matched red lights yellow and gave 39 no state.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from annotation_pipeline.pipeline.signal_type import STATE_OF, TYPE_OF, label_for
from custom_logger import CustomLogger

logger = CustomLogger(__name__)


def _label(d: dict[str, Any]) -> str:
    return str(d.get("class_name") or d.get("final_label") or "").strip().lower().replace(" ", "_")


def new_state_label(label: str, probs: dict[str, float], threshold: float) -> str | None:
    """The label a vehicle-light box should get from the classifier's ``probs``, or None to keep it."""

    if TYPE_OF.get(label) != "vehicle":
        return None
    best = max(probs, key=probs.get)
    if probs[best] < threshold or best == STATE_OF.get(label):
        return None
    new = label_for("vehicle", best)
    return new if new != label else None


def assign_light_states(
    image_paths: list[Path],
    detections_by_image: dict[str, list[dict[str, Any]]],
    class_ids: dict[str, Any],
    classifier: Any = None,
    checkpoint: str | Path | None = None,
) -> dict[str, int]:
    """Read the lit lamp of every upright vehicle light and relabel where it differs. Changes detections in place."""

    from annotation_pipeline.models.light_state.light_state_classifier import is_upright

    counts = {"checked": 0, "changed": 0}
    todo = {
        p: [d for d in detections_by_image.get(p.name, [])
            if TYPE_OF.get(_label(d)) == "vehicle" and d.get("bbox") and is_upright(d["bbox"])]
        for p in image_paths
    }
    todo = {p: ds for p, ds in todo.items() if ds}
    if not todo:
        return counts
    if classifier is None:
        from annotation_pipeline.models.light_state.light_state_classifier import (
            DEFAULT_CHECKPOINT, LightStateClassifier,
        )
        path = Path(checkpoint or DEFAULT_CHECKPOINT)
        if not path.exists():
            logger.warning("Light state: no classifier at {}; lights keep the VLM's state.", path)
            return counts
        classifier = LightStateClassifier(path)
    threshold = float(getattr(classifier, "threshold", 0.9))
    for image_path, dets in todo.items():
        with Image.open(image_path) as image:
            probs = classifier.predict(image.convert("RGB"), [d["bbox"] for d in dets])
        for d, p in zip(dets, probs):
            counts["checked"] += 1
            d["light_state"] = {k: round(v, 3) for k, v in p.items()}
            old = _label(d)
            new = new_state_label(old, p, threshold)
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
            logger.info("Light state | {} | {} -> {} | {}", image_path.name, old, new, d["light_state"])
    return counts
