"""
Motorcycle or scooter.

Runs after the verification and before riders take their vehicle's class.
Every motorcycle or scooter box is given to the two-wheeler classifier
(models/two_wheeler); when it is at least as sure as its threshold (fitted
on the FGVD validation split) of the other type, the box takes it. The old
label goes to ``alternative_labels`` and the probabilities to
``two_wheeler``. Local names (boda boda, habal habal) are left alone.

Why: on 200 FGVD test frames (2026-11-30) only 56 of 178 found scooters
were called scooters; 119 were called motorcycles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from custom_logger import CustomLogger

logger = CustomLogger(__name__)

TWO_WHEELERS = ("motorcycle", "scooter")


def _label(d: dict[str, Any]) -> str:
    return str(d.get("class_name") or d.get("final_label") or "").strip().lower().replace(" ", "_")


def new_type_label(label: str, probs: dict[str, float], threshold: float) -> str | None:
    """The label a two-wheeler box should get from the classifier's ``probs``, or None to keep it."""

    if label not in TWO_WHEELERS:
        return None
    best = max(probs, key=probs.get)
    if best == label or probs[best] < threshold:
        return None
    return best


def assign_two_wheeler_types(
    image_paths: list[Path],
    detections_by_image: dict[str, list[dict[str, Any]]],
    class_ids: dict[str, Any],
    classifier: Any = None,
    checkpoint: str | Path | None = None,
) -> dict[str, int]:
    """Classify every motorcycle and scooter box and relabel where it differs. Changes detections in place."""

    counts = {"checked": 0, "changed": 0}
    todo = {
        p: [d for d in detections_by_image.get(p.name, []) if _label(d) in TWO_WHEELERS and d.get("bbox")]
        for p in image_paths
    }
    todo = {p: ds for p, ds in todo.items() if ds}
    if not todo:
        return counts
    if classifier is None:
        from annotation_pipeline.models.two_wheeler.two_wheeler_classifier import (
            DEFAULT_CHECKPOINT, TwoWheelerClassifier,
        )
        path = Path(checkpoint or DEFAULT_CHECKPOINT)
        if not path.exists():
            logger.warning("Two-wheeler type: no classifier at {}; two-wheelers keep their VLM type.", path)
            return counts
        classifier = TwoWheelerClassifier(path)
    threshold = float(getattr(classifier, "threshold", 0.9))
    for image_path, dets in todo.items():
        with Image.open(image_path) as image:
            probs = classifier.predict(image.convert("RGB"), [d["bbox"] for d in dets])
        for d, p in zip(dets, probs):
            counts["checked"] += 1
            d["two_wheeler"] = {k: round(v, 3) for k, v in p.items()}
            old = _label(d)
            new = new_type_label(old, p, threshold)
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
            logger.info("Two-wheeler type | {} | {} -> {} | {}", image_path.name, old, new, d["two_wheeler"])
    return counts
