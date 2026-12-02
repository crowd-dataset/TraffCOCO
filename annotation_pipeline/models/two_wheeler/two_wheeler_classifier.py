"""
Two-wheeler type: motorcycle or scooter.

The scene VLM rarely tells them apart: on 200 FGVD test frames (Indian
roads, 2026-11-30) 119 of 178 found scooters were called motorcycles.
A scooter has a step-through floor and a body panel over the engine; a
motorcycle a tank between the rider's knees and an open frame. This small
CNN (models/crop_classifier.py), trained on the FGVD *training* split
(tools/train_two_wheeler.py), answers from the crop.
"""

from __future__ import annotations

from pathlib import Path

from annotation_pipeline.models import crop_classifier

TYPES = ("motorcycle", "scooter")
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "two_wheeler.pt"


class TwoWheelerClassifier(crop_classifier.CropClassifier):
    """Load once, then ``predict(image, boxes)`` -> one {type: probability} per box."""

    def __init__(self, checkpoint: str | Path = DEFAULT_CHECKPOINT, device: str | None = None):
        super().__init__(checkpoint, device)
