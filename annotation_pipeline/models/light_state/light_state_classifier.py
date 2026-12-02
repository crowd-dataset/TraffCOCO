"""
Lit lamp of a vehicle traffic light: red, yellow, green or off.

The scene VLM reads green lamps well but often calls a red lamp yellow:
on 300 Bosch Small Traffic Lights test frames (2026-11-30) it gave 39 of
136 matched red lights "red", 58 "yellow" and 39 no state, while 176 of
180 green lights were right. Lit red lamps on dashcam video are often
blown out to orange or white. This small CNN, trained on the Bosch
*training* lights (tools/train_light_state.py), sees the colour and where
the lit lamp sits in the head.

It is used only for upright heads (taller than ``UPRIGHT`` times their
width): the order of the lamps in horizontal heads differs between
countries (red on the left in the United States, on the right in Japan),
and the Bosch heads it learned from are all upright.

The crop and model are those of models/crop_classifier.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from annotation_pipeline.models import crop_classifier

STATES = ("red", "yellow", "green", "off")
UPRIGHT = 1.5
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "light_state.pt"


def build_model(pretrained: bool = False) -> Any:
    return crop_classifier.build_model(len(STATES), pretrained=pretrained)


def is_upright(box: Sequence[float]) -> bool:
    x1, y1, x2, y2 = box
    return (y2 - y1) >= UPRIGHT * max(1e-6, x2 - x1)


class LightStateClassifier(crop_classifier.CropClassifier):
    """Load once, then ``predict(image, boxes)`` -> one {state: probability} per box."""

    def __init__(self, checkpoint: str | Path = DEFAULT_CHECKPOINT, device: str | None = None):
        super().__init__(checkpoint, device)
