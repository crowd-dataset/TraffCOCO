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

The crop is built as for the signal-type classifier (``make_input``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from annotation_pipeline.models.signal_type.signal_type_classifier import make_input

STATES = ("red", "yellow", "green", "off")
UPRIGHT = 1.5
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "light_state.pt"


def build_model(pretrained: bool = False) -> Any:
    import timm

    return timm.create_model("resnet18", pretrained=pretrained, num_classes=len(STATES))


def is_upright(box: Sequence[float]) -> bool:
    x1, y1, x2, y2 = box
    return (y2 - y1) >= UPRIGHT * max(1e-6, x2 - x1)


class LightStateClassifier:
    """Load once, then ``predict(image, boxes)`` -> one {state: probability} per box."""

    def __init__(self, checkpoint: str | Path = DEFAULT_CHECKPOINT, device: str | None = None):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        state = torch.load(Path(checkpoint), map_location="cpu")
        self.model = build_model()
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()
        self.mean = torch.tensor(state.get("mean", [0.485, 0.456, 0.406])).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor(state.get("std", [0.229, 0.224, 0.225])).view(1, 3, 1, 1).to(self.device)
        self.threshold = float(state.get("threshold", 0.9))

    def predict(self, image: Image.Image, boxes: Sequence[Sequence[float]]) -> list[dict[str, float]]:
        if not boxes:
            return []
        torch = self.torch
        import numpy as np

        batch = np.stack([np.asarray(make_input(image, b), dtype=np.float32) / 255.0 for b in boxes])
        x = torch.from_numpy(batch).permute(0, 3, 1, 2).to(self.device)
        x = (x - self.mean) / self.std
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1).cpu().numpy()
        return [{s: float(p[k]) for k, s in enumerate(STATES)} for p in probs]
