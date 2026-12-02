"""
A small image classifier over box crops, shared by the specialist steps that
settle what the scene VLM cannot see at dashcam resolution (lamp state,
two-wheeler type).

The crop is built as for the signal-type classifier (``make_input``: the box
widened by a quarter on each side, padded to a square, 96 px). A checkpoint
holds the ResNet-18 weights, its ``classes`` (in output order), the input
normalisation and the confidence ``threshold`` above which the pipeline acts
on a prediction; it is written by tools/crop_training.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from annotation_pipeline.models.signal_type.signal_type_classifier import make_input


def build_model(num_classes: int, pretrained: bool = False) -> Any:
    import timm

    return timm.create_model("resnet18", pretrained=pretrained, num_classes=num_classes)


class CropClassifier:
    """Load once, then ``predict(image, boxes)`` -> one {class: probability} per box."""

    def __init__(self, checkpoint: str | Path, device: str | None = None):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        state = torch.load(Path(checkpoint), map_location="cpu")
        self.classes = tuple(state.get("classes") or state["states"])
        self.model = build_model(len(self.classes))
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
        return [{c: float(p[k]) for k, c in enumerate(self.classes)} for p in probs]
