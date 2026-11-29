"""
Signal-head type: vehicle traffic light, pedestrian signal or bicycle signal.

The scene VLM cannot tell these apart on dashcam frames: signal heads are
small (median 26 px tall at 1080p on Mapillary Vistas), and in the
2026-11-28 Vistas check it called 491 of about 570 pedestrian heads
vehicle lights; asked only "pedestrians or vehicles?", it still found
fewer than half of them. This small CNN, trained on Vistas *training*
signal-head crops (tools/train_signal_type.py), answers the type from the
crop instead. The lit lamp (red, yellow, green) still comes from the VLM.

``make_input`` builds the crop the same way for training and for the
pipeline: the box widened by ``CONTEXT`` on each side, padded to a
square, resized to ``SIZE``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from PIL import Image

TYPES = ("vehicle", "pedestrian", "bicycle")
SIZE = 96
CONTEXT = 0.25
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "signal_type.pt"


def crop_box(width: int, height: int, box: Sequence[float]) -> tuple[int, int, int, int]:
    """Square crop window around ``box`` (x1, y1, x2, y2) with context, clipped to the frame."""

    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1) * (1 + 2 * CONTEXT)
    side = max(side, 8.0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left, top = round(cx - side / 2), round(cy - side / 2)
    right, bottom = round(cx + side / 2), round(cy + side / 2)
    return max(0, left), max(0, top), min(width, right), min(height, bottom)


def make_input(image: Image.Image, box: Sequence[float]) -> Image.Image:
    """The classifier's input for one box: a square RGB crop of ``SIZE`` px."""

    crop = image.crop(crop_box(image.width, image.height, box)).convert("RGB")
    side = max(crop.size)
    square = Image.new("RGB", (side, side), (0, 0, 0))
    square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return square.resize((SIZE, SIZE), Image.BILINEAR)


def build_model(pretrained: bool = False) -> Any:
    import timm

    return timm.create_model("resnet18", pretrained=pretrained, num_classes=len(TYPES))


class SignalTypeClassifier:
    """Load once, then ``predict(image, boxes)`` -> one {type: probability} per box."""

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
        return [{t: float(p[k]) for k, t in enumerate(TYPES)} for p in probs]
