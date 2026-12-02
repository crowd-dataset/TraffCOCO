"""
Train the lit-lamp classifier (red / yellow / green / off) on the Bosch
Small Traffic Lights *training* split.

  python tools/train_light_state.py extract --zip ~/datasets/bstld/dataset_train_rgb.zip --out light_crops.npz
  python tools/train_light_state.py train --crops light_crops.npz \
      --out annotation_pipeline/models/light_state/light_state.pt

``extract`` cuts every unoccluded upright light of at least ``--min-height``
px (arrow states count as their colour: "RedLeft" is red), with the box
moved and resized a little as a detector box would be; yellow and off
lights, which are rare, are cut three times. ``train`` fine-tunes an
ImageNet ResNet-18 with a class-balanced sampler and the same blur and
brightness augmentation as the signal-type classifier, but no colour
change. Whole recording sequences (about 10% of the lights) are held out
to pick the epoch and the confidence threshold: the lowest probability at
which the held-out predictions are at least ``--target`` precise. The
Bosch test split is never used here; the pipeline is scored on it
(evaluation/bosch/light_state.py).
"""

from __future__ import annotations

import argparse
import io
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from annotation_pipeline.models.light_state.light_state_classifier import STATES, UPRIGHT  # noqa: E402
from annotation_pipeline.models.signal_type.signal_type_classifier import make_input  # noqa: E402
from crop_training import train_crops  # noqa: E402

RAW = 128  # stored crop size; training shrinks and resizes to SIZE


def state_of(label: str) -> str | None:
    label = label.lower()
    return next((s for s in STATES if label.startswith(s)), None)


def extract(args) -> None:
    import yaml

    z = zipfile.ZipFile(Path(args.zip).expanduser())
    name = next(n for n in z.namelist() if n.endswith("train.yaml"))
    base = name.rsplit("/", 1)[0]
    entries = yaml.safe_load(z.read(name))
    rng = random.Random(0)
    crops, labels, groups = [], [], []
    sequences: dict[str, int] = {}
    for k, e in enumerate(entries):
        boxes = []
        for b in e["boxes"]:
            s = state_of(b["label"])
            w, h = b["x_max"] - b["x_min"], b["y_max"] - b["y_min"]
            if s and not b["occluded"] and h >= args.min_height and h >= UPRIGHT * w:
                boxes.append((s, b))
        if not boxes:
            continue
        path = e["path"][2:] if e["path"].startswith("./") else e["path"]
        sequence = path.split("/")[-2]
        group = sequences.setdefault(sequence, len(sequences))
        with Image.open(io.BytesIO(z.read(f"{base}/{path}"))) as image:
            image = image.convert("RGB")
            for s, b in boxes:
                w, h = b["x_max"] - b["x_min"], b["y_max"] - b["y_min"]
                for _ in range(1 if s in ("red", "green") else 3):
                    f = rng.uniform(0.85, 1.2)
                    cx = (b["x_min"] + b["x_max"]) / 2 + rng.uniform(-0.1, 0.1) * w
                    cy = (b["y_min"] + b["y_max"]) / 2 + rng.uniform(-0.1, 0.1) * h
                    box = (cx - w * f / 2, cy - h * f / 2, cx + w * f / 2, cy + h * f / 2)
                    crop = make_input(image, box).resize((RAW, RAW), Image.BILINEAR)
                    crops.append(np.asarray(crop, dtype=np.uint8))
                    labels.append(STATES.index(s))
                    groups.append(group)
        if k % 500 == 0:
            print(k, len(entries), len(crops), flush=True)
    np.savez_compressed(args.out, crops=np.stack(crops), labels=np.array(labels), groups=np.array(groups))
    counts = {s: int((np.array(labels) == i).sum()) for i, s in enumerate(STATES)}
    print(f"{len(crops)} crops from {len(sequences)} sequences -> {args.out}: {counts}")


def train(args) -> None:
    data = np.load(args.crops)
    labels, groups = data["labels"], data["groups"]
    # Hold out whole recording sequences until about 10% of the crops are held out.
    rng = np.random.default_rng(0)
    held, n = set(), 0
    for g in rng.permutation(np.unique(groups)):
        if n >= 0.1 * len(labels):
            break
        held.add(int(g))
        n += int((groups == g).sum())
    is_val = np.array([int(g) in held for g in groups])
    train_crops(data["crops"], labels, is_val, STATES, args.out, epochs=args.epochs, lr=args.lr,
                workers=args.workers, target=args.target, window=(10, 60),
                meta={"trained_on": "Bosch Small Traffic Lights training split, upright lights"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--zip", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--min-height", type=float, default=10)
    p = sub.add_parser("train")
    p.add_argument("--crops", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--target", type=float, default=0.97)
    args = parser.parse_args()
    extract(args) if args.cmd == "extract" else train(args)


if __name__ == "__main__":
    main()
