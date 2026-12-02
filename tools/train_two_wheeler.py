"""
Train the two-wheeler classifier (motorcycle / scooter) on FGVD.

  python tools/train_two_wheeler.py extract --fgvd ~/datasets/idd/IDD_FGVD --out two_wheeler_crops.npz
  python tools/train_two_wheeler.py train --crops two_wheeler_crops.npz \
      --out annotation_pipeline/models/two_wheeler/two_wheeler.pt

``extract`` cuts every motorcycle and scooter of the FGVD *training* split
(for training) and *validation* split (to pick the epoch and the confidence
threshold), with the box moved and resized a little as a detector box would
be. The FGVD test split is never used here; the pipeline is scored on it
(evaluation/fgvd/vehicle_type.py).
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from annotation_pipeline.models.signal_type.signal_type_classifier import make_input  # noqa: E402
from annotation_pipeline.models.two_wheeler.two_wheeler_classifier import TYPES  # noqa: E402
from crop_training import train_crops  # noqa: E402

RAW = 128  # stored crop size; training shrinks and resizes to SIZE


def boxes_of(xml: str) -> list[tuple[str, list[float]]]:
    out = []
    for obj in re.findall(r"<object>(.*?)</object>", xml, re.S):
        kind = re.search(r"<name>([^<]+)</name>", obj).group(1).strip().split("_")[0]
        if kind in TYPES:
            v = [float(re.search(rf"<{k}>([^<]+)</{k}>", obj).group(1)) for k in ("xmin", "ymin", "xmax", "ymax")]
            out.append((kind, v))
    return out


def extract(args) -> None:
    root = Path(args.fgvd).expanduser()
    rng = random.Random(0)
    crops, labels, val = [], [], []
    for split in ("train", "val"):
        files = sorted((root / split / "annos").glob("*.xml"))
        for k, path in enumerate(files):
            boxes = [(kind, b) for kind, b in boxes_of(path.read_text())
                     if min(b[2] - b[0], b[3] - b[1]) >= args.min_side]
            if not boxes:
                continue
            with Image.open(root / split / "images" / f"{path.stem}.jpg") as image:
                image = image.convert("RGB")
                for kind, (x1, y1, x2, y2) in boxes:
                    w, h = x2 - x1, y2 - y1
                    f = rng.uniform(0.9, 1.15)
                    cx = (x1 + x2) / 2 + rng.uniform(-0.08, 0.08) * w
                    cy = (y1 + y2) / 2 + rng.uniform(-0.08, 0.08) * h
                    box = (cx - w * f / 2, cy - h * f / 2, cx + w * f / 2, cy + h * f / 2)
                    crops.append(np.asarray(make_input(image, box).resize((RAW, RAW), Image.BILINEAR), dtype=np.uint8))
                    labels.append(TYPES.index(kind))
                    val.append(split == "val")
            if k % 500 == 0:
                print(split, k, len(files), len(crops), flush=True)
    np.savez_compressed(args.out, crops=np.stack(crops), labels=np.array(labels), val=np.array(val))
    counts = {t: int((np.array(labels) == i).sum()) for i, t in enumerate(TYPES)}
    print(f"{len(crops)} crops ({int(np.sum(val))} validation) -> {args.out}: {counts}")


def train(args) -> None:
    data = np.load(args.crops)
    train_crops(data["crops"], data["labels"], data["val"].astype(bool), TYPES, args.out, epochs=args.epochs,
                lr=args.lr, workers=args.workers, target=args.target, window=(24, 200),
                meta={"trained_on": "FGVD training split (validation split held out), motorcycles and scooters"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--fgvd", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--min-side", type=float, default=12)
    p = sub.add_parser("train")
    p.add_argument("--crops", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--target", type=float, default=0.95)
    args = parser.parse_args()
    extract(args) if args.cmd == "extract" else train(args)


if __name__ == "__main__":
    main()
