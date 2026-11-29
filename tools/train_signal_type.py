"""
Train the signal-head type classifier (vehicle / pedestrian / bicycle) on
Mapillary Vistas v2.0 *training* labels.

  python tools/train_signal_type.py extract --vistas ~/datasets/mapillary-vistas --out signal_crops.npz
  python tools/train_signal_type.py train --crops signal_crops.npz \
      --out annotation_pipeline/models/signal_type/signal_type.pt

``extract`` reads training/v2.0/polygons/*.json and the matching training
images and cuts every traffic-light head (at least ``--min-side`` px)
with the box moved and resized a little, as a detector box would be
(vehicle heads once, the rarer pedestrian and bicycle heads three times),
stored at 128 px. ``train`` fine-tunes an
ImageNet ResNet-18 on them with a class-balanced sampler; each crop is
first shrunk to the size of a 10-60 px signal head and blown up again,
so the model also sees the blurry heads of 720p dashcam video. 10% of
the training images are held out to pick the epoch. The Vistas
validation images are never used: the pipeline is scored on them.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from annotation_pipeline.models.signal_type.signal_type_classifier import (  # noqa: E402
    CONTEXT, SIZE, TYPES, build_model, make_input,
)

VISTAS_TYPE = {
    "object--traffic-light--general-upright": "vehicle",
    "object--traffic-light--general-horizontal": "vehicle",
    "object--traffic-light--general-single": "vehicle",
    "object--traffic-light--other": "vehicle",
    "object--traffic-light--pedestrians": "pedestrian",
    "object--traffic-light--cyclists": "bicycle",
}
RAW = 128  # stored crop size; training shrinks and resizes to SIZE


def _bbox(polygon):
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def extract(args) -> None:
    root = Path(args.vistas).expanduser()
    rng = random.Random(0)
    crops, labels, groups = [], [], []
    files = sorted((root / "training/v2.0/polygons").glob("*.json"))
    for k, path in enumerate(files):
        objects = [
            o for o in json.loads(path.read_text()).get("objects", [])
            if o.get("label") in VISTAS_TYPE
        ]
        if not objects:
            continue
        image_path = root / "training/images" / f"{path.stem}.jpg"
        if not image_path.exists():
            continue
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            for o in objects:
                x1, y1, x2, y2 = _bbox(o["polygon"])
                w, h = x2 - x1, y2 - y1
                if min(w, h) < args.min_side:
                    continue
                # Vehicle heads are most of them: one cut each; rarer types three.
                for _ in range(1 if VISTAS_TYPE[o["label"]] == "vehicle" else 3):
                    s = rng.uniform(0.85, 1.2)
                    dx, dy = rng.uniform(-0.1, 0.1) * w, rng.uniform(-0.1, 0.1) * h
                    cx, cy = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
                    box = (cx - w * s / 2, cy - h * s / 2, cx + w * s / 2, cy + h * s / 2)
                    crop = make_input(image, box).resize((RAW, RAW), Image.BILINEAR)
                    crops.append(np.asarray(crop, dtype=np.uint8))
                    labels.append(TYPES.index(VISTAS_TYPE[o["label"]]))
                    groups.append(k)
        if k % 1000 == 0:
            print(k, len(files), len(crops), flush=True)
    np.savez_compressed(args.out, crops=np.stack(crops), labels=np.array(labels), groups=np.array(groups))
    counts = {t: int((np.array(labels) == i).sum()) for i, t in enumerate(TYPES)}
    print(f"{len(crops)} crops -> {args.out}: {counts}")


def train(args) -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

    data = np.load(args.crops)
    crops, labels, groups = data["crops"], data["labels"], data["groups"]
    rng = np.random.default_rng(0)
    uniq = np.unique(groups)
    held = set(rng.choice(uniq, size=max(1, len(uniq) // 10), replace=False).tolist())
    is_val = np.array([g in held for g in groups])
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    class Crops(Dataset):
        def __init__(self, idx, augment):
            self.idx, self.augment = idx, augment

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, j):
            img = Image.fromarray(crops[self.idx[j]])
            if self.augment:
                if random.random() < 0.8:
                    # As if the head were 10-60 px long in the frame: the crop
                    # window is that times (1 + 2 * CONTEXT) pixels wide.
                    window = round(random.uniform(10, 60) * (1 + 2 * CONTEXT))
                    img = img.resize((window, window), Image.BILINEAR)
                if random.random() < 0.5:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
            img = img.resize((SIZE, SIZE), Image.BILINEAR)
            x = np.asarray(img, dtype=np.float32) / 255.0
            if self.augment:
                x = np.clip(x * random.uniform(0.7, 1.3) + random.uniform(-0.1, 0.1), 0, 1)
            x = (x - mean) / std
            return torch.from_numpy(x.transpose(2, 0, 1).copy()), int(labels[self.idx[j]])

    tr_idx, va_idx = np.where(~is_val)[0], np.where(is_val)[0]
    class_count = np.bincount(labels[tr_idx], minlength=len(TYPES)).astype(float)
    weights = 1.0 / class_count[labels[tr_idx]]
    sampler = WeightedRandomSampler(torch.tensor(weights), num_samples=len(tr_idx), replacement=True)
    train_dl = DataLoader(Crops(tr_idx, True), batch_size=128, sampler=sampler, num_workers=args.workers)
    val_dl = DataLoader(Crops(va_idx, False), batch_size=256, num_workers=args.workers)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, best_state = -1.0, None
    for epoch in range(args.epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = torch.nn.functional.cross_entropy(model(x), y, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        conf = np.zeros((len(TYPES), len(TYPES)), dtype=int)
        with torch.no_grad():
            for x, y in val_dl:
                pred = model(x.to(device)).argmax(1).cpu().numpy()
                for t, p in zip(y.numpy(), pred):
                    conf[t, p] += 1
        recall = conf.diagonal() / np.maximum(1, conf.sum(1))
        score = float(recall.mean())
        print(f"epoch {epoch + 1}: mean recall {score:.3f} per type {dict(zip(TYPES, recall.round(3)))}", flush=True)
        if score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_conf = conf.tolist()
    torch.save({
        "model": best_state, "types": list(TYPES), "size": SIZE, "mean": mean.tolist(), "std": std.tolist(),
        "held_out_mean_recall": best, "held_out_confusion": best_conf, "arch": "resnet18",
        "trained_on": "Mapillary Vistas v2.0 training split, traffic-light heads",
    }, args.out)
    print(f"best held-out mean recall {best:.3f} -> {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--vistas", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--min-side", type=float, default=6)
    p = sub.add_parser("train")
    p.add_argument("--crops", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    extract(args) if args.cmd == "extract" else train(args)


if __name__ == "__main__":
    main()
