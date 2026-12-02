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

from annotation_pipeline.models.light_state.light_state_classifier import (  # noqa: E402
    STATES, UPRIGHT, build_model,
)
from annotation_pipeline.models.signal_type.signal_type_classifier import (  # noqa: E402
    CONTEXT, SIZE, make_input,
)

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


def pick_threshold(probs: np.ndarray, truth: np.ndarray, target: float) -> float:
    """Lowest confidence at which held-out predictions are at least ``target`` precise."""

    conf, pred = probs.max(1), probs.argmax(1)
    for t in np.arange(0.5, 1.0, 0.01):
        keep = conf >= t
        if keep.sum() and (pred[keep] == truth[keep]).mean() >= target:
            return float(round(t, 2))
    return 0.99


def train(args) -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

    data = np.load(args.crops)
    crops, labels, groups = data["crops"], data["labels"], data["groups"]
    # Hold out whole sequences until about 10% of the crops are held out.
    rng = np.random.default_rng(0)
    held, n = set(), 0
    for g in rng.permutation(np.unique(groups)):
        if n >= 0.1 * len(labels):
            break
        held.add(int(g))
        n += int((groups == g).sum())
    is_val = np.array([int(g) in held for g in groups])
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
                    window = round(random.uniform(10, 60) * (1 + 2 * CONTEXT))
                    img = img.resize((window, window), Image.BILINEAR)
                if random.random() < 0.5:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)  # left-right only: lamp order is vertical
            img = img.resize((SIZE, SIZE), Image.BILINEAR)
            x = np.asarray(img, dtype=np.float32) / 255.0
            if self.augment:
                x = np.clip(x * random.uniform(0.6, 1.4) + random.uniform(-0.1, 0.1), 0, 1)
            x = (x - mean) / std
            return torch.from_numpy(x.transpose(2, 0, 1).copy()), int(labels[self.idx[j]])

    tr_idx, va_idx = np.where(~is_val)[0], np.where(is_val)[0]
    class_count = np.maximum(1, np.bincount(labels[tr_idx], minlength=len(STATES))).astype(float)
    weights = 1.0 / class_count[labels[tr_idx]]
    sampler = WeightedRandomSampler(torch.tensor(weights), num_samples=len(tr_idx), replacement=True)
    train_dl = DataLoader(Crops(tr_idx, True), batch_size=128, sampler=sampler, num_workers=args.workers)
    val_dl = DataLoader(Crops(va_idx, False), batch_size=256, num_workers=args.workers)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, best_state, best_probs = -1.0, None, None
    truth = labels[va_idx]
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
        probs = []
        with torch.no_grad():
            for x, _ in val_dl:
                probs.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
        probs = np.concatenate(probs)
        pred = probs.argmax(1)
        recall = np.array([(pred[truth == i] == i).mean() if (truth == i).any() else np.nan
                           for i in range(len(STATES))])
        score = float(np.nanmean(recall))
        print(f"epoch {epoch + 1}: mean recall {score:.3f} per state {dict(zip(STATES, recall.round(3)))}",
              flush=True)
        if score > best:
            best, best_probs = score, probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    threshold = pick_threshold(best_probs, truth, args.target)
    conf = np.zeros((len(STATES), len(STATES)), dtype=int)
    for t, p in zip(truth, best_probs.argmax(1)):
        conf[t, p] += 1
    torch.save({
        "model": best_state, "states": list(STATES), "size": SIZE, "mean": mean.tolist(), "std": std.tolist(),
        "threshold": threshold, "held_out_mean_recall": best, "held_out_confusion": conf.tolist(),
        "arch": "resnet18", "trained_on": "Bosch Small Traffic Lights training split, upright lights",
    }, args.out)
    print(f"best held-out mean recall {best:.3f}, threshold {threshold} -> {args.out}")
    print("held-out confusion (rows truth, columns predicted, order", STATES, "):", conf.tolist())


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
