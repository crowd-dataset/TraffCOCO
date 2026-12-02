"""
Training loop shared by the crop classifiers (tools/train_light_state.py,
tools/train_two_wheeler.py; models/crop_classifier.py loads the result).

Fine-tunes an ImageNet ResNet-18 on stored crops with a class-balanced
sampler. Each training crop is first shrunk to the size the object may have
in a dashcam frame (``window``, in pixels of the object) and blown up again,
so the model also sees blurred far objects; it may be mirrored left-right and
its brightness changed, never its colour. The held-out crops pick the epoch
(best mean recall over classes) and the confidence threshold: the lowest
probability at which held-out predictions are at least ``target`` precise.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from annotation_pipeline.models.crop_classifier import build_model  # noqa: E402
from annotation_pipeline.models.signal_type.signal_type_classifier import CONTEXT, SIZE  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def pick_threshold(probs: np.ndarray, truth: np.ndarray, target: float) -> float:
    """Lowest confidence at which held-out predictions are at least ``target`` precise."""

    conf, pred = probs.max(1), probs.argmax(1)
    for t in np.arange(0.5, 1.0, 0.01):
        keep = conf >= t
        if keep.sum() and (pred[keep] == truth[keep]).mean() >= target:
            return float(round(t, 2))
    return 0.99


def train_crops(
    crops: np.ndarray,
    labels: np.ndarray,
    is_val: np.ndarray,
    classes: tuple[str, ...],
    out: str | Path,
    *,
    epochs: int = 12,
    lr: float = 3e-4,
    workers: int = 4,
    target: float = 0.97,
    window: tuple[float, float] = (10, 60),
    meta: dict | None = None,
) -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

    class Crops(Dataset):
        def __init__(self, idx, augment):
            self.idx, self.augment = idx, augment

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, j):
            img = Image.fromarray(crops[self.idx[j]])
            if self.augment:
                if random.random() < 0.8:
                    side = round(random.uniform(*window) * (1 + 2 * CONTEXT))
                    img = img.resize((side, side), Image.BILINEAR)
                if random.random() < 0.5:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
            img = img.resize((SIZE, SIZE), Image.BILINEAR)
            x = np.asarray(img, dtype=np.float32) / 255.0
            if self.augment:
                x = np.clip(x * random.uniform(0.6, 1.4) + random.uniform(-0.1, 0.1), 0, 1)
            x = (x - MEAN) / STD
            return torch.from_numpy(x.transpose(2, 0, 1).copy()), int(labels[self.idx[j]])

    tr_idx, va_idx = np.where(~is_val)[0], np.where(is_val)[0]
    class_count = np.maximum(1, np.bincount(labels[tr_idx], minlength=len(classes))).astype(float)
    weights = 1.0 / class_count[labels[tr_idx]]
    sampler = WeightedRandomSampler(torch.tensor(weights), num_samples=len(tr_idx), replacement=True)
    train_dl = DataLoader(Crops(tr_idx, True), batch_size=128, sampler=sampler, num_workers=workers)
    val_dl = DataLoader(Crops(va_idx, False), batch_size=256, num_workers=workers)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(len(classes), pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    truth = labels[va_idx]
    best, best_state, best_probs = -1.0, None, None
    for epoch in range(epochs):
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
                           for i in range(len(classes))])
        score = float(np.nanmean(recall))
        print(f"epoch {epoch + 1}: mean recall {score:.3f} per class {dict(zip(classes, recall.round(3)))}",
              flush=True)
        if score > best:
            best, best_probs = score, probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    threshold = pick_threshold(best_probs, truth, target)
    conf = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(truth, best_probs.argmax(1)):
        conf[t, p] += 1
    torch.save({
        "model": best_state, "classes": list(classes), "size": SIZE, "mean": MEAN.tolist(), "std": STD.tolist(),
        "threshold": threshold, "held_out_mean_recall": best, "held_out_confusion": conf.tolist(),
        "arch": "resnet18", **(meta or {}),
    }, out)
    print(f"best held-out mean recall {best:.3f}, threshold {threshold} -> {out}")
    print("held-out confusion (rows truth, columns predicted, order", classes, "):", conf.tolist())
