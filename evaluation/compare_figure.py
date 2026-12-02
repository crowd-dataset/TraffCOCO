"""
Side-by-side qualitative figure: the pipeline's boxes and a baseline's boxes
on the same frames, each coloured by its verdict against the human labels
(evaluation/vistas/score_groups.py rules): matched (green), false (red), and
labelled objects the method missed (yellow, thin).

  python evaluation/compare_figure.py GT IMAGES OURS.json BASE.json@T --out fig.jpg
         [--frames a b ...] [--pick 3] [--min-side 24] [--groups a,b] [--signals-as-lights]

--pick N chooses the N frames (with at least 8 labelled objects) where the
pipeline's F1 is furthest ahead of the baseline, and the frame where it is
furthest behind, as a failure case; with --random it chooses the N frames
at random (seed 0) instead of by gap, and still adds the failure case;
--frames names them instead; --pool limits the choice to the frames listed
in a file (e.g. evaluation/vistas/heldout_frames.txt).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent / "vistas"))
from score_groups import match_frame  # noqa: E402

COLOUR = {"tp": (40, 200, 70), "fp": (235, 40, 40), "fn": (255, 210, 0)}
PANEL_W = 960
FRAME_W = 1920  # evaluation frames are at most this wide (as gt.json)


def load(spec: str, signals_as_lights: bool) -> dict:
    path, _, t = spec.partition("@")
    pred = json.loads(Path(path).read_text())
    pred = {k: [b for b in v if b.get("score", 1) >= float(t or 0)] for k, v in pred.items()}
    if signals_as_lights:
        pred = {k: [dict(b, group="traffic_light") if b["group"] == "ped_bike_signal" else b for b in v]
                for k, v in pred.items()}
    return pred


def verdicts(gt_frame, preds, a):
    only = set(a.groups.split(",")) if a.groups else None
    pv, real, gv = match_frame(gt_frame["boxes"], preds, a.min_side, only)
    boxes = [(p["bbox"], v) for p, v in zip(preds, pv) if v]
    boxes += [(g["bbox"], "fn") for g, v in zip(real, gv) if v == "fn"]
    return boxes


def f1(boxes) -> float:
    tp = sum(v == "tp" for _, v in boxes)
    fp = sum(v == "fp" for _, v in boxes)
    fn = sum(v == "fn" for _, v in boxes)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def panel(image: Image.Image, boxes, title: str) -> Image.Image:
    s = PANEL_W / image.width
    out = image.resize((PANEL_W, round(image.height * s)), Image.LANCZOS)
    draw = ImageDraw.Draw(out)
    for kind in ("fn", "fp", "tp"):
        for b, v in boxes:
            if v == kind:
                draw.rectangle([c * s for c in b], outline=COLOUR[v], width=2 if v == "fn" else 3)
    counts = {k: sum(v == k for _, v in boxes) for k in COLOUR}
    label = f"{title}  matched {counts['tp']}  false {counts['fp']}  missed {counts['fn']}"
    draw.rectangle([0, 0, PANEL_W, 30], fill=(0, 0, 0))
    draw.text((8, 5), label, fill=(255, 255, 255), font=font(18))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gt")
    ap.add_argument("images", type=Path)
    ap.add_argument("ours")
    ap.add_argument("base")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", nargs="*")
    ap.add_argument("--pick", type=int, default=3)
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--pool", help="file listing the frames to choose from")
    ap.add_argument("--min-side", type=float, default=24)
    ap.add_argument("--groups")
    ap.add_argument("--signals-as-lights", action="store_true")
    ap.add_argument("--names", default="Ours,Baseline")
    a = ap.parse_args()
    gt = json.loads(Path(a.gt).read_text())
    ours, base = load(a.ours, a.signals_as_lights), load(a.base, a.signals_as_lights)
    frames = [f for f in ours if f in gt and f in base]
    if a.pool:
        pool = set(Path(a.pool).read_text().split())
        frames = [f for f in frames if f in pool]
    if a.frames:
        chosen = a.frames
    else:
        gaps = []
        for f in frames:
            vo, vb = verdicts(gt[f], ours[f], a), verdicts(gt[f], base[f], a)
            if sum(v in ("tp", "fn") for _, v in vo) >= 8:
                gaps.append((f1(vo) - f1(vb), f))
        gaps.sort()
        if a.random:
            chosen = random.Random(0).sample([f for _, f in gaps[1:]], a.pick) + [gaps[0][1]]
        else:
            chosen = [f for _, f in gaps[-a.pick:][::-1]] + [gaps[0][1]]
    name_ours, name_base = a.names.split(",")
    rows = []
    for f in chosen:
        path = next(p for p in a.images.iterdir() if p.stem == f)
        image = Image.open(path).convert("RGB")
        if image.width > FRAME_W:
            image = image.resize((FRAME_W, round(image.height * FRAME_W / image.width)), Image.LANCZOS)
        left = panel(image, verdicts(gt[f], ours[f], a), name_ours)
        right = panel(image, verdicts(gt[f], base[f], a), name_base)
        row = Image.new("RGB", (2 * PANEL_W + 8, left.height), (255, 255, 255))
        row.paste(left, (0, 0))
        row.paste(right, (PANEL_W + 8, 0))
        rows.append(row)
        print(f)
    sheet = Image.new("RGB", (rows[0].width, sum(r.height + 8 for r in rows) - 8), (255, 255, 255))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + 8
    sheet.save(a.out, quality=85)
    print(f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
