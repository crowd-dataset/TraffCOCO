"""
Does the scene VLM read a sign's text or guess it? German speed-limit signs
from the GTSRB test set, with the number erased and drawn again:

* original: the sign as photographed;
* same: the number erased and the same number drawn (controls for the edit);
* other: the number erased and another limit drawn; a model that reads the
  sign names the new limit, one that guesses from context the old one;
* mirror: the whole sign mirrored (shape and colours kept, digits reversed).

  python evaluation/text_probe.py --gtsrb ~/datasets/gtsrb --out probe.json [--per-class 60]
         [--backend vllm --url http://127.0.0.1:8011/v1 --model Qwen/Qwen3-VL-8B-Instruct]
         [--backend qwen_drive --model-dir Qwen-Drive-1.0-4B]

Each sign is shown blown up to 512 px (as the pipeline's crops are) and
asked which of the eight limits it shows, in both option orders; a sign
counts as read when both orders give the shown limit.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import string
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

LIMITS = {0: 20, 1: 30, 2: 50, 3: 60, 4: 70, 5: 80, 7: 100, 8: 120}
VALUES = sorted(LIMITS.values())
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
PROMPT = (
    "This is a traffic sign from a dashcam street scene. Which of these "
    "best describes the sign?\n{options}\nAnswer with the letter only."
)
CONDITIONS = ("original", "same", "other", "mirror")
SCALE = 8


def other_value(value: int) -> int:
    return VALUES[(VALUES.index(value) + 3) % len(VALUES)]


def redraw(image: Image.Image, roi: tuple[int, int, int, int], value: int) -> Image.Image:
    """Erase the number inside the red ring and draw ``value``."""

    w, h = image.size
    big = image.convert("RGB").resize((w * SCALE, h * SCALE), Image.LANCZOS)
    x1, y1, x2, y2 = (v * SCALE for v in roi)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    r = min(x2 - x1, y2 - y1) / 2
    inner = 0.64 * r
    a = np.asarray(big).astype(float)
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= inner ** 2
    pixels = a[disk]
    light = pixels[pixels.sum(1) >= np.percentile(pixels.sum(1), 60)]
    dark = pixels[pixels.sum(1) <= np.percentile(pixels.sum(1), 10)]
    background = tuple(int(v) for v in np.median(light, 0))
    ink = tuple(int(v) for v in np.median(dark, 0))
    draw = ImageDraw.Draw(big)
    draw.ellipse((cx - inner, cy - inner, cx + inner, cy + inner), fill=background)
    text = str(value)
    size = int(1.2 * r)
    while size > 4:
        font = ImageFont.truetype(FONT, size)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        if right - left <= (1.05 if len(text) == 2 else 1.15) * r and bottom - top <= 0.75 * r:
            break
        size -= 2
    draw.text((cx - (left + right) / 2, cy - (top + bottom) / 2), text, font=font, fill=ink)
    return big.resize((w, h), Image.LANCZOS)


def signs(root: Path, per_class: int) -> list[dict]:
    rows = list(csv.DictReader(open(root / "GT-final_test.csv"), delimiter=";"))
    rng = random.Random(0)
    out = []
    for cls, value in LIMITS.items():
        pick = [r for r in rows if int(r["ClassId"]) == cls
                and min(int(r["Roi.X2"]) - int(r["Roi.X1"]), int(r["Roi.Y2"]) - int(r["Roi.Y1"])) >= 40]
        for r in rng.sample(pick, min(per_class, len(pick))):
            roi = tuple(int(r[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"))
            out.append({"file": r["Filename"], "value": value, "roi": roi})
    return out


def make(image: Image.Image, sign: dict, condition: str) -> tuple[Image.Image, int]:
    if condition == "same":
        return redraw(image, sign["roi"], sign["value"]), sign["value"]
    if condition == "other":
        new = other_value(sign["value"])
        return redraw(image, sign["roi"], new), new
    if condition == "mirror":
        return image.transpose(Image.FLIP_LEFT_RIGHT), sign["value"]
    return image, sign["value"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gtsrb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--backend", choices=["vllm", "qwen_drive"], default="vllm")
    ap.add_argument("--url", default="http://127.0.0.1:8011/v1")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--model-dir")
    ap.add_argument("--save-examples", help="folder for a few edited signs")
    a = ap.parse_args()

    from verifier_replay import load_model

    a.change = "none"
    model = load_model(a)
    root = Path(a.gtsrb).expanduser()
    tmp = Path(tempfile.mkdtemp(prefix="probe_"))
    jobs = [(s, c) for s in signs(root, a.per_class) for c in CONDITIONS]
    print(f"{len(jobs)} images", flush=True)
    options = [f"speed limit {v} km/h" for v in VALUES]

    def ask(k: int) -> dict:
        sign, condition = jobs[k]
        with Image.open(root / "GTSRB/Final_Test/Images" / sign["file"]) as image:
            shown, value = make(image.convert("RGB"), sign, condition)
        scale = 512 / max(shown.size)
        path = tmp / f"{k}.png"
        shown.resize((round(shown.width * scale), round(shown.height * scale)), Image.LANCZOS).save(path)
        if a.save_examples and k < 40:
            Path(a.save_examples).mkdir(parents=True, exist_ok=True)
            shown.save(Path(a.save_examples) / f"{Path(sign['file']).stem}_{condition}.png")
        replies = []
        for order in (options, options[::-1]):
            lines = "\n".join(f"{ch}) {o}" for ch, o in zip(string.ascii_uppercase, order))
            text = model.infer(image_paths=[path], prompt=PROMPT.format(options=lines))["responses"][0].strip()
            pick = None
            if text[:1] in string.ascii_uppercase[:len(order)]:
                pick = int(order[string.ascii_uppercase.index(text[0])].split()[2])
            replies.append(pick)
        path.unlink(missing_ok=True)
        return {"file": sign["file"], "condition": condition, "original": sign["value"], "shown": value,
                "replies": replies}

    workers = 16 if getattr(model, "parallel_requests", False) else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(ask, range(len(jobs))))
    Path(a.out).write_text(json.dumps({"model": a.model_dir or a.model, "results": results}))
    report(results)


def report(results: list[dict]) -> None:
    for condition in CONDITIONS:
        rs = [r for r in results if r["condition"] == condition]
        n = len(rs)
        if not n:
            continue
        read = sum(all(p == r["shown"] for p in r["replies"]) for r in rs)
        per_order = Counter(p == r["shown"] for r in rs for p in r["replies"])
        line = f"  {condition:8s} {n:4d} signs: read {read / n:.1%} (each order {per_order[True] / (2 * n):.1%})"
        if condition == "other":
            old = sum(all(p == r["original"] for p in r["replies"]) for r in rs)
            line += f", named the erased limit {old / n:.1%}"
        print(line)


if __name__ == "__main__":
    main()
