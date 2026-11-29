"""Sample Vistas v2 validation images, resize to video-frame size and write the ground-truth boxes.

usage: prepare.py VISTAS_ROOT OUT_DIR [N=200] [MAX_W=1920]
"""

import json
import os
import random
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from groups import vistas_group  # noqa: E402

root, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 200
max_w = int(sys.argv[4]) if len(sys.argv) > 4 else 1920
cfg = json.load(open(f"{root}/config_v2.0.json"))
labels = [lab["name"] for lab in cfg["labels"]]
inst_dir = f"{root}/validation/v2.0/instances"
ids = sorted(f[:-4] for f in os.listdir(f"{root}/validation/images"))
random.seed(2026)
ids = random.sample(ids, n)
os.makedirs(f"{out}/frames", exist_ok=True)
gt, unmapped = {}, set()
for i in ids:
    im = Image.open(f"{root}/validation/images/{i}.jpg").convert("RGB")
    s = min(1.0, max_w / im.width)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    im.save(f"{out}/frames/{i}.png")
    ins = np.array(Image.open(f"{inst_dir}/{i}.png")).astype(np.int64)
    boxes = []
    for v in np.unique(ins):
        name = labels[v // 256]
        g = vistas_group(name)
        if g is None:
            unmapped.add(name)
            continue
        ys, xs = np.nonzero(ins == v)
        boxes.append(
            dict(group=g, name=name, bbox=[xs.min() * s, ys.min() * s, (xs.max() + 1) * s, (ys.max() + 1) * s])
        )
    gt[i] = dict(width=im.width, height=im.height, boxes=boxes)
json.dump(gt, open(f"{out}/gt.json", "w"))
print(len(gt), "images;", sum(len(v["boxes"]) for v in gt.values()), "boxes")
print("Vistas labels not scored:", sorted(unmapped))
