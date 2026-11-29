"""Score group-labelled predictions {frame: [{group, bbox}]} against gt.json; F1 overall and per group.

usage: score_groups.py gt.json pred.json [MIN_SIDE=0] [only_groups_comma]
Ignore regions (vehicle groups, sign backs, ...) excuse a box at least half inside them (COCO crowd rule);
IOU_IGNORE=1 uses the older IoU >= 0.5 test.
"""

import json
import os
import sys
from collections import Counter

gt, pr = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
ms = float(sys.argv[3]) if len(sys.argv) > 3 else 0
only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


IOU_IGNORE = os.environ.get("IOU_IGNORE") == "1"


def ioa(p, g):
    """Share of the prediction inside an ignore region (COCO crowd rule)."""
    return cover(g, p)


def cover(p, g):
    iw = max(0, min(p[2], g[2]) - max(p[0], g[0]))
    ih = max(0, min(p[3], g[3]) - max(p[1], g[1]))
    return iw * ih / ((g[2] - g[0]) * (g[3] - g[1]) + 1e-9)


def m(p, g):
    if g["group"] == "streetlight":
        b = g["bbox"]
        return 1.0 if cover(p, b) >= 0.8 and (p[2] - p[0]) <= 12 * (b[2] - b[0]) + 20 else 0
    return iou(p, g["bbox"])


def small(b):
    return min(b[2] - b[0], b[3] - b[1]) < ms


TP, FP, FN = Counter(), Counter(), Counter()
for fr, P in pr.items():
    G = [b for b in gt[fr]["boxes"] if (only is None or b["group"] in only or b["group"] == "ignore")]
    real = [b for b in G if b["group"] != "ignore"]
    ign = [b for b in G if b["group"] == "ignore"]
    used = set()
    for p in P:
        if only and p["group"] not in only:
            continue
        best, bi = 0, None
        for j, g in enumerate(real):
            if j in used or g["group"] != p["group"]:
                continue
            v = m(p["bbox"], g)
            if v > best:
                best, bi = v, j
        if best >= 0.5:
            used.add(bi)
            if not small(real[bi]["bbox"]):
                TP[p["group"]] += 1  # a match to an out-of-range object is ignored (COCO area range)
        elif small(p["bbox"]):
            continue
        elif not any((iou(p["bbox"], g["bbox"]) if IOU_IGNORE else ioa(p["bbox"], g["bbox"])) >= 0.5 for g in ign):
            FP[p["group"]] += 1
    for j, g in enumerate(real):
        if j not in used and not small(g["bbox"]):
            FN[g["group"]] += 1


def f(t, fp, fn):
    p = t / (t + fp) if t + fp else 0
    r = t / (t + fn) if t + fn else 0
    return p, r, 2 * p * r / (p + r) if p + r else 0


t, fp, fn = sum(TP.values()), sum(FP.values()), sum(FN.values())
p, r, f1 = f(t, fp, fn)
print(f"{len(pr)} imgs min_side {ms}: P {p:.1%} R {r:.1%} F1 {f1:.3f}  (TP {t} FP {fp} FN {fn})")
print(
    "  "
    + "  ".join(
        f"{k} {f(TP[k], FP[k], FN[k])[0]:.0%}/{f(TP[k], FP[k], FN[k])[1]:.0%}" for k, _ in (TP + FN).most_common(12)
    )
)
