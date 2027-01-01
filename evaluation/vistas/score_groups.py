"""Score group-labelled predictions {frame: [{group, bbox}]} against gt.json; F1 overall and per group.

usage: score_groups.py gt.json pred.json [MIN_SIDE=0] [only_groups_comma]
Ignore regions (vehicle groups, sign backs, ...) excuse a box at least half inside them (COCO crowd rule);
IOU_IGNORE=1 uses the older IoU >= 0.5 test. IOU_THR=0.75 asks a stricter overlap for a match (default 0.5;
the streetlight rule is unchanged). By default a streetlight matches when the prediction covers 80% of the
ground-truth box (Vistas boxes the lamp head only); STREETLIGHT_IOU=1 turns that rule off, so streetlights
are matched by IoU like every other group (gold labels box the whole streetlight). PER_FRAME=out.json also writes
{frame: [TP, FP, FN]} (for bootstrap intervals, evaluation/bootstrap_ci.py).
``match_frame`` gives the verdict of every box of one frame (evaluation/compare_figure.py).
"""

import json
import os
import sys
from collections import Counter

IOU_IGNORE = os.environ.get("IOU_IGNORE") == "1"
IOU_THR = float(os.environ.get("IOU_THR", "0.5"))
STREETLIGHT_IOU = os.environ.get("STREETLIGHT_IOU") == "1"


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def ioa(p, g):
    """Share of the prediction inside an ignore region (COCO crowd rule)."""
    return cover(g, p)


def cover(p, g):
    iw = max(0, min(p[2], g[2]) - max(p[0], g[0]))
    ih = max(0, min(p[3], g[3]) - max(p[1], g[1]))
    return iw * ih / ((g[2] - g[0]) * (g[3] - g[1]) + 1e-9)


def m(p, g):
    if g["group"] == "streetlight" and not STREETLIGHT_IOU:
        b = g["bbox"]
        return 1.0 if cover(p, b) >= 0.8 and (p[2] - p[0]) <= 12 * (b[2] - b[0]) + 20 else 0
    return iou(p, g["bbox"])


def match_frame(gt_boxes, preds, ms=0.0, only=None, iou_thr=None, pairs=None):
    """Verdicts for one frame: (one per prediction, one per real ground-truth box).

    A prediction is "tp", "fp" or None (not counted: another group, too small,
    in an ignore region, or matched to a too-small object); a ground-truth box
    is "tp", "fn" or None (too small or another group). ``iou_thr`` is the
    overlap a match needs (default IOU_THR, 0.5). If ``pairs`` is a list,
    (prediction index, ground-truth index) of every "tp" is appended to it.
    """
    thr = IOU_THR if iou_thr is None else iou_thr

    def small(b):
        return min(b[2] - b[0], b[3] - b[1]) < ms

    G = [b for b in gt_boxes if (only is None or b["group"] in only or b["group"] == "ignore")]
    real = [b for b in G if b["group"] != "ignore"]
    ign = [b for b in G if b["group"] == "ignore"]
    used = set()
    pred_verdicts = []
    for p in preds:
        if only and p["group"] not in only:
            pred_verdicts.append(None)
            continue
        best, bi = 0, None
        for j, g in enumerate(real):
            if j in used or g["group"] != p["group"]:
                continue
            v = m(p["bbox"], g)
            if v > best:
                best, bi = v, j
        if best >= thr:
            used.add(bi)
            # a match to an out-of-range object is ignored (COCO area range)
            pred_verdicts.append(None if small(real[bi]["bbox"]) else "tp")
            if pairs is not None and pred_verdicts[-1]:
                pairs.append((len(pred_verdicts) - 1, bi))
        elif small(p["bbox"]):
            pred_verdicts.append(None)
        elif any((iou(p["bbox"], g["bbox"]) if IOU_IGNORE else ioa(p["bbox"], g["bbox"])) >= 0.5 for g in ign):
            pred_verdicts.append(None)
        else:
            pred_verdicts.append("fp")
    gt_verdicts = [None if small(g["bbox"]) else ("tp" if j in used else "fn") for j, g in enumerate(real)]
    return pred_verdicts, real, gt_verdicts


def f(t, fp, fn):
    p = t / (t + fp) if t + fp else 0
    r = t / (t + fn) if t + fn else 0
    return p, r, 2 * p * r / (p + r) if p + r else 0


def main():
    gt, pr = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
    ms = float(sys.argv[3]) if len(sys.argv) > 3 else 0
    only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
    TP, FP, FN = Counter(), Counter(), Counter()
    per_frame = {}
    for fr, P in pr.items():
        pv, real, gv = match_frame(gt[fr]["boxes"], P, ms, only)
        counts = [0, 0, 0]
        for p, v in zip(P, pv):
            if v == "tp":
                TP[p["group"]] += 1
                counts[0] += 1
            elif v == "fp":
                FP[p["group"]] += 1
                counts[1] += 1
        for g, v in zip(real, gv):
            if v == "fn":
                FN[g["group"]] += 1
                counts[2] += 1
        per_frame[fr] = counts
    if os.environ.get("PER_FRAME"):
        json.dump(per_frame, open(os.environ["PER_FRAME"], "w"))

    t, fp, fn = sum(TP.values()), sum(FP.values()), sum(FN.values())
    p, r, f1 = f(t, fp, fn)
    iou_note = (f" iou {IOU_THR:g}" if IOU_THR != 0.5 else "") + (" streetlight-iou" if STREETLIGHT_IOU else "")
    print(f"{len(pr)} imgs min_side {ms}{iou_note}: P {p:.1%} R {r:.1%} F1 {f1:.3f}  (TP {t} FP {fp} FN {fn})")
    print(
        "  "
        + "  ".join(
            f"{k} {f(TP[k], FP[k], FN[k])[0]:.0%}/{f(TP[k], FP[k], FN[k])[1]:.0%}"
            for k, _ in (TP + FN).most_common(12)
        )
    )


if __name__ == "__main__":
    main()
