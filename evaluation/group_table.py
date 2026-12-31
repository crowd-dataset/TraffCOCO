"""Per-group precision, recall and F1 of several prediction files side by side (the supplement's per-group tables).

  python evaluation/group_table.py GT.json NAME=PRED.json[@THRESHOLD] ... [--min-side 24] [--frames LIST.txt]
                                   [--groups g1,g2] [--signals-as-lights] [--min-objects 20]

Each prediction file is in the scorer's group format; ``@THRESHOLD`` keeps boxes with a score at least that high
(a baseline at its best overall threshold). Matching is ``evaluation/vistas/score_groups.py``'s, as for every
reported number; ``--frames`` keeps the listed frames; ``--signals-as-lights`` counts pedestrian and bicycle signals
as traffic lights (IDD). Prints one row per group with the number of ground-truth objects and, per file, P and R in
per cent and F1; groups with fewer than ``--min-objects`` objects are left out, as in the paper.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "vistas"))
from score_groups import match_frame  # noqa: E402


def counts(gt: dict, pred: dict, min_side: float, only: set | None) -> tuple[Counter, Counter, Counter]:
    tp, fp, fn = Counter(), Counter(), Counter()
    for frame, boxes in pred.items():
        pv, real, gv = match_frame(gt[frame]["boxes"], boxes, min_side, only)
        for box, verdict in zip(boxes, pv):
            if verdict == "tp":
                tp[box["group"]] += 1
            elif verdict == "fp":
                fp[box["group"]] += 1
        for box, verdict in zip(real, gv):
            if verdict == "fn":
                fn[box["group"]] += 1
    return tp, fp, fn


def load(spec: str, frames: set | None, lights: bool) -> tuple[str, dict]:
    name, _, rest = spec.partition("=")
    path, _, threshold = rest.partition("@")
    pred = json.load(open(path))
    t = float(threshold) if threshold else None
    out = {}
    for frame, boxes in pred.items():
        if frames is not None and frame not in frames:
            continue
        kept = [b for b in boxes if t is None or b.get("score", 1) >= t]
        if lights:
            kept = [dict(b, group="traffic_light") if b["group"] == "ped_bike_signal" else b for b in kept]
        out[frame] = kept
    return name, out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("gt")
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--min-side", type=float, default=24)
    ap.add_argument("--frames")
    ap.add_argument("--groups")
    ap.add_argument("--signals-as-lights", action="store_true")
    ap.add_argument("--min-objects", type=int, default=20)
    a = ap.parse_args(argv)
    gt = json.load(open(a.gt))
    if a.signals_as_lights:
        gt = {k: dict(v, boxes=[dict(b, group="traffic_light") if b["group"] == "ped_bike_signal" else b
                                for b in v["boxes"]]) for k, v in gt.items()}
    frames = set(open(a.frames).read().split()) if a.frames else None
    only = set(a.groups.split(",")) if a.groups else None
    tables = [(name, counts(gt, pred, a.min_side, only))
              for name, pred in (load(s, frames, a.signals_as_lights) for s in a.preds)]
    objects = Counter()
    tp, _, fn = tables[0][1]
    for g in set(tp) | set(fn):
        objects[g] = tp[g] + fn[g]
    print("group\tobjects\t" + "\t".join(f"{n} P\t{n} R\t{n} F1" for n, _ in tables))
    for g, n in objects.most_common():
        if n < a.min_objects:
            continue
        cells = []
        for _, (t, p, f) in tables:
            prec = t[g] / (t[g] + p[g]) if t[g] + p[g] else 0.0
            rec = t[g] / (t[g] + f[g]) if t[g] + f[g] else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            cells += [f"{100 * prec:.1f}", f"{100 * rec:.1f}", f"{f1:.3f}"]
        print(f"{g}\t{n}\t" + "\t".join(cells))


if __name__ == "__main__":
    main()
