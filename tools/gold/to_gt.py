"""
Convert a gold file (plan handbook section 9) to the scorer's ground truth.

  python tools/gold/to_gt.py dataset/gold/gold_pilot_v1.json gt.json [--all-groups] [--frames list.txt]

Writes {frame: {width, height, boxes: [{group, name, bbox}]}}, the format of
evaluation/vistas/score_groups.py and evaluation/bootstrap_ci.py, so a run is
scored on gold frames exactly as on Vistas or IDD.

* An item whose ``final`` is right or group becomes a box, at ``bbox_final``
  (or the proposed box when it was not fixed). Right keeps the proposed fine
  class; group takes the class from the ``subtype``/``which`` attribute or
  falls back to the kind's default group.
* A wrong item that still marks a real object becomes a box: the annotator
  set ``kind`` to another kind (a rider proposed as a pedestrian), or set
  ``kind`` and drew ``bbox_final`` (a box that covered too little of the
  object). It is left out when an item of that kind already boxes the object
  (IoU 0.5 or more).
* An unsure item becomes an ignore region, as do the file's ``ignore`` entries
  and every item marked as the back of a sign (``attributes.back``; decision of
  2026-12-05: a sign back is an ignore region, as in Mapillary Vistas).
* Planted items are never boxes. Objects added by annotators count like
  pooled ones (their ``final`` decides), but an object that two annotators
  both added, or that a pooled item already boxes, becomes one box.
* Kinds or subtypes with no scoring group (bollards, posts, guardrails, other
  markings) are left out unless ``--all-groups``, which keeps them under the
  kind's name.
* A frame that an annotator skipped (``skipped``, for example a frame showing
  a crash) is left out whole.
* Items with text attributes outside traffic signs, or anything about number
  plates, are counted as a warning: the guideline records text only on traffic
  signs.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_pool import KINDS, clean_attributes, group_of, iou  # noqa: E402

KEEP = ("right", "group")
DUP_IOU = 0.5


def _slug(kind: str) -> str:
    return kind.replace(", ", "_").replace(" or ", "_").replace(" ", "_").replace("-", "_")


def _which(it: dict) -> str | None:
    a = it.get("attributes") or {}
    return a.get("subtype") or a.get("which")


def text_outside_signs(gold: dict) -> list[int]:
    """Ids of items whose attributes hold text outside traffic signs, or anything about number plates."""
    bad = []
    for it in gold["items"]:
        attrs = it.get("attributes") or {}
        if clean_attributes(it.get("kind") or it.get("proposed_kind"), attrs) != attrs:
            bad.append(it["id"])
    return bad


def convert(gold: dict, all_groups: bool = False, frames: set[str] | None = None) -> tuple[dict, Counter]:
    stats: Counter = Counter()
    out = {}
    for f in gold["frames"]:
        if frames is not None and f["frame"] not in frames:
            continue
        if f.get("skipped"):
            stats["frames skipped by an annotator, left out"] += 1
            continue
        out[f["frame"]] = {"width": f.get("width"), "height": f.get("height"), "boxes": []}
    bad = text_outside_signs(gold)
    if bad:
        stats["warning: text outside traffic signs"] += len(bad)

    def add(it, kind, cls):
        group = group_of(kind, cls, _which(it))
        if group is None and all_groups:
            group = _slug(kind)
        if group is None:
            stats["no scoring group"] += 1
            return
        box = it.get("bbox_final") or it["bbox"]
        out[it["frame"]]["boxes"].append({"group": group, "name": cls or _which(it) or _slug(kind),
                                          "bbox": [float(v) for v in box], "item": it["id"]})
        stats["box"] += 1

    later = []  # added and relabelled objects: kept only if not already boxed
    for it in gold["items"]:
        if it["frame"] not in out:
            continue
        final = it.get("final")
        if it.get("planted"):
            stats["planted, left out"] += 1
            continue
        if (it.get("attributes") or {}).get("back"):
            box = it.get("bbox_final") or it["bbox"]
            out[it["frame"]]["boxes"].append({"group": "ignore", "name": "traffic sign (back)",
                                              "bbox": [float(v) for v in box]})
            stats["ignore (sign back)"] += 1
            continue
        kind = it.get("kind") or it.get("proposed_kind")
        if kind not in KINDS:
            stats[f"no kind ({final})"] += 1
            continue
        if final in KEEP and it.get("added_by"):
            later.append((it, kind, "added"))
        elif final in KEEP:
            add(it, kind, it.get("proposed_class") if final == "right" and kind == it.get("proposed_kind") else None)
        elif final == "unsure":
            box = it.get("bbox_final") or it["bbox"]
            out[it["frame"]]["boxes"].append({"group": "ignore", "name": kind, "bbox": [float(v) for v in box]})
            stats["ignore (unsure)"] += 1
        elif final == "wrong" and it.get("kind") in KINDS and (
            it["kind"] != it.get("proposed_kind") or it.get("bbox_final")
        ):
            later.append((it, it["kind"], "relabelled"))
        else:
            stats[f"left out ({final})"] += 1
    for it, kind, why in later:
        group = group_of(kind, None, _which(it))
        box = it.get("bbox_final") or it["bbox"]
        if any(b["group"] == group and iou(b["bbox"], box) >= DUP_IOU for b in out[it["frame"]]["boxes"]):
            stats[f"{why}, already boxed"] += 1
            continue
        stats[why] += 1
        add(it, kind, None)
    for r in gold.get("ignore", []):
        if r["frame"] in out:
            out[r["frame"]]["boxes"].append({"group": "ignore", "name": r.get("kind", ""),
                                             "bbox": [float(v) for v in r["bbox"]]})
            stats["ignore (region)"] += 1
    return out, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gold", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--all-groups", action="store_true", help="keep kinds with no scoring group, under the kind")
    ap.add_argument("--frames", type=Path, help="keep only these frames (for example Gold-dev or Gold-test)")
    a = ap.parse_args()
    frames = set(a.frames.read_text().split()) if a.frames else None
    gt, stats = convert(json.loads(a.gold.read_text()), a.all_groups, frames)
    a.out.write_text(json.dumps(gt))
    print(f"{len(gt)} frames;", ", ".join(f"{k} {v}" for k, v in sorted(stats.items())))


if __name__ == "__main__":
    main()
