"""
Mask quality on Mapillary Vistas: the IoU between the pipeline's exported
instance mask and the human Vistas mask, for every box that the scorer
matches to a human object.

  python evaluation/vistas/mask_quality.py GT VISTAS ONTOLOGY RUN [RUN ...] [--frames ids.txt]
         [--min-side 24 0] [--workers 4] [--n 2000] [--json out.json] [--pairs pairs.csv]
         [--objects pairs.csv] [--self-check]

GT is the gt.json of evaluation/vistas/prepare.py, VISTAS the Mapillary Vistas
folder (config_v2.0.json and validation/v2.0/instances/<id>.png) and ONTOLOGY
traffic_ontology_v2.json. A RUN is a run folder (its
outputs/COCO_FORMAT/annotations/instances_final.json is read), a COCO export,
or a group-format file {frame: [{group, bbox, segmentation, score?, source?}]};
``FILE@T`` keeps only boxes with score >= T. Masks are read as the export
writes them: uncompressed COCO RLE, {"size": [h, w], "counts": [...]}, runs
down the columns, zeros first.

The pairs are the true positives of evaluation/vistas/score_groups.py (IoU
0.5, its ignore and size rules), for every --min-side. The human mask of a
pair is the Vistas instance behind the matched ground-truth box: gt.json
lists the instances of a Vistas file in the order of their values, and every
box used is checked against its instance. The human mask is brought to the
size of the frame the pipeline saw (at most 1,920 px wide) by area: a frame
pixel belongs to the object when at least half of what it covers in the
original image does.

Printed per size range, for all pairs, per group, per box source and per
range of box IoU: the number of pairs, the mean mask IoU with a 95% bootstrap
interval over images (--n resamples, drawn as evaluation/bootstrap_ci.py
draws them), the median, the shares with a mask IoU of at least 0.5 and 0.75,
the mean box IoU of the same pairs, and "in box": the mean share of the human
mask that lies inside the pipeline's box, which is the most a mask that stays
in its box can reach.

- Streetlight pairs are matched by the lamp-head rule and Vistas masks only
  the lamp head, so they get their own line and are left out of every other.
- A matched box without an exported mask counts as mask IoU 0. A pair whose
  human mask has no pixel left at frame size is left out. Both are counted.
- The box source is read from the export as tools/quality_gate.py reads it:
  "detector: NAME" is a box a detector added, "grounding, detector's box" a
  grounded object that took the box of a matching detector proposal, and
  "grounding" a box of the VLM path alone. Every mask is SAM 2's.
- --objects keeps only the pairs on the human objects listed in the --pairs
  file of an earlier call, so that other masks (SAM 2 prompted by the human
  box, a baseline's own masks) are compared on the same objects.
- --self-check replaces every exported mask by the human mask, resized over
  the whole image and written as the export writes masks. Every mask IoU
  must then be 1; the exit code is 1 otherwise.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from groups import pred_groups, primary_group, vistas_group  # noqa: E402
from score_groups import f, iou, match_frame  # noqa: E402

BOX_IOU_RANGES = ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01))
DETECTOR_BOX = "any detector box"
PAIR_COLUMNS = ("frame", "gt_index", "value", "pred_index", "id", "group", "name", "source", "gt_min_side",
                "box_iou", "mask_iou", "inside_box", "area_pred", "area_human")


def decode_rle(rle: dict) -> np.ndarray:
    """The mask of an uncompressed COCO RLE: runs down the columns, the first run counts zeros."""
    height, width = rle["size"]
    counts = np.asarray(rle["counts"], dtype=np.int64)
    if counts.sum() != height * width:
        raise ValueError(f"RLE of {counts.sum()} pixels for a mask of {height} x {width}")
    values = np.zeros(len(counts), dtype=bool)
    values[1::2] = True
    return np.repeat(values, counts).reshape(width, height).T


def encode_rle(mask: np.ndarray) -> dict:
    """The inverse of decode_rle: the runs the export writes (_coco_uncompressed_rle in main.py)."""
    flat = np.asarray(mask, dtype=bool).T.reshape(-1)
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], edges, [flat.size])))
    if flat.size and flat[0]:
        counts = np.concatenate(([0], counts))
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": [int(c) for c in counts]}


def _spans(a: np.ndarray, src: int, dst: int, first: int, last: int, start: int, dtype) -> np.ndarray:
    """Along axis 0, for an axis of ``src`` rows resized to ``dst`` rows: the sum of ``a`` over the source rows that
    each destination row ``first`` .. ``last - 1`` covers, times ``dst``. ``a`` holds the source rows from ``start``
    on; a source row covered in part counts in part. Whole numbers throughout, so nothing depends on rounding.
    """
    edges = np.arange(first, last + 1, dtype=np.int64) * src - start * dst
    whole, part = np.divmod(edges, dst)
    upto = np.zeros((len(a) + 1,) + a.shape[1:], dtype=dtype)
    np.cumsum(a, axis=0, dtype=dtype, out=upto[1:])
    total = dst * upto[whole].astype(np.int64) + part[:, None] * a[np.minimum(whole, len(a) - 1)]
    return total[1:] - total[:-1]


def shrink(mask: np.ndarray, size: tuple[int, int], part: tuple[int, int, int, int] | None = None):
    """A mask of the original image at the frame's ``size`` (height, width): a frame pixel is set when at least
    half of the area it covers in the original is set.

    ``part`` (top, bottom, left, right) are rows and columns of the original that hold every set pixel. Returns
    the frame-size mask of the frame pixels this part touches, and the frame row and column where it starts.
    """
    (sh, sw), (dh, dw) = mask.shape, size
    top, bottom, left, right = part or (0, sh, 0, sw)
    y0, y1 = top * dh // sh, -(-bottom * dh // sh)
    x0, x1 = left * dw // sw, -(-right * dw // sw)
    r0, r1 = y0 * sh // dh, -(-y1 * sh // dh)
    c0, c1 = x0 * sw // dw, -(-x1 * sw // dw)
    rows = _spans(mask[r0:r1, c0:c1], sh, dh, y0, y1, r0, np.int32)
    area = _spans(rows.T, sw, dw, x0, x1, c0, np.int64).T
    return 2 * area >= sh * sw, y0, x0


def overlap(rle: dict | None, human: np.ndarray, top: int, left: int, box: list[float]):
    """(mask IoU, exported area, human area, share of the human mask inside ``box``) for a human mask at frame size
    whose first pixel is at frame row ``top`` and column ``left``; ``box`` is the pipeline's [x1, y1, x2, y2]."""
    area_human = int(human.sum())
    y0, y1 = (max(0, math.ceil(v - 0.5) - top) for v in (box[1], box[3]))
    x0, x1 = (max(0, math.ceil(v - 0.5) - left) for v in (box[0], box[2]))
    inside = int(human[y0:y1, x0:x1].sum()) / area_human if area_human else 0.0
    if rle is None:
        return 0.0, 0, area_human, inside
    area_pred = int(np.asarray(rle["counts"], dtype=np.int64)[1::2].sum())
    mine = decode_rle(rle)[top:top + human.shape[0], left:left + human.shape[1]]
    both = int(np.count_nonzero(mine & human))
    union = area_pred + area_human - both
    return (both / union if union else 0.0), area_pred, area_human, inside


def frame_masks(task: tuple) -> list[tuple]:
    """For the pairs of one frame: (instance value, mask IoU, exported area, human area, share inside the box)."""
    vistas, labels, frame, size, names, items, self_check = task
    ins = np.array(Image.open(Path(vistas) / "validation" / "v2.0" / "instances" / f"{frame}.png"))
    values = [int(v) for v in np.flatnonzero(np.bincount(ins.ravel())) if vistas_group(labels[v // 256]) is not None]
    if [labels[v // 256] for v in values] != names:
        raise ValueError(f"{frame}: gt.json does not list the instances of the Vistas file")
    scale = size[1] / ins.shape[1]
    out = []
    for gt_index, gt_box, box, rle in items:
        mask = ins == values[gt_index]
        ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        part = (int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1)
        expected = (part[2] * scale, part[0] * scale, part[3] * scale, part[1] * scale)
        if max(abs(e - g) for e, g in zip(expected, gt_box)) > 1e-6:
            raise ValueError(f"{frame}: ground-truth box {gt_index} is not the box of instance {values[gt_index]}")
        human, top, left = shrink(mask, size, part)
        if self_check:
            rle = encode_rle(shrink(mask, size)[0])
        out.append((values[gt_index],) + overlap(rle, human, top, left, box))
    return out


def box_source(annotation: dict) -> str:
    """Where a box of the export came from (the rule of tools/quality_gate.py, with the detector's name)."""
    if str(annotation.get("object_id") or "").startswith("det_"):
        return f"detector: {annotation.get('source') or 'unnamed'}"
    if annotation.get("detector_confidence") is not None:
        return "grounding, detector's box"
    return "grounding"


def load_run(spec: str, super_category: dict[str, str]) -> dict[str, list[dict]]:
    """{frame: [{group, bbox, segmentation, source, id}]} of a run folder, a COCO export or a group-format file."""
    path, _, threshold = spec.partition("@")
    file = Path(path)
    if file.is_dir():
        file = file / "outputs" / "COCO_FORMAT" / "annotations" / "instances_final.json"
    data = json.loads(file.read_text())
    if "annotations" not in data:
        return {k: [dict(b, source=b.get("source") or "not recorded") for b in v
                    if not threshold or b.get("score", 1) >= float(threshold)] for k, v in data.items()}
    # the conversion of evaluation/vistas/coco2groups.py, with the mask and the source kept
    name = {c["id"]: c["name"].replace(" ", "_") for c in data["categories"]}
    frame = {i["id"]: os.path.splitext(i["file_name"])[0] for i in data["images"]}
    out = {v: [] for v in frame.values()}
    for a in data["annotations"]:
        cls = name[a["category_id"]]
        groups = pred_groups(cls, super_category.get(cls))
        if not groups:
            continue
        x, y, w, h = a["bbox"]
        out[frame[a["image_id"]]].append(dict(group=primary_group(groups), cls=cls, bbox=[x, y, x + w, y + h],
                                              segmentation=a.get("segmentation"), source=box_source(a), id=a["id"]))
    return out


def collect(a) -> tuple[list[dict], dict[float, list[int]], list[str]]:
    """Match every frame as the scorer does and compute the masks' IoU: (pairs, {min side: [TP, FP, FN]}, frames)."""
    gt = json.loads(Path(a.gt).read_text())
    labels = [lab["name"] for lab in json.loads((Path(a.vistas) / "config_v2.0.json").read_text())["labels"]]
    super_category = {e["class_name"]: e.get("super_category")
                      for e in json.loads(Path(a.ontology).read_text())["classes"]}
    keep = set(Path(a.frames).read_text().split()) if a.frames else set(gt)
    wanted = None
    if a.objects:
        with open(a.objects, newline="") as file:
            wanted = {(r["frame"], int(r["gt_index"])) for r in csv.DictReader(file)}
    counts = {ms: [0, 0, 0] for ms in a.min_side}
    rows, frames = [], []
    pool = Pool(a.workers) if a.workers > 1 else None
    for spec in a.runs:
        pred = {k: v for k, v in load_run(spec, super_category).items() if k in keep and k in gt}
        if set(pred) & set(frames):
            raise SystemExit(f"{spec}: {len(set(pred) & set(frames))} frames are also in an earlier run")
        tasks, new = [], []
        for frame in sorted(pred):
            boxes, P = gt[frame]["boxes"], pred[frame]
            size = (gt[frame]["height"], gt[frame]["width"])
            real_index = [k for k, b in enumerate(boxes) if b["group"] != "ignore"]
            matched: dict[tuple[int, int], list[float]] = {}
            for ms in a.min_side:
                pairs: list[tuple[int, int]] = []
                pv, real, gv = match_frame(boxes, P, ms, pairs=pairs)
                counts[ms][0] += pv.count("tp")
                counts[ms][1] += pv.count("fp")
                counts[ms][2] += gv.count("fn")
                for pair in pairs:
                    matched.setdefault(pair, []).append(ms)
            items = []
            for (pi, gi), sizes in sorted(matched.items()):
                box, human = P[pi], boxes[real_index[gi]]
                if wanted is not None and (frame, real_index[gi]) not in wanted:
                    continue
                rle = box.get("segmentation")
                if rle is not None:
                    if not isinstance(rle, dict) or not isinstance(rle.get("counts"), list):
                        raise SystemExit(f"{spec}: {frame}: a mask is not an uncompressed RLE")
                    if tuple(rle["size"]) != size:
                        raise SystemExit(f"{spec}: {frame}: a mask of {rle['size']} for a frame of {list(size)}")
                    rle = {"size": rle["size"], "counts": np.asarray(rle["counts"], dtype=np.int32)}
                items.append((real_index[gi], human["bbox"], box["bbox"], rle))
                new.append(dict(frame=frame, gt_index=real_index[gi], pred_index=pi, id=box.get("id", ""),
                                group=human["group"], name=human["name"], source=box["source"], sizes=sizes,
                                gt_min_side=min(human["bbox"][2] - human["bbox"][0],
                                                human["bbox"][3] - human["bbox"][1]),
                                box_iou=iou(box["bbox"], human["bbox"]), has_mask=rle is not None))
            if items:
                tasks.append((a.vistas, labels, frame, size, [b["name"] for b in boxes], items, a.self_check))
        results = pool.map(frame_masks, tasks, chunksize=1) if pool else [frame_masks(t) for t in tasks]
        for row, values in zip(new, [values for result in results for values in result]):
            row.update(zip(("value", "mask_iou", "area_pred", "area_human", "inside_box"), values))
        rows += new
        frames += sorted(pred)
        print(f"{spec}: {len(pred)} frames, {len(new)} pairs", file=sys.stderr, flush=True)
    if pool:
        pool.close()
    return rows, counts, sorted(frames)


def stats(rows: list[dict], frame_index: dict[str, int], draws: np.ndarray) -> dict:
    """The mask and box IoU of ``rows``; the interval of the mean mask IoU comes from resampled images."""
    mask = np.array([r["mask_iou"] for r in rows])
    where = np.array([frame_index[r["frame"]] for r in rows])
    sums, counts = np.zeros(len(frame_index)), np.zeros(len(frame_index))
    np.add.at(sums, where, mask)
    np.add.at(counts, where, 1)
    drawn = counts[draws].sum(axis=1)
    means = np.sort(sums[draws].sum(axis=1)[drawn > 0] / drawn[drawn > 0])
    interval = None
    if len(means):
        interval = [float(means[int(0.025 * len(means))]), float(means[int(0.975 * len(means)) - 1])]
    return {
        "pairs": len(rows),
        "mask_iou_mean": float(mask.mean()),
        "mask_iou_interval": interval,
        "mask_iou_median": float(np.median(mask)),
        "share_mask_iou_ge_0.5": float((mask >= 0.5).mean()),
        "share_mask_iou_ge_0.75": float((mask >= 0.75).mean()),
        "box_iou_mean": float(np.mean([r["box_iou"] for r in rows])),
        "inside_box_mean": float(np.mean([r["inside_box"] for r in rows])),
    }


def summarise(rows: list[dict], ms: float, frames: list[str], draws: np.ndarray) -> dict:
    """Every line of the table of one size range."""
    frame_index = {frame: k for k, frame in enumerate(frames)}
    mine = [r for r in rows if ms in r["sizes"]]
    judged = [r for r in mine if r["area_human"] > 0]
    lamps = [r for r in judged if r["group"] == "streetlight"]
    rest = [r for r in judged if r["group"] != "streetlight"]

    def lines(key) -> dict:
        names = sorted({key(r) for r in rest} - {None}, key=lambda n: (-sum(key(r) == n for r in rest), n))
        return {n: stats([r for r in rest if key(r) == n], frame_index, draws) for n in names}

    def box_range(r: dict) -> str | None:
        return next((f"box IoU {lo:.1f} to {min(hi, 1):.1f}" for lo, hi in BOX_IOU_RANGES if lo <= r["box_iou"] < hi),
                    None)

    out = {
        "pairs": len(mine),
        "pairs_without_human_mask": len(mine) - len(judged),
        "pairs_without_exported_mask": sum(not r["has_mask"] for r in judged),
        "all": stats(rest, frame_index, draws) if rest else None,
        "groups": lines(lambda r: r["group"]),
        "streetlight": stats(lamps, frame_index, draws) if lamps else None,
        "sources": lines(lambda r: r["source"]),
        "box_iou_ranges": dict(sorted(lines(box_range).items())),
    }
    detector = [r for r in rest if r["source"] != "grounding"]
    if detector and len(detector) < len(rest) and len(out["sources"]) > 2:
        out["sources"][DETECTOR_BOX] = stats(detector, frame_index, draws)
    if len(rest) > 1:
        out["pearson_box_mask"] = float(np.corrcoef([r["box_iou"] for r in rest], [r["mask_iou"] for r in rest])[0, 1])
    return out


def show(ms: float, counts: list[int], n_frames: int, s: dict) -> None:
    p, r, f1 = f(*counts)
    print(f"\n== objects of at least {ms:g} px, {n_frames} images: scorer P {p:.1%} R {r:.1%} F1 {f1:.3f} "
          f"(TP {counts[0]} FP {counts[1]} FN {counts[2]}); {s['pairs']} matched pairs")
    print(f"   {s['pairs_without_human_mask']} pairs left out (no pixel of the human mask is left at frame size), "
          f"{s['pairs_without_exported_mask']} without an exported mask (mask IoU 0)")
    if "pearson_box_mask" in s:
        print(f"   correlation of box IoU and mask IoU over the pairs: {s['pearson_box_mask']:.2f}")
    print(f"{'':42s}{'pairs':>6s} {'mask IoU':>9s} {'95% interval':>16s} {'median':>7s} {'>=0.5':>7s} "
          f"{'>=0.75':>7s} {'box IoU':>8s} {'in box':>7s}")

    def line(name: str, v: dict | None) -> None:
        if v:
            interval = "[{:.3f}, {:.3f}]".format(*v["mask_iou_interval"]) if v["mask_iou_interval"] else ""
            print(f"{name:42s}{v['pairs']:6d} {v['mask_iou_mean']:9.3f} {interval:>16s} "
                  f"{v['mask_iou_median']:7.3f} {v['share_mask_iou_ge_0.5']:7.1%} {v['share_mask_iou_ge_0.75']:7.1%} "
                  f"{v['box_iou_mean']:8.3f} {v['inside_box_mean']:7.3f}")

    line("all groups but streetlight", s["all"])
    for title, part in (("by group", "groups"), ("by box source", "sources"), ("by box IoU", "box_iou_ranges")):
        print(f"-- {title}")
        for name, v in s[part].items():
            line(f"  {name}", v)
        if part == "groups":
            line("  streetlight (lamp-head rule, not above)", s["streetlight"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gt")
    ap.add_argument("vistas")
    ap.add_argument("ontology")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--frames", help="score only the frames listed in this file")
    ap.add_argument("--min-side", type=float, nargs="+", default=[24, 0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n", type=int, default=2000, help="bootstrap resamples of the images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", help="write the tables here")
    ap.add_argument("--pairs", help="write one line per matched pair here (CSV)")
    ap.add_argument("--objects", help="a --pairs file: keep only pairs on the human objects it lists")
    ap.add_argument("--self-check", action="store_true", help="score the human masks against themselves")
    a = ap.parse_args(argv)

    rows, counts, frames = collect(a)
    if a.self_check:
        judged = [r["mask_iou"] for r in rows if r["area_human"] > 0]
        wrong = sum(v != 1 for v in judged)
        print(f"self-check on {len(frames)} images: {len(judged)} human masks compared with themselves through the "
              f"resize and the export's mask format; lowest mask IoU {min(judged):.6f}, {wrong} below 1")
        return int(wrong > 0)
    rng = random.Random(a.seed)
    draws = np.array([[rng.randrange(len(frames)) for _ in frames] for _ in range(a.n)], dtype=np.int64)
    draws = draws.reshape(a.n, len(frames))
    tables = {ms: summarise(rows, ms, frames, draws) for ms in a.min_side}
    for ms in a.min_side:
        show(ms, counts[ms], len(frames), tables[ms])
    if a.pairs:
        with open(a.pairs, "w", newline="") as file:
            writer = csv.DictWriter(file, PAIR_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    if a.json:
        sizes = {f"{ms:g}": dict(tables[ms], scorer=dict(zip(("tp", "fp", "fn"), counts[ms]))) for ms in a.min_side}
        Path(a.json).write_text(json.dumps({"frames": len(frames), "resamples": a.n, "sizes": sizes}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
