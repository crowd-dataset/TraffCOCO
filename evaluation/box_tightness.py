"""
How tight the boxes are: F1 at IoU 0.5 and at a stricter IoU, and the IoU of
the matched pairs, for one or more prediction files in group format.

  python evaluation/box_tightness.py GT PRED.json [BASELINE.json@T ...] [--min-side 24]
         [--frames ids.txt] [--groups a,b,...] [--signals-as-lights] [--strict 0.75]
         [--source YOLO.json M2F.json] [--json out.json]

``FILE@T`` keeps only boxes with score >= T (the best-F1 threshold of
evaluation/score_sweep.py --sweep). Matching is that of
evaluation/vistas/score_groups.py; the mean IoU is over the pairs matched at
IoU 0.5. Streetlight pairs are matched by the lamp-head rule, not by IoU, so
they are left out of the IoU statistics (they still count in F1).

--source splits the first file's matched pairs by where the box came from,
as evaluation/provenance.py decides it: a box that a rebuilt detector proposal
(YOLO and Mask2Former boxes of tools/supervised_baselines.py) overlaps with
IoU >= 0.5 is a detector box, any other box comes from the VLM path.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "vistas"))
from score_groups import f, iou, match_frame  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from provenance import kept, proposals  # noqa: E402


def load(spec: str, keep: set[str], signals_as_lights: bool) -> dict[str, list[dict]]:
    path, _, t = spec.partition("@")
    pred = {k: v for k, v in json.loads(Path(path).read_text()).items() if k in keep}
    if t:
        pred = {k: [b for b in v if b.get("score", 1) >= float(t)] for k, v in pred.items()}
    if signals_as_lights:
        pred = {k: [dict(b, group="traffic_light") if b["group"] == "ped_bike_signal" else b for b in v]
                for k, v in pred.items()}
    return pred


def evaluate(gt: dict, pred: dict, frames: list[str], a, sources=None) -> dict:
    only = set(a.groups.split(",")) if a.groups else None
    counts = {0.5: [0, 0, 0], a.strict: [0, 0, 0]}
    ious, by_source = [], {"detector": [], "vlm_path": []}
    for fr in frames:
        P = pred.get(fr, [])
        for thr, c in counts.items():
            pairs: list[tuple[int, int]] = []
            pv, real, gv = match_frame(gt[fr]["boxes"], P, a.min_side, only, iou_thr=thr, pairs=pairs)
            c[0] += pv.count("tp")
            c[1] += pv.count("fp")
            c[2] += gv.count("fn")
            if thr != 0.5:
                continue
            prop = sources(fr) if sources else None
            for pi, gi in pairs:
                if real[gi]["group"] == "streetlight":
                    continue
                v = iou(P[pi]["bbox"], real[gi]["bbox"])
                ious.append(v)
                if prop is not None:
                    by_source["detector" if kept(P[pi], prop) else "vlm_path"].append(v)
    out = {f"f1@{thr:g}": f(*c)[2] for thr, c in counts.items()}
    out.update({f"counts@{thr:g}": c for thr, c in counts.items()})
    out.update(pairs=len(ious), mean_iou=statistics.fmean(ious),
               median_iou=statistics.median(ious),
               share_iou_ge_strict=sum(v >= a.strict for v in ious) / len(ious))
    if sources:
        out["by_source"] = {k: {"pairs": len(v), "mean_iou": statistics.fmean(v) if v else None}
                            for k, v in by_source.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gt")
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--min-side", type=float, default=24)
    ap.add_argument("--frames")
    ap.add_argument("--groups")
    ap.add_argument("--signals-as-lights", action="store_true")
    ap.add_argument("--strict", type=float, default=0.75, help="the stricter IoU threshold")
    ap.add_argument("--source", nargs=2, metavar=("YOLO", "M2F"), help="split the first file's pairs by source")
    ap.add_argument("--json", help="write the results here")
    a = ap.parse_args()

    gt = json.loads(Path(a.gt).read_text())
    keep = set(Path(a.frames).read_text().split()) if a.frames else set(gt)
    keep &= set(gt)
    yolo, m2f = (json.loads(Path(p).read_text()) for p in a.source) if a.source else ({}, {})

    def sources(fr: str) -> list[dict]:
        prop = proposals(yolo.get(fr, []), m2f.get(fr, []))
        if a.signals_as_lights:
            prop = [dict(b, group="traffic_light") if b["group"] == "ped_bike_signal" else b for b in prop]
        return prop

    results = {}
    first = None
    for i, spec in enumerate(a.preds):
        pred = load(spec, keep, a.signals_as_lights)
        if first is None:
            first = sorted(pred)
        res = evaluate(gt, pred, first, a, sources if i == 0 and a.source else None)
        results[spec] = res
        line = (f"{spec}: F1@0.5 {res['f1@0.5']:.3f}  F1@{a.strict:g} {res[f'f1@{a.strict:g}']:.3f}  "
                f"mean IoU {res['mean_iou']:.3f} (median {res['median_iou']:.3f}, "
                f"{res['share_iou_ge_strict']:.0%} >= {a.strict:g}, {res['pairs']} pairs)")
        print(line)
        for k, v in res.get("by_source", {}).items():
            if v["pairs"]:
                print(f"    {k:9s} mean IoU {v['mean_iou']:.3f} ({v['pairs']} pairs)")
    print(f"{len(first)} frames, objects of at least {a.min_side:g} px")
    if a.json:
        Path(a.json).write_text(json.dumps({"frames": len(first), "min_side": a.min_side, "strict": a.strict,
                                            "results": results}, indent=1))


if __name__ == "__main__":
    main()
