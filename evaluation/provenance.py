"""
Where the pipeline's correct and wrong boxes come from: the detector
proposals or the scene VLM path (VLM -> LocateAnything), and what fusion and
verification did to the detector boxes.

  python evaluation/provenance.py GT FINAL YOLO M2F [--frames ids.txt] [--min-side 24]
         [--groups a,b,...] [--signals-as-lights]

FINAL is the pipeline output in group format (evaluation/vistas/coco2groups.py).
YOLO and M2F are the baseline boxes of tools/supervised_baselines.py (every box
with its class and score). The pipeline's proposals are rebuilt from them with
the class tables and thresholds the reported runs used (YOLO11x; see
DEFAULT_YOLO_CLASSES and DEFAULT_PANOPTIC_CLASSES in
annotation_pipeline/models/detection/detector_proposals.py; same models, same
1,920 px input). On 540 Vistas frames whose proposal cache was kept, 98% of
the cached boxes are rebuilt (IoU >= 0.9). Street-light
heads are left out: fusion uses them only as evidence for a streetlight box.

For every labelled object (at least --min-side px) it reports whether the
proposals found it, whether the final output has it, and for every proposal
whether fusion and verification kept it. Answers the question whether the
pipeline only follows the detectors: objects in the final output that no
proposal found come from the VLM path, and proposals the final output drops
were removed by fusion or verification.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "vistas"))
from score_groups import f, iou, match_frame  # noqa: E402

# Detector class -> (evaluation group, minimum score), as in the reported runs (YOLO11x).
YOLO_PIPELINE = {
    "car": ("car", 0.35),
    "person": ("person", 0.15),
    "traffic light": ("traffic_light", 0.15),
    "motorcycle": ("motorcycle", 0.25),
}
M2F_PIPELINE = {
    "Traffic Sign (Front)": ("traffic_sign", 0.7),
    "Truck": ("truck", 0.7),
    "Bus": ("bus", 0.7),
    "Billboard": ("commercial_sign", 0.5),
    "Banner": ("commercial_sign", 0.5),
    "Bicyclist": ("rider", 0.5),
    "Motorcyclist": ("rider", 0.5),
    "Crosswalk - Plain": ("crosswalk", 0.5),
    "Lane Marking - Crosswalk": ("crosswalk", 0.5),
    "Manhole": ("manhole", 0.9),
}
DETECTOR_GROUPS = {g for g, _ in (*YOLO_PIPELINE.values(), *M2F_PIPELINE.values())}


def proposals(yolo: list[dict], m2f: list[dict]) -> list[dict]:
    out = []
    for boxes, table in ((yolo, YOLO_PIPELINE), (m2f, M2F_PIPELINE)):
        for b in boxes:
            if b["cls"] in table and b["score"] >= table[b["cls"]][1]:
                out.append({"group": table[b["cls"]][0], "bbox": b["bbox"]})
    return out


def kept(p: dict, final: list[dict]) -> bool:
    return any(b["group"] == p["group"] and iou(p["bbox"], b["bbox"]) >= 0.5 for b in final)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gt")
    ap.add_argument("final")
    ap.add_argument("yolo")
    ap.add_argument("m2f")
    ap.add_argument("--frames")
    ap.add_argument("--min-side", type=float, default=24)
    ap.add_argument("--groups")
    ap.add_argument("--signals-as-lights", action="store_true")
    ap.add_argument("--json", help="write the counts here")
    a = ap.parse_args()

    gt = json.loads(Path(a.gt).read_text())
    final = json.loads(Path(a.final).read_text())
    yolo, m2f = json.loads(Path(a.yolo).read_text()), json.loads(Path(a.m2f).read_text())
    frames = Path(a.frames).read_text().split() if a.frames else list(final)
    frames = [fr for fr in frames if fr in gt and fr in final]
    only = set(a.groups.split(",")) if a.groups else None

    objects = Counter()   # (detector group?, found by proposals, found in final)
    props = Counter()     # (proposal verdict, kept in final)
    finals = Counter()    # (final verdict, also a proposal)
    score = {"proposals": [0, 0, 0], "final": [0, 0, 0]}
    for fr in frames:
        fin = final[fr]
        if a.signals_as_lights:
            fin = [dict(b, group="traffic_light") if b["group"] == "ped_bike_signal" else b for b in fin]
        prop = proposals(yolo.get(fr, []), m2f.get(fr, []))
        pv, real, gv_p = match_frame(gt[fr]["boxes"], prop, a.min_side, only)
        fv, _, gv_f = match_frame(gt[fr]["boxes"], fin, a.min_side, only)
        for name, verdicts, gverdicts in (("proposals", pv, gv_p), ("final", fv, gv_f)):
            score[name][0] += verdicts.count("tp")
            score[name][1] += verdicts.count("fp")
            score[name][2] += gverdicts.count("fn")
        for g, vp, vf in zip(real, gv_p, gv_f):
            if vp is not None:
                objects[(g["group"] in DETECTOR_GROUPS, vp == "tp", vf == "tp")] += 1
        for p, v in zip(prop, pv):
            if v is not None:
                props[(v, kept(p, fin))] += 1
        for b, v in zip(fin, fv):
            if v is not None:
                finals[(v, kept(b, prop))] += 1

    print(f"{len(frames)} frames, objects of at least {a.min_side:g} px")
    for name, (tp, fp, fn) in score.items():
        p, r, f1 = f(tp, fp, fn)
        print(f"  {name:9s} P {p:.1%} R {r:.1%} F1 {f1:.3f}  (TP {tp} FP {fp} FN {fn})")
    for det, title in ((True, "groups the detectors propose"), (False, "groups only the VLM path finds")):
        n = sum(v for k, v in objects.items() if k[0] == det)
        if not n:
            continue
        print(f"\nLabelled objects in {title}: {n}")
        for vp, vf, what in ((True, True, "found by proposals, kept"), (False, True, "found only by the VLM path"),
                             (True, False, "found by proposals, lost in fusion/verification"),
                             (False, False, "found by neither")):
            k = objects[(det, vp, vf)]
            print(f"  {what:48s} {k:6d} ({k / n:.1%})")
    tp_n = props[("tp", True)] + props[("tp", False)]
    fp_n = props[("fp", True)] + props[("fp", False)]
    print(f"\nProposals: {tp_n} correct, {fp_n} wrong")
    print(f"  wrong proposals removed by fusion/verification  {props[('fp', False)]:6d} "
          f"({props[('fp', False)] / max(fp_n, 1):.1%})")
    print(f"  correct proposals removed                       {props[('tp', False)]:6d} "
          f"({props[('tp', False)] / max(tp_n, 1):.1%})")
    ftp = finals[("tp", True)] + finals[("tp", False)]
    ffp = finals[("fp", True)] + finals[("fp", False)]
    print(f"\nFinal boxes: {ftp} correct, {ffp} wrong")
    print(f"  correct boxes no proposal has (VLM path)        {finals[('tp', False)]:6d} "
          f"({finals[('tp', False)] / max(ftp, 1):.1%})")
    print(f"  wrong boxes no proposal has (VLM path)          {finals[('fp', False)]:6d} "
          f"({finals[('fp', False)] / max(ffp, 1):.1%})")
    if a.json:
        Path(a.json).write_text(json.dumps({
            "frames": len(frames), "min_side": a.min_side, "score": score,
            "objects": {f"{int(k[0])}{int(k[1])}{int(k[2])}": v for k, v in objects.items()},
            "proposals": {f"{k[0]}_{int(k[1])}": v for k, v in props.items()},
            "final": {f"{k[0]}_{int(k[1])}": v for k, v in finals.items()},
        }, indent=1))


if __name__ == "__main__":
    main()
