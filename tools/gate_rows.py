"""
Scored boxes of a TraffCOCO export against human labels, for fitting the high-precision gate.

  python -m tools.gate_rows --gt gt.json --instances instances_final.json --out rows.json
         [--ontology traffic_ontology_v2.json]

``gt.json`` is the ground truth of evaluation/vistas/prepare.py ({image: {"boxes": [{group, bbox, ...}]}}). Every
exported box whose class belongs to a scoring group is matched, in order of falling detector confidence, to the
unused human object of its group with the highest overlap (IoU at least 0.5; a streetlight object by the lamp-head
rule of evaluation/vistas/score_groups.py). An unmatched box lying at least half inside an ignore region is left
out (COCO crowd rule); an unmatched box overlapping an object of another group by IoU 0.5 is "FP_wronggroup",
otherwise "FP". Only images of the export that are in the ground truth are used.

Output: {"objects": {"0"|"16"|"24"|"32": human objects at least that large}, "rows": [...]}, one row per box with
the fields both fitting tools read:

- tools/fit_gate_table.py (cut-off table): ``fr`` (image), ``r`` (TP / FP / FP_wronggroup), ``gside`` (min side
  of the matched object, or null), ``group``, ``cls``, ``bbox`` (corners), ``src`` (matched / added / grnd, as
  tools/quality_gate.py reads it), ``conf`` (detector confidence or null);
- tools/fit_quality_gate.py (veto): ``image``, ``tp``, ``side``, ``object_side``, ``features``
  (tools.quality_gate.export_features).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from tools.quality_gate import DEFAULT_ONTOLOGY, box_source, export_features

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "vistas"))
from groups import pred_groups  # noqa: E402
from score_groups import cover, iou, m  # noqa: E402

SIDES = ("0", "16", "24", "32")


def side(b: list[float]) -> float:
    return min(b[2] - b[0], b[3] - b[1])


def rows_from_export(gt: dict, coco: dict, ontology: dict) -> dict[str, Any]:
    sup = {e["class_name"]: e.get("super_category") for e in ontology["classes"]}
    features = export_features(coco, ontology)

    def group(cls: str) -> str | None:
        g = pred_groups(cls, sup.get(cls))
        return None if not g else ("car" if "car" in g else sorted(g)[0])

    names = {x["id"]: x["name"].replace(" ", "_") for x in coco["categories"]}
    image_name = {x["id"]: os.path.splitext(x["file_name"])[0] for x in coco["images"]}
    by_image: dict[str, list[dict]] = {}
    for a in coco["annotations"]:
        by_image.setdefault(image_name[a["image_id"]], []).append(a)
    frames = [f for f in image_name.values() if f in gt]
    rows = []
    for fr in frames:
        real = [g for g in gt[fr]["boxes"] if g["group"] != "ignore"]
        ignore = [g for g in gt[fr]["boxes"] if g["group"] == "ignore"]
        preds = []
        for a in by_image.get(fr, []):
            cls = names[a["category_id"]]
            g = group(cls)
            if not g:
                continue
            x, y, w, h = a["bbox"]
            preds.append((a, cls, g, [x, y, x + w, y + h]))
        used: set[int] = set()
        for a, cls, g0, b in sorted(preds, key=lambda p: -(p[0].get("detector_confidence") or 0)):
            best, bi = 0.0, None
            for j, g in enumerate(real):
                if j in used or g["group"] != g0:
                    continue
                v = m(b, g)
                if v > best:
                    best, bi = v, j
            if best >= 0.5:
                used.add(bi)
                verdict, gside = "TP", side(real[bi]["bbox"])
            elif any(cover(g["bbox"], b) >= 0.5 for g in ignore):
                continue
            else:
                verdict = "FP_wronggroup" if any(iou(b, g["bbox"]) >= 0.5 for g in real) else "FP"
                gside = None
            rows.append({"fr": fr, "image": fr, "r": verdict, "tp": verdict == "TP", "gside": gside,
                         "object_side": gside, "group": g0, "cls": cls, "bbox": b, "side": side(b),
                         "src": box_source(a), "conf": a.get("detector_confidence"), "features": features[a["id"]]})
    objects = {ms: sum(1 for f in frames for g in gt[f]["boxes"]
                       if g["group"] != "ignore" and side(g["bbox"]) >= float(ms)) for ms in SIDES}
    return {"objects": objects, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--instances", required=True, type=Path)
    ap.add_argument("--ontology", type=Path, default=DEFAULT_ONTOLOGY)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    res = rows_from_export(json.loads(a.gt.read_text()), json.loads(a.instances.read_text()),
                           json.loads(a.ontology.read_text()))
    a.out.write_text(json.dumps(res))
    tp = sum(r["tp"] for r in res["rows"])
    print(f"{len({r['fr'] for r in res['rows']})} images with boxes, {len(res['rows'])} rows, {tp} TP; "
          f"objects {res['objects']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
