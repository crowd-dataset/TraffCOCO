"""
Choose the target precision of the high-precision gate on development images.

  python -m tools.choose_gate_target --gt GT.json --frames FRAMES.txt --instances instances_final.json \
         --table quality_gate_vistas.json --veto-model quality_gate_veto_vistas.json --out choice.json
         [--side 24] [--precision 0.90] [--veto 0.2] [--ontology ...] [--groups g1,g2 --signals-as-lights]
         [--report-only]

For every target of the table at minimum side ``--side``, the gate (the table and the veto, applied as
tools/quality_gate.py applies them) is applied to the export, the kept boxes are converted to the scoring groups
(evaluation/vistas/coco2groups.py) and counted against the human labels for objects of at least ``--side`` pixels
(evaluation/proposal_sources.py, the matching of evaluation/vistas/score_groups.py). The rule: the chosen target is
the lowest target whose precision reaches ``--precision``. Every target's precision, recall and F1 is printed, then
the choice. If no target reaches it, the tool says so and exits with 4. With --report-only (for a set that only
shows transfer) nothing is chosen.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from tools.quality_gate import DEFAULT_ONTOLOGY, box_source, export_features, gate_key, passes, score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "evaluation"), str(ROOT / "evaluation" / "vistas")]


def choose(precision_by_target: dict[str, float], wanted: float) -> str | None:
    """The lowest target whose precision is at least ``wanted``, or None."""

    ok = [t for t, p in precision_by_target.items() if p >= wanted]
    return min(ok, key=float) if ok else None


def gated(coco: dict, ontology: dict, fit: dict, target: str, side: float, model: dict | None,
          veto: float) -> list[dict]:
    sup = {c["class_name"]: c.get("super_category") for c in ontology["classes"]}
    names = {c["id"]: c["name"].replace(" ", "_") for c in coco["categories"]}
    rare = set(fit["rare_groups"])
    table = fit["targets"][target]["table"]
    kept = [a for a in coco["annotations"]
            if passes(a, gate_key(names[a["category_id"]], sup.get(names[a["category_id"]]), box_source(a), rare),
                      table, side)]
    if model is not None and veto > 0:
        feats = export_features(coco, ontology)
        kept = [a for a in kept if score(model, feats[a["id"]]) >= veto]
    return kept


def scores(gt: dict, groups: dict, frames: list[str], side: float, only: set | None,
           signals_as_lights: bool) -> dict[str, float]:
    import proposal_sources as ps

    pred = {}
    for fr in frames:
        boxes = [dict(b, score=float(b.get("score", 1.0))) for b in groups.get(fr, [])]
        if signals_as_lights:
            boxes = [dict(b, group="traffic_light") if b["group"] == "ped_bike_signal" else b for b in boxes]
        pred[fr] = sorted(boxes, key=lambda b: -b["score"])
    c = ps.counts(gt, pred, side, only)
    tp, fp, fn = (sum(sum(c[fr][k].values()) for fr in frames) for k in ("tp", "fp", "fn"))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0.0, "TP_FP_FN": [tp, fp, fn]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--instances", required=True, type=Path)
    ap.add_argument("--table", required=True, type=Path)
    ap.add_argument("--veto-model", type=Path)
    ap.add_argument("--veto", type=float, default=0.2)
    ap.add_argument("--ontology", type=Path, default=DEFAULT_ONTOLOGY)
    ap.add_argument("--side", default="24")
    ap.add_argument("--precision", type=float, default=0.90)
    ap.add_argument("--groups")
    ap.add_argument("--signals-as-lights", action="store_true")
    ap.add_argument("--name", default="development set")
    ap.add_argument("--report-only", action="store_true", help="print every target, choose nothing")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    gt = json.loads(a.gt.read_text())
    frames = a.frames.read_text().split()
    coco = json.loads(a.instances.read_text())
    ontology = json.loads(a.ontology.read_text())
    fit = json.loads(a.table.read_text())["fits"][a.side]
    model = json.loads(a.veto_model.read_text()) if a.veto_model and a.veto > 0 else None
    only = set(a.groups.split(",")) if a.groups else None
    side = float(a.side)
    res: dict = {"side": a.side, "precision_wanted": a.precision, "veto": a.veto if model else 0, "targets": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for target in sorted(fit["targets"], key=float):
            kept = gated(coco, ontology, fit, target, side, model, a.veto)
            src, out = Path(tmp) / "gated.json", Path(tmp) / "groups.json"
            src.write_text(json.dumps(dict(coco, annotations=kept)))
            subprocess.run([sys.executable, str(ROOT / "evaluation" / "vistas" / "coco2groups.py"), str(src),
                            str(a.ontology), str(out)], check=True, capture_output=True)
            s = scores(gt, json.loads(out.read_text()), frames, side, only, a.signals_as_lights)
            res["targets"][target] = dict(s, boxes=len(kept))
            print(f"{a.name}, gate min side {a.side}, target {target}: objects >= {a.side} px P {s['P']:.1%} "
                  f"R {s['R']:.1%} F1 {s['F1']:.4f} (TP FP FN {tuple(s['TP_FP_FN'])}; {len(kept)} boxes kept)")
    if a.report_only:
        res["chosen"] = None
        a.out.write_text(json.dumps(res, indent=1))
        print(f"{a.name}: reported only, nothing chosen")
        return 0
    chosen = choose({t: v["P"] for t, v in res["targets"].items()}, a.precision)
    res["chosen"] = chosen
    a.out.write_text(json.dumps(res, indent=1))
    if chosen is None:
        print(f"CHOICE: none; no target reaches precision {a.precision:.0%} on the {a.name}")
        return 4
    print(f"CHOICE: target {chosen} (the lowest target whose precision on the {a.name} at objects >= {a.side} px is "
          f"at least {a.precision:.0%}: {res['targets'][chosen]['P']:.1%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
