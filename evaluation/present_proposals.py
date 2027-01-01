"""Run the pipeline's detector proposals on a folder of evaluation frames and write them in group format.

usage: present_proposals.py FRAMES_DIR ONTOLOGY.json OUT_PREFIX [--yolo-weights W] [--panoptic-model ID]
                            [--device cuda] [--config CONFIG]

Runs annotation_pipeline's DetectorProposalEngine with the detector settings of CONFIG's ``detector_proposals``
block (default: the engine's defaults, YOLO26x and Mask2Former at their present thresholds) and writes
{frame stem: [{group, bbox, score, cls}]} (the format of evaluation/vistas/score_groups.py) to
OUT_PREFIX.json (all proposals the pipeline adds), and one file per detector, OUT_PREFIX.<detector>.json.
Each box is scored in the group of its ontology class (groups.pred_groups / primary_group, as coco2groups.py);
the score is the detector's confidence. Proposals the pipeline only uses as evidence (lamp heads for the
streetlight check, which fusion never adds as boxes) are left out. The engine caches its per-frame output in
OUT_PREFIX.cache/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "vistas"))
from groups import pred_groups, primary_group  # noqa: E402


def to_groups(proposals: dict[str, list[dict]], supers: dict[str, str | None]) -> dict[str, dict]:
    """{"all": {stem: boxes}, <detector>: {stem: boxes}} in group format."""

    from annotation_pipeline.pipeline.detector_fusion import extra_fusion_group, fusion_group

    out: dict[str, dict] = {"all": {}}
    for name, boxes in proposals.items():
        stem = Path(name).stem
        out["all"][stem] = []
        for d in out:
            out[d].setdefault(stem, [])
        for b in boxes:
            cls = b["class_name"]
            sup = supers.get(cls)
            if not (fusion_group(cls, sup) or extra_fusion_group(cls, sup)):
                continue
            g = pred_groups(cls, sup)
            if not g:
                continue
            row = {"group": primary_group(g), "bbox": list(b["bbox"]), "score": float(b["detector_confidence"]),
                   "cls": cls}
            out["all"][stem].append(row)
            out.setdefault(b["detector"], {s: [] for s in out["all"]})[stem].append(row)
    for d in out:
        for stem in out["all"]:
            out[d].setdefault(stem, [])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", type=Path)
    ap.add_argument("ontology", type=Path)
    ap.add_argument("out_prefix")
    ap.add_argument("--config", type=Path, help="pipeline config whose detector_proposals block is used")
    ap.add_argument("--yolo-weights")
    ap.add_argument("--panoptic-model")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)

    from annotation_pipeline.models.detection.detector_proposals import DetectorProposalEngine

    cfg = json.loads(a.config.read_text()).get("detector_proposals", {}) if a.config else {}
    kw = {k: cfg[k] for k in ("yolo_weights", "yolo_image_size", "yolo_classes", "panoptic_model_id",
                              "panoptic_max_side", "panoptic_classes", "extra_groups", "detectors") if cfg.get(k)}
    if a.yolo_weights:
        kw["yolo_weights"] = a.yolo_weights
    if a.panoptic_model:
        kw["panoptic_model_id"] = a.panoptic_model
    engine = DetectorProposalEngine(Path(a.out_prefix + ".cache"), device=a.device, **kw)
    frames = sorted(p for p in a.frames.iterdir() if p.suffix.lower() in (".png", ".jpg"))
    proposals = engine.process_images(frames)
    supers = {e["class_name"]: e.get("super_category") for e in json.loads(a.ontology.read_text())["classes"]}
    for d, data in to_groups(proposals, supers).items():
        path = a.out_prefix + ("" if d == "all" else f".{d}") + ".json"
        Path(path).write_text(json.dumps(data))
        print(f"{d}: {sum(len(v) for v in data.values())} boxes on {len(data)} frames -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
