"""Where a pipeline run loses the boxes of its detector proposal source, stage by stage, and what it adds.

usage: stage_losses.py --run RUN_DIR --proposals PROPOSALS.json --export-groups EXPORT_GROUPS.json --gt GT.json
                       [--frames FRAMES.txt] [--groups LIST] [--signals-as-lights] [--min-side 24] [--out OUT.json]

PROPOSALS.json is the detector's own boxes in group format (what the run took as precomputed proposals, or the same
detector's output); EXPORT_GROUPS.json the run's export converted to group format (evaluation/vistas/coco2groups.py).
Both are matched to the ground truth as score_groups.py does. Each detector box is then followed by its box, which
the pipeline keeps unchanged (fusion gives a matched grounding box the detector's box; SAM and the export do not move
it):

* ``kept``: the export has a box of the same group on it (IoU >= 0.95);
* ``changed group to G``: the export has the box, in another group G (G "unscored" when its class has no group);
* not in the export, for the reason found in this order: ``proposal de-duplication`` (not in the run's proposal
  cache, outputs/detector_proposals/); ``lamp-head evidence`` (a streetlight box used only for the streetlight check);
  ``conflict check: KIND/ACTION`` (the record in outputs/conflict_check/ for this box: verification is its "verify"
  and "mover_verify" kinds); ``billboard check`` (a person or rider box at least 0.8 inside a commercial-sign
  proposal); ``containment cleanup`` or ``superclass-count cleanup`` (the run log names such a removal of this class
  in this image); else ``not traced``.

For the detector's true positives this counts how many the export still finds (its object matched by any export box)
and, for the lost ones, the stage; for its false positives how many the pipeline removed and where. It also counts what
the export holds that the detector lacks: true and false positives whose box is not a detector box, per group.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "vistas"))
from proposal_sources import load  # noqa: E402
from score_groups import iou, match_frame  # noqa: E402

SAME = 0.95
BILLBOARD_INSIDE = 0.8


def inside(a: list[float], b: list[float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return iw * ih / area if area > 0 else 0.0


NUM = r"\[([-0-9., ]+)\]"
BOX_EVENTS = (  # (stage, regex with groups image, bbox, detail) for the per-box lines of the run log
    ("mask duplicate check",
     re.compile(r"Duplicate check \| image='(?P<image>[^']+)' \| dropped \S+ box " + NUM.replace("(", "(?P<bbox>", 1)
                + r" \((?P<detail>\d+% of its mask lies on \S+) box")),
    ("shape check relabel",
     re.compile(r"Shape check \| image='(?P<image>[^']+)' \| (?!dropped)\S+ box " + NUM.replace("(", "(?P<bbox>", 1)
                + r" -> (?P<detail>\S+)")),
    ("shape check drop",
     re.compile(r"Shape check \| image='(?P<image>[^']+)' \| dropped \S+ box " + NUM.replace("(", "(?P<bbox>", 1)
                + r" \((?P<detail>[^)]*)\)")),
    ("surface check",
     re.compile(r"surface_segmenter - Removed (?:\S+ )?box " + NUM.replace("(", "(?P<bbox>", 1)
                + r" from '(?P<image>[^']+)': (?P<detail>.*)")),
)


def box_events(log_text: str) -> dict[str, list[tuple[str, list[float], str]]]:
    """{image stem: [(stage, bbox, detail)]} from the per-box lines of the run log."""
    out: dict[str, list] = defaultdict(list)
    for stage, rx in BOX_EVENTS:
        for m in rx.finditer(log_text):
            bbox = [float(v) for v in m.group("bbox").split(",")]
            detail = re.sub(r"\d+%", "N%", m.group("detail").strip())[:60]
            out[Path(m.group("image")).stem].append((stage, bbox, detail))
    return out


def log_removals(log_text: str) -> dict[str, Counter]:
    """{image stem: Counter(("containment"|"superclass", class))} from the run log."""
    out: dict[str, Counter] = defaultdict(Counter)
    for m in re.finditer(r"removed smaller contained detection '([^']+)' from '([^']+)'", log_text):
        out[Path(m.group(2)).stem][("containment cleanup", m.group(1))] += 1
    for m in re.finditer(r"Postprocessing removed '([^']+)' from '([^']+)': superclass", log_text):
        out[Path(m.group(2)).stem][("superclass-count cleanup", m.group(1))] += 1
    return out


def part(run: Path, name: str) -> Path:
    """RUN/outputs/NAME, or RUN/NAME for a copy of the records without the outputs folder."""
    return run / "outputs" / name if (run / "outputs" / name).exists() else run / name


def analyse(run: Path, proposals: dict, export: dict, gt: dict, frames: list[str], min_side: float,
            only: set | None) -> dict:
    log_text = "\n".join(p.read_text(errors="replace") for p in part(run, "logs").glob("*.log"))
    removals = log_removals(log_text)
    events = box_events(log_text)
    res = {"tp": defaultdict(Counter), "fp": defaultdict(Counter), "added": defaultdict(Counter)}
    boxes_out: list[dict] = []
    for fr in frames:
        g_boxes = gt[fr]["boxes"]
        dets, exp = proposals.get(fr, []), export.get(fr, [])
        dv, real, d_gv = match_frame(g_boxes, dets, min_side, only)
        ev, _, e_gv = match_frame(g_boxes, exp, min_side, only)
        found_by_export = [v == "tp" for v in e_gv]
        cache_file = part(run, "detector_proposals") / f"{fr}.json"
        cache = json.loads(cache_file.read_text())["proposals"] if cache_file.exists() else []
        records_file = part(run, "conflict_check") / f"{fr}.json"
        records = json.loads(records_file.read_text()) if records_file.exists() else []
        boards = [p["bbox"] for p in cache if p.get("group") == "commercial_sign"]
        # which ground-truth object each detector true positive found
        gt_of = {}
        for j, (g, v) in enumerate(zip(real, d_gv)):
            if v == "tp":
                for i, (b, pv) in enumerate(zip(dets, dv)):
                    if (pv == "tp" and i not in gt_of.values() and b["group"] == g["group"]
                            and iou(b["bbox"], g["bbox"]) >= 0.5):
                        gt_of[j] = i
                        break
        used = Counter()

        def fate(b: dict) -> str:
            for e in exp:
                if iou(e["bbox"], b["bbox"]) >= SAME:
                    return "kept" if e["group"] == b["group"] else f"changed group to {e['group']}"
            if not any(iou(p["bbox"], b["bbox"]) >= SAME for p in cache):
                return "proposal de-duplication"
            if b["group"] == "streetlight":
                return "lamp-head evidence"
            for r in records:
                if r.get("bbox") and iou(r["bbox"], b["bbox"]) >= SAME and r.get("action") not in (
                        "confirmed", "unchanged", "kept_detector_group", "kept_detector_box",
                        "unchanged_neighbour_answer"):
                    return f"conflict check: {r.get('kind')}/{r.get('action')}"
            for stage, bbox, detail in events.get(fr, []):
                if iou(bbox, b["bbox"]) >= 0.9:
                    if stage == "mask duplicate check":
                        return f"{stage} ({detail.split()[-1]})"
                    return f"{stage}: {detail}"
            if b["group"] in ("person", "rider") and any(inside(b["bbox"], q) >= BILLBOARD_INSIDE for q in boards):
                return "billboard check"
            for (stage, cls), n in removals.get(fr, {}).items():
                if used[(stage, cls)] < n and cls_group(cls) == b["group"]:
                    used[(stage, cls)] += 1
                    return stage
            return "not traced"

        for j, i in gt_of.items():
            b = dets[i]
            res["tp"][b["group"]]["detector TP"] += 1
            if found_by_export[j]:
                res["tp"][b["group"]]["object still found"] += 1
            else:
                r = fate(b)
                res["tp"][b["group"]]["lost: " + r] += 1
                boxes_out.append({"frame": fr, "group": b["group"], "score": b["score"], "bbox": b["bbox"],
                                  "kind": "tp", "reason": r})
        for b, v in zip(dets, dv):
            if v == "fp":
                f_ = fate(b)
                res["fp"][b["group"]]["detector FP"] += 1
                res["fp"][b["group"]]["still in export" if f_ == "kept" else "removed: " + f_] += 1
                if f_ != "kept":
                    boxes_out.append({"frame": fr, "group": b["group"], "score": b["score"], "bbox": b["bbox"],
                                      "kind": "fp", "reason": f_})
        for e, v in zip(exp, ev):
            if v in ("tp", "fp") and not any(iou(e["bbox"], b["bbox"]) >= SAME for b in dets):
                res["added"][e["group"]][f"added {v.upper()}"] += 1
    out = {k: {g: dict(c) for g, c in sorted(v.items())} for k, v in res.items()}
    out["boxes"] = boxes_out
    return out


def family(reason: str) -> str:
    """The stage a reason belongs to, for the totals."""
    for prefix, name in (("lamp-head", "streetlight used as lamp-head evidence (design)"),
                         ("proposal de-dup", "proposal de-duplication"),
                         ("conflict check: verify", "verification (conflict check verify)"),
                         ("conflict check: mover_verify", "verification (conflict check verify)"),
                         ("conflict check: competing", "conflict check (competing labels)"),
                         ("conflict check: light_state", "conflict check (light state)"),
                         ("conflict check", "conflict check (other)"),
                         ("changed group", "relabelled into another group"),
                         ("mask duplicate", "mask duplicate check (after SAM)"),
                         ("shape check", "shape check (after SAM)"),
                         ("surface check", "surface check (after SAM)"),
                         ("billboard", "billboard check (fusion)"),
                         ("containment", "containment cleanup"),
                         ("superclass", "superclass-count cleanup")):
        if reason.startswith(prefix):
            return name
    return "not traced"


_GROUP_OF_CLASS: dict[str, str] = {}


def cls_group(cls: str) -> str | None:
    return _GROUP_OF_CLASS.get(cls)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--proposals", required=True)
    ap.add_argument("--export-groups", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--frames")
    ap.add_argument("--groups")
    ap.add_argument("--signals-as-lights", action="store_true")
    ap.add_argument("--min-side", type=float, default=24)
    ap.add_argument("--ontology", default=str(Path(__file__).resolve().parents[1] /
                                              "annotation_pipeline/models/ontology/traffic_ontology_v2.json"))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    from groups import pred_groups, primary_group

    for e in json.loads(Path(a.ontology).read_text())["classes"]:
        g = pred_groups(e["class_name"], e.get("super_category"))
        if g:
            _GROUP_OF_CLASS[e["class_name"]] = primary_group(g)
    gt = json.loads(Path(a.gt).read_text())
    frames = Path(a.frames).read_text().split() if a.frames else sorted(gt)
    only = set(a.groups.split(",")) if a.groups else None
    proposals = load(a.proposals, frames, a.signals_as_lights)
    export = load(a.export_groups, frames, a.signals_as_lights)
    res = analyse(a.run, proposals, export, gt, frames, a.min_side, only)
    for key, word in (("tp", "lost: "), ("fp", "removed: ")):
        fam = Counter()
        for c in res[key].values():
            for k, v in c.items():
                if k.startswith(word):
                    fam[family(k[len(word):])] += v
        print(f"== {'detector true positives lost' if key == 'tp' else 'detector false positives removed'}, by stage: "
              + ", ".join(f"{k} {v}" for k, v in fam.most_common()))
    for key, title in (("tp", "detector true positives"), ("fp", "detector false positives"),
                       ("added", "export boxes that are not detector boxes")):
        total = Counter()
        for c in res[key].values():
            total.update(c)
        print(f"== {title}, objects >= {a.min_side:g} px: " + ", ".join(f"{k} {v}" for k, v in total.most_common()))
        for g, c in res[key].items():
            print(f"  {g}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda x: -x[1])))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
