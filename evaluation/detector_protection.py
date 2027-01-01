"""Protection of confident detector boxes: the score per group above which a detector box is kept by the later checks.

  python evaluation/detector_protection.py thresholds --gt CHOICE_GT.json --pred DETECTOR.json \\
      [--target 0.92] [--min-boxes 20] [--min-side 24] --out PROTECT.json
  python evaluation/detector_protection.py simulate --losses LOSSES.json --export-groups EXPORT.json \\
      --protect PROTECT.json --out EXPORT_PROTECTED.json

``thresholds``: for each group, the lowest score s at which the detector's boxes with score >= s are at least
``--target`` precise (objects of at least ``--min-side`` px, scored as score_groups.py does), on the images given
(the images thresholds may be chosen on, never the judged ones). A group with fewer than ``--min-boxes`` boxes at or
above that score gets no threshold (no protection).

``simulate``: what the protection would have done in a finished run, from its saved outputs. LOSSES.json is the
output of stage_losses.py for the run (every detector box the run lost or removed, with its reason). Each such box
whose score reaches its group's threshold is put back into the export in its own group, and an export box on it
in another group (a relabel) is taken out. With ``--removals-only`` only boxes the run removed outright are put back
(see ``is_removal``); relabels stay as the run made them. Streetlight boxes used as lamp-head evidence are left
alone (they never were objects). The result is the export in group format, to be scored like any other.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "vistas"))
from proposal_sources import load  # noqa: E402
from score_groups import iou, match_frame  # noqa: E402


def thresholds(gt: dict, pred: dict, target: float, min_boxes: int, min_side: float) -> dict[str, float]:
    rows: dict[str, list[tuple[float, bool]]] = {}
    for fr, boxes in pred.items():
        pv, _, _ = match_frame(gt[fr]["boxes"], boxes, min_side, None)
        for b, v in zip(boxes, pv):
            if v in ("tp", "fp"):
                rows.setdefault(b["group"], []).append((b["score"], v == "tp"))
    out = {}
    for g, r in sorted(rows.items()):
        r.sort(key=lambda x: -x[0])
        tp = best = 0
        for k, (s, ok) in enumerate(r, 1):
            tp += ok
            if tp / k >= target and k >= min_boxes:
                best = s
        if best:
            out[g] = best
    return out


# the removal steps the pipeline's protection switch covers (the containment and superclass-count cleanups run
# before fusion, and the billboard check is part of fusion; they are not covered)
REMOVALS = ("mask duplicate check", "shape check drop", "surface check")


def is_removal(reason: str) -> bool:
    """A reason that removed the box outright (not a relabel, not a lamp head, not untraced)."""
    return reason.startswith(REMOVALS) or (reason.startswith("conflict check:") and "dropped" in reason)


def simulate(losses: dict, export: dict, protect: dict[str, float], removals_only: bool = False) -> tuple[dict, dict]:
    out = {fr: list(boxes) for fr, boxes in export.items()}
    counts = {"tp put back": 0, "fp put back": 0}
    for b in losses["boxes"]:
        if b["reason"].startswith("lamp-head") or b["group"] not in protect or b["score"] < protect[b["group"]]:
            continue
        if removals_only and not is_removal(b["reason"]):
            continue
        boxes = [e for e in out.get(b["frame"], []) if iou(e["bbox"], b["bbox"]) < 0.95]
        boxes.append({"group": b["group"], "bbox": b["bbox"], "score": b["score"], "cls": b["group"]})
        out[b["frame"]] = boxes
        counts[f"{b['kind']} put back"] += 1
    return out, counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("thresholds")
    t.add_argument("--gt", required=True)
    t.add_argument("--pred", required=True)
    t.add_argument("--target", type=float, default=0.92)
    t.add_argument("--min-boxes", type=int, default=20)
    t.add_argument("--min-side", type=float, default=24)
    t.add_argument("--out", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("--losses", required=True)
    s.add_argument("--export-groups", required=True)
    s.add_argument("--protect", required=True)
    s.add_argument("--removals-only", action="store_true", help="put back only boxes the run removed outright")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "thresholds":
        gt = json.loads(Path(a.gt).read_text())
        res = thresholds(gt, load(a.pred, sorted(gt), False), a.target, a.min_boxes, a.min_side)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps(res))
    else:
        export = json.loads(Path(a.export_groups).read_text())
        res, counts = simulate(json.loads(Path(a.losses).read_text()), export,
                               json.loads(Path(a.protect).read_text()), a.removals_only)
        Path(a.out).write_text(json.dumps(res))
        print(counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
