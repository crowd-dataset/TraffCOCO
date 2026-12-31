"""Write the boxes of one arm of evaluation/proposal_sources.py as a file the pipeline can take as proposals.

usage: compose_proposals.py RESULTS.json --arm "best per group" | trained | ... --source NAME=FILE ...
                            [--frames FRAMES.txt] --out OUT.json

RESULTS.json is the output of proposal_sources.py, which holds the thresholds per source and group and the
picks of "best per group", all chosen on its choice set. The prediction files of the sources (group format, for
the images to compose) are given again with --source. For an arm that is one source, its boxes above that
source's thresholds are written; for a union, the union as proposal_sources.py forms it; for "best per group",
each group takes only the boxes of the source or union picked for it, so a group's boxes never come from another
source. Each box keeps its group, bbox and score, gets "source" (the arm it came from) and, when its source gave
an ontology class (the present proposals' "cls"), that class as "class_name".

The output is in group format ({frame: [{group, bbox, score, source, class_name?}]}): scored by score_groups.py it
gives the arm's figures, and the pipeline reads it with detector_proposals.detectors ["precomputed"].
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from proposal_sources import apply_thresholds, union  # noqa: E402


def arm_boxes(preds: dict[str, dict], thresholds: dict, members: list[str]) -> dict[str, list[dict]]:
    ps = []
    for m in members:
        p = preds[m] if thresholds.get(m) is None else apply_thresholds(preds[m], thresholds[m])
        ps.append({fr: [dict(b, source=m) for b in boxes] for fr, boxes in p.items()})
    return ps[0] if len(ps) == 1 else union(ps)


def compose(preds: dict[str, dict], thresholds: dict, arm: str, pick: dict[str, str]) -> dict[str, list[dict]]:
    if arm != "best per group":
        out = arm_boxes(preds, thresholds, arm.split(" + "))
    else:
        by_arm = {a: arm_boxes(preds, thresholds, a.split(" + ")) for a in sorted(set(pick.values()))}
        frames = next(iter(preds.values()))
        out = {fr: sorted((b for g, a in pick.items() for b in by_arm[a][fr] if b["group"] == g),
                          key=lambda b: -b["score"]) for fr in frames}
    for boxes in out.values():
        for b in boxes:
            cls = b.pop("cls", None)
            if b["source"] in ("present", "yolo26x", "mask2former") and cls:
                b["class_name"] = cls
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--source", action="append", required=True, help="NAME=FILE (repeatable)")
    ap.add_argument("--frames", help="file listing the frame stems to write (default: all of the first source)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = json.loads(Path(a.results).read_text())
    files = dict(s.split("=", 1) for s in a.source)
    raw = {n: json.loads(Path(f).read_text()) for n, f in files.items()}
    frames = (Path(a.frames).read_text().split() if a.frames else sorted(next(iter(raw.values()))))
    preds = {n: {fr: sorted(({**b, "score": float(b.get("score", 1.0))} for b in d.get(fr, [])),
                            key=lambda b: -b["score"]) for fr in frames} for n, d in raw.items()}
    out = compose(preds, res["thresholds"], a.arm, res["best_per_group"])
    Path(a.out).write_text(json.dumps(out))
    print(f"{a.arm}: {sum(len(v) for v in out.values())} boxes on {len(out)} frames -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
