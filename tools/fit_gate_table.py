"""
Fit the cut-off table of the high-precision gate (``tools/quality_gate.py``).

  python -m tools.fit_gate_table --gt gt.json --rows rows.json --out table.json \
         --fitted-on "200 Mapillary Vistas v2.0 validation images, ..." [--min-sides 0,16,24,32]
         [--targets 0.8,0.85,0.9,0.91,0.92,0.93,0.95] [--min-rows 40] [--ontology ...]

``rows.json`` is written by ``tools/gate_rows.py`` (or a bare list of its rows). A key of the table is
``<group>|<source>``: the group of the class (tools.quality_gate.box_group) and the source of the box (matched /
added / grnd); keys with fewer than ``--min-rows`` rows at a minimum side share one ``rare|<source>`` key. A value is
the lowest detector confidence a box of that key needs (0 keeps all, null drops all).

How a table is fitted for a target precision:

1. Per key, the share of right boxes is made monotone in the detector confidence (pool adjacent violators over the
   boxes sorted by confidence) and every block is shrunk towards the key's own share with a weight of 10 boxes; the
   key's share is in turn shrunk towards the share of all boxes. A key without detector confidence (grounding only)
   is one block.
2. All boxes are sorted by the shrunk share of their block, best first; going down this list box by box, the cut is
   the lowest share at which the boxes so far are still right at least at the target rate. The cut moves box by box,
   not block by block, so a block whose first box still keeps the rate at the target passes whole and the fitted
   precision can end a little below the target (the cross-validated precision shows how much).
3. Per key, the cut-off is the lowest confidence of the first block whose share reaches the cut (0 when that is the
   key's first block, null when no block reaches it).

Minimum sides follow the COCO area-range rule: a box matched to a smaller object and an unmatched smaller box are
left out, and recall counts only objects at least that large. Next to each table the file records the precision and
recall of 5-fold cross-validation over images (folds from a shuffle with seed 0; the table fitted on four folds
and applied to the fifth).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from tools.quality_gate import DEFAULT_ONTOLOGY, gate_key

PRIOR = 10
TARGETS = "0.8,0.85,0.9,0.91,0.92,0.93,0.95"


def side(b: list[float]) -> float:
    return min(b[2] - b[0], b[3] - b[1])


def is_tp(r: dict) -> bool:
    return r["r"] == "TP"


def fit(rows: list[dict], key: Callable[[dict], str], target: float) -> dict[str, float | None]:
    """The cut-off table that keeps the boxes of ``rows`` right at least at ``target``."""

    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[key(r)].append(r)
    overall = sum(map(is_tp, rows)) / len(rows)
    curves: dict[str, list[tuple[float | None, float, list[dict]]]] = {}
    for k, boxes in by.items():
        base = (sum(map(is_tp, boxes)) + PRIOR * overall) / (len(boxes) + PRIOR)
        if boxes[0]["conf"] is None:
            curves[k] = [(None, base, boxes)]
            continue
        blocks: list[list[Any]] = []
        for r in sorted(boxes, key=lambda r: r["conf"]):
            blocks.append([float(is_tp(r)), 1, [r]])
            while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
                last = blocks.pop()
                blocks[-1][0] += last[0]
                blocks[-1][1] += last[1]
                blocks[-1][2] += last[2]
        curves[k] = [(b[2][0]["conf"], (b[0] + PRIOR * base) / (b[1] + PRIOR), b[2]) for b in blocks]
    ranked = sorted(((p, is_tp(r)) for c in curves.values() for _, p, members in c for r in members), reverse=True)
    tp = n = 0
    cut = float("inf")
    for p, right in ranked:
        tp += right
        n += 1
        if tp / n >= target:
            cut = p
    table: dict[str, float | None] = {}
    for k, c in curves.items():
        ok = [low for low, p, _ in c if p >= cut]
        table[k] = None if not ok else (0.0 if ok[0] is None or ok[0] == c[0][0] else round(ok[0], 3))
    return table


def apply(rows: list[dict], key: Callable[[dict], str], table: dict[str, float | None]) -> list[dict]:
    kept = []
    for r in rows:
        t = table.get(key(r), 0.0)
        if t is None or (t and (r["conf"] or 0) < t):
            continue
        kept.append(r)
    return kept


def fit_all(gt: dict, all_rows: list[dict], ontology: dict, min_sides: list[str], targets: list[str],
            fitted_on: str, min_rows: int = 40, log: Callable[[str], None] = print) -> dict:
    sup = {e["class_name"]: e.get("super_category") for e in ontology["classes"]}
    frames = sorted(gt)
    fits = {}
    for ms_text in min_sides:
        ms = float(ms_text)
        rows = [r for r in all_rows if (r["gside"] >= ms if is_tp(r) else side(r["bbox"]) >= ms)]
        objects = {f: sum(1 for b in gt[f]["boxes"] if b["group"] != "ignore" and side(b["bbox"]) >= ms)
                   for f in frames}
        counts = Counter(gate_key(r["cls"], sup.get(r["cls"]), r["src"], set()) for r in rows)
        rare = {k for k, v in counts.items() if v < min_rows}

        def key(r: dict, rare: set = rare) -> str:
            return gate_key(r["cls"], sup.get(r["cls"]), r["src"], rare)

        def pr(kept: list[dict]) -> tuple[float, float, float]:
            tp = sum(map(is_tp, kept))
            p = tp / len(kept) if kept else 0.0
            rc = tp / sum(objects.values())
            return p, rc, (2 * p * rc / (p + rc) if p + rc else 0.0)

        shuffled = list(frames)
        random.seed(0)
        random.shuffle(shuffled)
        folds = [set(shuffled[i::5]) for i in range(5)]
        p, rc, f1 = pr(rows)
        log(f"min side {ms}: all boxes P {p:.1%} R {rc:.1%} F1 {f1:.3f}")
        tables = {}
        for t_text in targets:
            target = float(t_text)
            kept = []
            for test in folds:
                table = fit([r for r in rows if r["fr"] not in test], key, target)
                kept += apply([r for r in rows if r["fr"] in test], key, table)
            p, rc, f1 = pr(kept)
            tables[str(target)] = {"table": fit(rows, key, target), "cv_precision": round(p, 3),
                                   "cv_recall": round(rc, 3)}
            log(f"min side {ms}, target {target}: cross-validated P {p:.1%} R {rc:.1%} F1 {f1:.3f}")
        fits[ms_text] = {"fitted_on": fitted_on, "rare_groups": sorted(rare), "targets": tables}
    return {"fits": fits}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--rows", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--fitted-on", required=True, help="what the rows come from, written into the table")
    ap.add_argument("--ontology", type=Path, default=DEFAULT_ONTOLOGY)
    ap.add_argument("--min-sides", default="0,16,24,32")
    ap.add_argument("--targets", default=TARGETS)
    ap.add_argument("--min-rows", type=int, default=40, help="keys with fewer rows share one rare key")
    a = ap.parse_args(argv)
    data = json.loads(a.rows.read_text())
    rows = data["rows"] if isinstance(data, dict) else data
    gt = json.loads(a.gt.read_text())
    res = fit_all(gt, rows, json.loads(a.ontology.read_text()), a.min_sides.split(","), a.targets.split(","),
                  a.fitted_on, a.min_rows)
    a.out.write_text(json.dumps(res, indent=1, sort_keys=True))
    print(f"written: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
