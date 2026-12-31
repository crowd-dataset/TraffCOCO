"""
Compare box sources for the pipeline's detector proposals, alone and in unions, on a choice set and a report set.

Each source is a prediction file in group format ({frame: [{group, bbox, score}]}, evaluation/vistas/
score_groups.py). For every source that is not fixed, one score threshold per group is chosen on the choice set
only (best F1 for objects of at least --min-side px; ties go to the higher threshold; a group whose best F1 is 0
is dropped). A fixed source (the pipeline's present proposals, whose thresholds are already set) is taken as it
is. A source named with --alone is scored only by itself (such as one detector of a fixed source). A union pools
the boxes of its sources after their thresholds; boxes of one group that overlap a box with a higher score by
IoU >= 0.5 are dropped. "best per group" takes, for each group, the source or union with the best
F1 on the choice set. Everything chosen on the choice set is then applied unchanged to the report set.

For every source and union: P, R and F1 overall and per group, and the F1 difference from the reference source
with a 95% interval from a paired bootstrap over frames (the same resampled frames for both).

  python evaluation/proposal_sources.py --choice-gt vdev/gt.json --report-gt idev/gt.json \\
      --source present=present_vdev.json,present_idev.json --fixed present \\
      --source trained=trained_vdev.json,trained_idev.json --source yoloe=yoloe_vdev.json,yoloe_idev.json \\
      --report-groups car,truck,...  --report-signals-as-lights --out results.json > results.txt

Frames of the ground truth without predictions count as frames without boxes (all their objects are misses).
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "vistas"))
from score_groups import f, iou, match_frame  # noqa: E402

THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DROPPED = 2.0  # a threshold no score reaches


def load(path: str, frames: list[str], signals_as_lights: bool) -> dict[str, list[dict]]:
    pred = json.loads(Path(path).read_text())
    out = {}
    for fr in frames:
        boxes = [dict(b, score=float(b.get("score", 1.0))) for b in pred.get(fr, [])]
        if signals_as_lights:
            boxes = [dict(b, group="traffic_light") if b["group"] == "ped_bike_signal" else b for b in boxes]
        out[fr] = sorted(boxes, key=lambda b: -b["score"])
    return out


def counts(gt: dict, pred: dict, min_side: float, only: set | None) -> dict[str, dict[str, Counter]]:
    """{frame: {"tp"|"fp"|"fn": Counter(group)}}."""
    res = {}
    for fr, boxes in pred.items():
        pv, real, gv = match_frame(gt[fr]["boxes"], boxes, min_side, only)
        c = {"tp": Counter(), "fp": Counter(), "fn": Counter()}
        for b, v in zip(boxes, pv):
            if v:
                c[v][b["group"]] += 1
        for g, v in zip(real, gv):
            if v == "fn":
                c["fn"][g["group"]] += 1
        res[fr] = c
    return res


def totals(per_frame: dict, frames: list[str] | None = None, group: str | None = None) -> tuple[int, int, int]:
    t = fp = fn = 0
    for fr in (frames if frames is not None else per_frame):
        c = per_frame[fr]
        if group is None:
            t, fp, fn = t + sum(c["tp"].values()), fp + sum(c["fp"].values()), fn + sum(c["fn"].values())
        else:
            t, fp, fn = t + c["tp"][group], fp + c["fp"][group], fn + c["fn"][group]
    return t, fp, fn


def apply_thresholds(pred: dict, thr: dict[str, float]) -> dict:
    return {fr: [b for b in boxes if b["score"] >= thr.get(b["group"], DROPPED)] for fr, boxes in pred.items()}


def choose_thresholds(gt: dict, pred: dict, min_side: float, only: set | None) -> dict[str, float]:
    groups = sorted({b["group"] for boxes in pred.values() for b in boxes})
    best: dict[str, tuple[float, float]] = {}
    for t in THRESHOLDS:
        per = counts(gt, apply_thresholds(pred, {g: t for g in groups}), min_side, only)
        for g in groups:
            f1 = f(*totals(per, group=g))[2]
            if g not in best or f1 >= best[g][1]:
                best[g] = (t, f1)
    return {g: (t if f1 > 0 else DROPPED) for g, (t, f1) in best.items()}


def union(preds: list[dict]) -> dict:
    out = {}
    for fr in preds[0]:
        pooled = sorted((b for p in preds for b in p[fr]), key=lambda b: -b["score"])
        kept: list[dict] = []
        for b in pooled:
            if not any(k["group"] == b["group"] and iou(k["bbox"], b["bbox"]) >= 0.5 for k in kept):
                kept.append(b)
        out[fr] = kept
    return out


def bootstrap(per_a: dict, per_b: dict, frames: list[str], n: int, seed: int) -> tuple[float, float, float]:
    """F1(a) - F1(b), with a 95% interval over frames resampled with replacement."""
    rng = random.Random(seed)
    ta = [totals(per_a, [fr]) for fr in frames]
    tb = [totals(per_b, [fr]) for fr in frames]

    def f1(rows: list[tuple[int, int, int]], idx) -> float:
        return f(sum(rows[i][0] for i in idx), sum(rows[i][1] for i in idx), sum(rows[i][2] for i in idx))[2]

    every = range(len(frames))
    diff = f1(ta, every) - f1(tb, every)
    ds = []
    for _ in range(n):
        s = [rng.randrange(len(frames)) for _ in frames]
        ds.append(f1(ta, s) - f1(tb, s))
    ds.sort()
    return diff, ds[int(0.025 * n)], ds[int(0.975 * n) - 1]


def report(name: str, per: dict, ref: dict | None, frames: list[str], n: int, seed: int) -> dict:
    t, fp, fn = totals(per)
    p, r, f1 = f(t, fp, fn)
    row = {"P": p, "R": r, "F1": f1, "TP": t, "FP": fp, "FN": fn, "groups": {}}
    groups = sorted({g for c in per.values() for k in ("tp", "fn", "fp") for g in c[k]})
    for g in groups:
        gt_, gfp, gfn = totals(per, group=g)
        gp, gr, gf = f(gt_, gfp, gfn)
        row["groups"][g] = {"P": gp, "R": gr, "F1": gf, "TP": gt_, "FP": gfp, "FN": gfn}
    if ref is not None:
        row["minus_reference"] = bootstrap(per, ref, frames, n, seed)
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--choice-gt", required=True)
    ap.add_argument("--report-gt", required=True)
    ap.add_argument("--source", action="append", required=True, help="NAME=CHOICE_FILE,REPORT_FILE (repeatable)")
    ap.add_argument("--fixed", action="append", default=[], help="a source taken as it is (no thresholds chosen)")
    ap.add_argument("--alone", action="append", default=[], help="a source scored alone, left out of the unions")
    ap.add_argument("--reference", default=None, help="source the differences are taken from (default: first)")
    ap.add_argument("--min-side", type=float, default=24)
    ap.add_argument("--choice-groups", default=None)
    ap.add_argument("--report-groups", default=None)
    ap.add_argument("--choice-signals-as-lights", action="store_true")
    ap.add_argument("--report-signals-as-lights", action="store_true")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    sets = {}
    for key in ("choice", "report"):
        gt = json.loads(Path(getattr(a, f"{key}_gt")).read_text())
        only = set(getattr(a, f"{key}_groups").split(",")) if getattr(a, f"{key}_groups") else None
        sets[key] = {"gt": gt, "frames": sorted(gt), "only": only}
    names, files = [], {}
    for s in a.source:
        name, paths = s.split("=", 1)
        choice, rep = paths.split(",")
        names.append(name)
        files[name] = {"choice": choice, "report": rep}
    ref = a.reference or names[0]
    preds = {key: {nm: load(files[nm][key], sets[key]["frames"], getattr(a, f"{key}_signals_as_lights"))
                   for nm in names} for key in sets}

    cs = sets["choice"]
    thresholds = {nm: None if nm in a.fixed else
                  choose_thresholds(cs["gt"], preds["choice"][nm], a.min_side, cs["only"]) for nm in names}
    arms: dict[str, list[str]] = {nm: [nm] for nm in names}
    pooled = [nm for nm in names if nm not in a.alone]
    for k in range(2, len(pooled) + 1):
        for combo in itertools.combinations(pooled, k):
            arms[" + ".join(combo)] = list(combo)

    def arm_preds(key: str, members: list[str]) -> dict:
        ps = [preds[key][m] if thresholds[m] is None else apply_thresholds(preds[key][m], thresholds[m])
              for m in members]
        return ps[0] if len(ps) == 1 else union(ps)

    per = {key: {arm: counts(sets[key]["gt"], arm_preds(key, m), a.min_side, sets[key]["only"])
                 for arm, m in arms.items()} for key in sets}
    # best per group, chosen on the choice set
    groups = sorted({g for c in per["choice"][ref].values() for k in ("tp", "fn") for g in c[k]})
    pick = {}
    for g in groups:
        scored = [(f(*totals(per["choice"][arm], group=g))[2], -len(m), arm) for arm, m in arms.items()]
        pick[g] = max(scored)[2]
    for key in sets:
        per[key]["best per group"] = {
            fr: {v: Counter({g: c for g, c in per[key][ref][fr][v].items() if g not in pick}) +
                 sum((Counter({g: per[key][pick[g]][fr][v][g]}) for g in pick), Counter())
                 for v in ("tp", "fp", "fn")}
            for fr in sets[key]["frames"]}
    # boxes of groups that no ground truth has (fp only) come from the reference source in "best per group"

    results = {"thresholds": thresholds, "best_per_group": pick, "min_side": a.min_side, "reference": ref,
               "choice": {}, "report": {}}
    for key in sets:
        for arm in per[key]:
            results[key][arm] = report(arm, per[key][arm], None if arm == ref else per[key][ref],
                                       sets[key]["frames"], a.n, a.seed)
    Path(a.out).write_text(json.dumps(results, indent=1))

    titles = (("choice", "choice set (thresholds and picks made here)"),
              ("report", "report set (no choice made here)"))
    for key, title in titles:
        print(f"== {title}: {len(sets[key]['frames'])} frames, objects >= {a.min_side:g} px")
        for arm, row in results[key].items():
            d = row.get("minus_reference")
            extra = f"  minus {ref}: {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]" if d else ""
            print(f"{arm:32s} P {row['P']:.1%} R {row['R']:.1%} F1 {row['F1']:.4f} "
                  f"(TP {row['TP']} FP {row['FP']} FN {row['FN']}){extra}")
        print("  per group (P/R/F1, TP FP FN):")
        for arm, row in results[key].items():
            print(f"  {arm}: " + "; ".join(f"{g} {v['P']:.0%}/{v['R']:.0%}/{v['F1']:.2f} {v['TP']} {v['FP']} {v['FN']}"
                                           for g, v in row["groups"].items()))
    print("== thresholds chosen on the choice set:", json.dumps(thresholds))
    print("== best per group (choice set):", json.dumps(pick))
    return 0


if __name__ == "__main__":
    sys.exit(main())
