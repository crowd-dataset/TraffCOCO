"""
Order-swap ablation of the verification questions (pipeline/conflict_check.py),
replayed from the stored answers and judged against Vistas groups.

  python evaluation/vistas/order_ablation.py REPO gt.json "RUN/outputs/conflict_check/*.json" traffic_ontology_v2.json

For every two-order question on a box of a scored group (>= 24 px) it compares
the box's group under: no verification, the first order alone, the reversed
order alone, a change only when both orders agree, and the pipeline's actual
decision. A dropped box is right when Vistas has no object of a scored group
there; boxes mostly inside an ignore region are skipped. It also reports how
often, when the orders disagree, the answer is the option listed earlier.
"""
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]) / "evaluation" / "vistas"))
from groups import pred_groups  # noqa: E402

gt = json.load(open(sys.argv[2]))
sup = {e["class_name"]: e.get("super_category") for e in json.load(open(sys.argv[4]))["classes"]}
DROP = {"not_a_vehicle_or_person", "not_a_sign", "pole_without_lamp", "several_objects", "not_a_light"}


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def inside(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih / ((a[2] - a[0]) * (a[3] - a[1]) + 1e-9)


def judge(label, dropped, truth):
    """truth: GT group or None (no object of a scored group there)."""
    if dropped:
        return truth is None
    g = pred_groups(label, sup.get(label)) or set()
    return truth in g if truth else False


stats = defaultdict(Counter)
for f in glob.glob(sys.argv[3]):
    frame = Path(f).stem
    if frame not in gt:
        continue
    boxes = gt[frame]["boxes"]
    for r in json.load(open(f)):
        reps = r.get("replies") or []
        b = r["bbox"]
        if len(reps) != 2 or min(b[2] - b[0], b[3] - b[1]) < 24:
            continue
        before = r.get("label_before", r["label"])
        if not pred_groups(before, sup.get(before)):
            continue
        real = [x for x in boxes if x["group"] != "ignore"]
        best = max(real, key=lambda x: iou(b, x["bbox"]), default=None)
        if best is not None and iou(b, best["bbox"]) >= 0.5:
            truth = best["group"]
        elif any(inside(b, x["bbox"]) >= 0.5 for x in boxes if x["group"] == "ignore"):
            continue
        else:
            truth = None
        k = r["kind"]
        if k in ("competing_labels", "rider_type"):
            continue
        final_drop = r["action"].startswith("dropped")
        res = {"pipeline": judge(r["label"], final_drop, truth)}
        for name, a in (("first", reps[0]), ("reversed", reps[1])):
            if a in DROP:
                res[name] = judge(before, True, truth)
            elif a in r["candidates"]:
                res[name] = judge(a, False, truth)
            else:
                res[name] = judge(before, False, truth)
        agree = reps[0] == reps[1]
        keep_ok = judge(before, False, truth)
        changes = {"first": reps[0] in DROP or (reps[0] in r["candidates"] and reps[0] != before),
                   "reversed": reps[1] in DROP or (reps[1] in r["candidates"] and reps[1] != before)}
        changes["agree_only"] = agree and changes["first"]
        changes["pipeline"] = final_drop or r["label"] != before
        pos = [r["candidates"].index(x) if x in r["candidates"] else None for x in reps]
        if not agree and None not in pos:
            stats["bias"]["n"] += 1
            stats["bias"]["first_earlier"] += pos[0] < pos[1]
        res["none"] = keep_ok
        changes["none"] = False
        res["agree_only"] = res["first"] if agree else judge(before, False, truth)
        for kk in (k, "all"):
            s = stats[kk]
            s["n"] += 1
            s["agree"] += agree
            for name, ok in res.items():
                s[name] += ok
                if changes[name]:
                    s[name + "_chg"] += 1
                    s[name + "_chg_ok"] += ok
                if not agree:
                    s[name + "_dis"] += ok
            s["dis"] += not agree
b = stats.pop("bias")
print(f"disagreements between two listed options: {b['n']}; first-order answer listed earlier: "
      f"{100 * b['first_earlier'] / b['n']:.1f}% (50% without a position bias)")
for k, s in sorted(stats.items()):
    print(k, "changes (right/made):", "  ".join(f"{m} {s[m + '_chg_ok']}/{s[m + '_chg']}"
                                                for m in ("first", "reversed", "agree_only", "pipeline")))
    n, d = s["n"], max(s["dis"], 1)
    pols = ("none", "first", "reversed", "agree_only", "pipeline")
    right = " ".join(f"{m} {100 * s[m] / n:5.1f}" for m in pols)
    dis = " ".join(f"{m} {100 * s[m + '_dis'] / d:5.1f}" for m in pols[1:])
    print(f"{k:17s} n {n:5d} agree {100 * s['agree'] / n:5.1f}% | right: {right} | on {s['dis']} disagreements: {dis}")
