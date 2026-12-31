"""Check TraffCOCO fine types against the finer Mapillary Vistas v2 label names.

usage: finecheck.py gt.json out.json pred1.json [pred2.json ...]
Each prediction box ({group, cls, bbox}) is matched to the unused Vistas box of highest IoU (>= 0.5) in
the families below; the fine type is then right if the Vistas name is one it allows. Boxes whose
prediction makes no claim the family can test (an unreadable sign, a generic turn arrow) are skipped.
"""

import json
import sys
from collections import Counter, defaultdict

V = "object--traffic-light--"
FAMILIES = {
    # family: (Vistas name prefixes in it, {our fine/box name: allowed Vistas name suffixes})
    "signal type": (
        ["object--traffic-light--"],
        {
            "traffic_light": {V + "general-upright", V + "general-single", V + "general-horizontal", V + "other"},
            "pedestrian_signal": {V + "pedestrians"},
            "bicycle_signal": {V + "cyclists"},
        },
    ),
    "person or rider": (
        ["human--person--individual", "human--rider--"],
        {
            "pedestrian": {"human--person--individual"},
            "cyclist": {"human--rider--bicyclist"},
            "motorcyclist": {"human--rider--motorcyclist"},
        },
    ),
    "arrow direction": (
        ["marking--discrete--arrow--"],
        {
            "straight_arrow": {"marking--discrete--arrow--straight"},
            "left_turn_arrow": {"marking--discrete--arrow--left"},
            "right_turn_arrow": {"marking--discrete--arrow--right"},
            "straight_left_arrow": {"marking--discrete--arrow--split-left-or-straight"},
            "straight_right_arrow": {"marking--discrete--arrow--split-right-or-straight"},
            "u_turn_arrow": {"marking--discrete--arrow--other"},
            "left_right_arrow": {"marking--discrete--arrow--other"},
        },
    ),
    "sign kind": (
        [
            "object--traffic-sign--front",
            "object--traffic-sign--direction-front",
            "object--traffic-sign--information-parking",
            "object--traffic-sign--temporary-front",
        ],
        {
            "direction_sign": {"object--traffic-sign--direction-front"},
            "parking_sign": {"object--traffic-sign--information-parking"},
            "controlled_parking_zone_sign": {"object--traffic-sign--information-parking"},
            "temporary_sign": {"object--traffic-sign--temporary-front"},
            "regulatory_or_warning_sign": {"object--traffic-sign--front"},
        },
    ),
    "billboard or shop sign": (
        ["object--sign--advertisement", "object--banner", "object--sign--store"],
        {
            "billboard": {"object--sign--advertisement", "object--banner"},
            "shop_sign": {"object--sign--store"},
        },
    ),
    "truck or trailer": (
        ["object--vehicle--truck", "object--vehicle--trailer", "object--vehicle--caravan"],
        {
            "truck": {"object--vehicle--truck"},
        },
    ),
}

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from annotation_pipeline.models.ontology.ontology_v3 import load_ontology_v3  # noqa: E402

o = load_ontology_v3()
SIGN_REG = {
    "stop_sign",
    "yield_sign",
    "speed_limit_sign",
    "prohibitory_sign",
    "mandatory_sign",
    "priority_sign",
    "warning_sign",
    "information_sign",
    "variable_message_sign",
}


def claim(fam, cls):
    """The name our box claims inside a family, or None when it makes no testable claim."""
    fine, box = o.fine_type(cls), o.box_class(cls)
    rules = FAMILIES[fam][1]
    if fam == "sign kind":
        if fine in rules:
            return fine
        if box in rules:
            return box
        if box in SIGN_REG:
            return "regulatory_or_warning_sign"
        return None
    if fam == "signal type":
        return box if box in rules else None
    if fam == "person or rider":
        return box if box in rules else None
    if fam == "truck or trailer":
        return box if box in rules else None
    return fine if fine in rules else None


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def match_family(gt, pred, fam):
    """Greedy IoU >= 0.5 matching of the boxes that make a claim in the family to its Vistas boxes.

    Returns {frame: [right, matched]} and the confusion {claimed name: {Vistas name: count}}."""
    prefixes, rules = FAMILIES[fam]
    conf = defaultdict(Counter)
    per_frame = {}
    for fr, P in pred.items():
        if fr not in gt:
            continue
        G = [g for g in gt[fr]["boxes"] if any(g["name"].startswith(px) for px in prefixes)]
        used = set()
        cands = [(p, claim(fam, p["cls"])) for p in P]
        cands = [c for c in cands if c[1]]
        # greedy by IoU over all (pred, gt) pairs
        pairs = sorted(
            ((iou(p["bbox"], g["bbox"]), pi, gi) for pi, (p, _) in enumerate(cands) for gi, g in enumerate(G)),
            reverse=True,
        )
        taken = set()
        right = n = 0
        for v, pi, gi in pairs:
            if v < 0.5:
                break
            if pi in taken or gi in used:
                continue
            taken.add(pi)
            used.add(gi)
            c = cands[pi][1]
            name = G[gi]["name"]
            conf[c][name] += 1
            n += 1
            right += name in rules[c]
        per_frame[fr] = [right, n]
    return per_frame, conf


def main():
    gt = json.load(open(sys.argv[1]))
    pred = {}
    for p in sys.argv[3:]:
        pred.update(json.load(open(p)))
    res = {}
    for fam in FAMILIES:
        per_frame, conf = match_family(gt, pred, fam)
        n = sum(v[1] for v in per_frame.values())
        right = sum(v[0] for v in per_frame.values())
        res[fam] = {"matched": n, "right": right, "confusion": {k: dict(v) for k, v in conf.items()}}
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    for fam, r in res.items():
        print(f"\n## {fam}: {r['right']}/{r['matched']} = {100 * r['right'] / max(1, r['matched']):.1f}%")
        for c, row in sorted(r["confusion"].items(), key=lambda kv: -sum(kv[1].values())):
            tot = sum(row.values())
            ok = sum(v for k, v in row.items() if k in FAMILIES[fam][1][c])
            parts = ", ".join(f"{k.split('--')[-1]} {v}" for k, v in sorted(row.items(), key=lambda kv: -kv[1]))
            print(f"   {c:28s} {ok:5d}/{tot:<5d} {100 * ok / tot:5.1f}%   [{parts}]")


if __name__ == "__main__":
    main()
