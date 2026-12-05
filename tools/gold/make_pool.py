"""
Build the pool of proposed boxes that gold annotators judge (plan handbook section 9).

For each frame it merges the boxes of the teacher's full export, of the two
detectors (tools/supervised_baselines.py) and of one open-vocabulary baseline
(tools/baseline_detectors.py). Detector and baseline boxes count from a score
of 0.15. Within one gold kind, proposals with an IoU of 0.6 or more are one
item: the teacher's box is kept if there is one, otherwise the higher-scored
box, and every system that proposed it is recorded. Then 5% planted items are
added: half boxes of a typical size on background (IoU under 0.1 with every
pooled box), half real pooled boxes with their kind swapped. The result is the
gold file of handbook section 9 with empty verdicts.

Text attributes the teacher proposes (text, language, meaning) are kept only
on traffic signs, and anything about number plates is dropped (decision of
2026-12-05; ``clean_attributes``). When one system proposed two boxes of one
kind on the same object, both are kept in the item's ``sources`` and the second
is flagged ``duplicate``; ``system_boxes`` gives every box of a system with the
verdict it earns, counting such a duplicate as wrong.

  python tools/gold/make_pool.py --name gold_pilot_v1 \
      --teacher RUN/outputs/COCO_FORMAT/annotations/instances_final.json \
      --proposals yolo=yolo.json m2f=m2f.json yoloworld=yw.json [--meta frames.csv] [--frames list.txt] \
      --teacher-version <tag or commit> --out dataset/gold/gold_pilot_v1.json

Proposal files are in the group format of evaluation/vistas/score_groups.py
({frame: [{group, bbox, score, cls}]}, boxes x1, y1, x2, y2). The teacher file
is a COCO export with fine-class categories or with v3 box classes and
``attributes.fine_type``. ``--meta`` is a CSV or JSON list with one row per
frame (frame, video, second, country, iso3, continent, night, width, height).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "vistas"))

from annotation_pipeline.models.ontology.ontology_v3 import load_ontology_v3  # noqa: E402
from groups import pred_groups, primary_group  # noqa: E402

MIN_SCORE = 0.15
MERGE_IOU = 0.6
PLANT_RATE = 0.05
BACKGROUND_IOU = 0.1

# Gold kind -> (scoring groups it may be scored in, the default group, a typical fine class).
KINDS = {
    "car-like vehicle": ({"car"}, "car", "car"),
    "truck": ({"truck"}, "truck", "truck"),
    "bus": ({"bus"}, "bus", "city_bus"),
    "motorcycle or scooter": ({"motorcycle"}, "motorcycle", "motorcycle"),
    "bicycle": ({"bicycle"}, "bicycle", "bicycle"),
    "other vehicle": ({"other_vehicle", "tram"}, "other_vehicle", "auto_rickshaw"),
    "pedestrian": ({"person"}, "person", "pedestrian"),
    "rider": ({"rider"}, "rider", "motorcyclist"),
    "vehicle traffic light": ({"traffic_light"}, "traffic_light", "traffic_light_3_phase"),
    "pedestrian or bicycle signal": ({"ped_bike_signal"}, "ped_bike_signal", "pedestrian_signal"),
    "traffic sign": ({"traffic_sign"}, "traffic_sign", "guide_information_sign"),
    "shop sign or billboard": ({"commercial_sign"}, "commercial_sign", "shop_sign"),
    "streetlight": ({"streetlight"}, "streetlight", "streetlight"),
    "crossing marking": ({"crosswalk"}, "crosswalk", "zebra_crossing"),
    "other road marking": ({"arrow", "stop_line", "give_way"}, None, "straight_arrow"),
    "cone, barrier, bollard or post": ({"traffic_cone", "temp_barrier"}, None, "traffic_cone"),
    "other infrastructure": ({"manhole", "parking_meter", "camera"}, None, "manhole_cover"),
    "animal": ({"animal"}, "animal", "cow_on_road"),
}

# v3 box class -> gold kind. Fine classes listed in FINE_KIND override it.
BOX_KIND = {
    "pedestrian": "pedestrian", "traffic_worker": "pedestrian", "cyclist": "rider", "motorcyclist": "rider",
    "car": "car-like vehicle", "van": "car-like vehicle", "pickup_truck": "car-like vehicle",
    "emergency_vehicle": "car-like vehicle", "minibus": "bus", "bus": "bus", "truck": "truck",
    "motorcycle": "motorcycle or scooter", "bicycle": "bicycle", "three_wheeler": "other vehicle",
    "pedal_rickshaw": "other vehicle", "tram": "other vehicle", "cart": "other vehicle",
    "traffic_light": "vehicle traffic light", "pedestrian_signal": "pedestrian or bicycle signal",
    "bicycle_signal": "pedestrian or bicycle signal", "public_transport_signal": "vehicle traffic light",
    "railway_signal": "vehicle traffic light", "warning_beacon": "vehicle traffic light",
    "countdown_display": "vehicle traffic light", "crosswalk": "crossing marking",
    "stop_line": "other road marking", "give_way_line": "other road marking", "arrow_marking": "other road marking",
    "symbol_marking": "other road marking", "raised_pavement_marker": "other road marking",
    "streetlight": "streetlight", "bollard": "cone, barrier, bollard or post",
    "delineator_post": "cone, barrier, bollard or post", "traffic_cone": "cone, barrier, bollard or post",
    "temporary_barrier": "cone, barrier, bollard or post", "guardrail": "other infrastructure",
    "road_median": "other infrastructure", "crash_cushion": "other infrastructure", "bus_stop": "other infrastructure",
    "toll_facility": "other infrastructure", "road_mirror": "other infrastructure",
    "emergency_phone": "other infrastructure", "parking_meter": "other infrastructure",
    "manhole_cover": "other infrastructure", "traffic_camera": "other infrastructure",
    "billboard": "shop sign or billboard", "shop_sign": "shop sign or billboard", "animal": "animal",
}
SIGN_BOXES = {
    "stop_sign", "yield_sign", "speed_limit_sign", "prohibitory_sign", "mandatory_sign", "priority_sign",
    "warning_sign", "information_sign", "direction_sign", "variable_message_sign", "temporary_sign",
    "unreadable_traffic_sign",
}
BOX_KIND.update({b: "traffic sign" for b in SIGN_BOXES})
FINE_KIND = {"fire_truck": "truck", "tricycle_ph": "other vehicle"}

# Attributes that hold text: recorded only for traffic signs (Shadab, 2026-12-05). Number plates are never read.
TEXT_KEYS = {"text", "has_text", "language", "meaning"}

# Scoring group (evaluation/vistas/groups.py) -> gold kind, for detector and baseline boxes.
GROUP_KIND = {g: k for k, (gs, _, _) in KINDS.items() for g in gs}

# Values of the 'which' or 'subtype' attribute that name a scoring group.
WHICH_GROUP = {
    "arrow": "arrow", "stop_line": "stop_line", "give_way": "give_way", "give_way_line": "give_way",
    "cone": "traffic_cone", "traffic_cone": "traffic_cone", "barrier": "temp_barrier", "temp_barrier": "temp_barrier",
    "manhole": "manhole", "manhole_cover": "manhole", "parking_meter": "parking_meter", "camera": "camera",
    "traffic_camera": "camera", "tram": "tram", "train": "tram",
}

# Kinds a swapped planted box may take: a plausible confusion, not an absurd one.
FAMILIES = [
    ["car-like vehicle", "truck", "bus", "other vehicle"],
    ["motorcycle or scooter", "bicycle", "other vehicle"],
    ["pedestrian", "rider"],
    ["vehicle traffic light", "pedestrian or bicycle signal", "traffic sign", "shop sign or billboard", "streetlight"],
    ["crossing marking", "other road marking"],
    ["cone, barrier, bollard or post", "other infrastructure", "streetlight"],
    ["animal", "pedestrian"],
]


def frame_key(name: str) -> str:
    return re.sub(r"\.(png|jpe?g)$", "", Path(str(name)).name, flags=re.I)


def iou(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def kind_of_fine(fine: str, ontology) -> str | None:
    """Gold kind of a fine ontology class (None for surface-only or unknown names)."""
    fine = ontology.fine_type(fine)
    if fine in FINE_KIND:
        return FINE_KIND[fine]
    return BOX_KIND.get(ontology.box_class(fine) or "")


def clean_attributes(kind: str | None, attrs: dict | None) -> dict:
    """Attributes allowed on an object of this kind: text only on traffic signs, nothing about number plates."""
    return {k: v for k, v in (attrs or {}).items()
            if "plate" not in k.lower() and (kind == "traffic sign" or k not in TEXT_KEYS)}


def _key(name) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def group_of(kind: str, cls: str | None = None, which: str | None = None) -> str | None:
    """Scoring group of an object of this kind: from the annotator's subtype ('which'/'subtype') if it names
    one, else from the fine class when that fits the kind, else the kind's default (None if it has none)."""
    allowed, default, _ = KINDS[kind]
    for name in (which, cls):
        if not name:
            continue
        key = _key(name)
        if WHICH_GROUP.get(key) in allowed:
            return WHICH_GROUP[key]
        if key in allowed:
            return key
        g = pred_groups(key, None) & allowed
        if g:
            return primary_group(g)
    return default


def read_teacher(path: Path, ontology) -> tuple[list[dict], dict, dict]:
    coco = json.loads(path.read_text())
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    images = {i["id"]: i for i in coco["images"]}
    sizes = {frame_key(i["file_name"]): (i.get("width"), i.get("height")) for i in images.values()}
    props, skipped = [], {}
    for a in coco["annotations"]:
        fine = ontology.fine_type((a.get("attributes") or {}).get("fine_type") or cat[a["category_id"]])
        kind = kind_of_fine(fine, ontology)
        if kind is None:
            skipped[fine] = skipped.get(fine, 0) + 1
            continue
        x, y, w, h = a["bbox"]
        attrs = clean_attributes(kind, {k: v for k, v in (a.get("attributes") or {}).items() if k != "fine_type"})
        score = a.get("score", a.get("detector_confidence", a.get("scene_confidence", 1.0)))
        props.append({
            "frame": frame_key(images[a["image_id"]]["file_name"]), "bbox": [x, y, x + w, y + h], "kind": kind,
            "cls": fine, "score": float(score if score is not None else 1.0), "system": "teacher",
            "ref": a.get("id"), "attributes": attrs,
        })
    return props, sizes, skipped


def read_proposals(name: str, path: Path, min_score: float) -> list[dict]:
    props = []
    for frame, boxes in json.loads(path.read_text()).items():
        for b in boxes:
            kind = GROUP_KIND.get(b.get("group"))
            score = float(b.get("score", 1.0))
            if kind is None or score < min_score:
                continue
            props.append({"frame": frame_key(frame), "bbox": [float(v) for v in b["bbox"]], "kind": kind,
                          "cls": b["group"], "score": score, "system": name, "ref": b.get("cls"), "attributes": {}})
    return props


def merge(props: list[dict], merge_iou: float = MERGE_IOU) -> list[dict]:
    """One item per object and kind: the teacher's box first, then by score."""
    items: list[dict] = []
    per_kind: dict[tuple[str, str], list[dict]] = {}
    for p in sorted(props, key=lambda p: (p["frame"], p["system"] != "teacher", -p["score"])):
        best, best_iou = None, merge_iou
        for it in per_kind.get((p["frame"], p["kind"]), []):
            v = iou(it["bbox"], p["bbox"])
            if v >= best_iou:
                best, best_iou = it, v
        src = {"system": p["system"], "class": p["cls"], "score": round(p["score"], 4),
               "bbox": [round(v, 1) for v in p["bbox"]], "ref": p["ref"]}
        if best is not None:
            if p["system"] in best["proposed_by"]:
                src["duplicate"] = True  # a second box of the same system on the same object
            else:
                best["proposed_by"].append(p["system"])
            best["sources"].append(src)
            continue
        items.append({
            "frame": p["frame"], "bbox": [round(v, 1) for v in p["bbox"]], "proposed_kind": p["kind"],
            "proposed_class": p["cls"], "proposed_by": [p["system"]], "proposed_score": round(p["score"], 4),
            "proposed_attributes": p["attributes"], "planted": False, "sources": [src],
        })
        per_kind.setdefault((p["frame"], p["kind"]), []).append(items[-1])
    return items


def plant(items: list[dict], sizes: dict, rate: float, rng: random.Random) -> list[dict]:
    """Planted items: half on background, half real boxes with another kind."""
    real = [it for it in items if not it["planted"]]
    n = round(rate * len(real))
    if rate > 0 and real and n == 0:
        n = 1
    n_bg = n // 2
    out: list[dict] = []
    by_frame: dict[str, list[list[float]]] = {}
    for it in real:
        by_frame.setdefault(it["frame"], []).append(it["bbox"])

    def planted(base, bbox, kind, how):
        return {
            "frame": base["frame"], "bbox": [round(v, 1) for v in bbox], "proposed_kind": kind,
            "proposed_class": KINDS[kind][2] if kind != base["proposed_kind"] else base["proposed_class"],
            "proposed_by": list(base["proposed_by"]), "proposed_score": base["proposed_score"],
            "proposed_attributes": {}, "planted": True, "sources": [{"system": "planted", "how": how}],
        }

    tries = 0
    while len(out) < n_bg and tries < 200 * max(1, n_bg):
        tries += 1
        base = rng.choice(real)
        W, H = sizes.get(base["frame"], (None, None))
        x1, y1, x2, y2 = base["bbox"]
        w, h = x2 - x1, y2 - y1
        if not W or not H or w >= W or h >= H:
            continue
        x, y = rng.uniform(0, W - w), rng.uniform(0, H - h)
        box = [x, y, x + w, y + h]
        if all(iou(box, b) < BACKGROUND_IOU for b in by_frame[base["frame"]]):
            out.append(planted(base, box, base["proposed_kind"], "background"))
            by_frame[base["frame"]].append(box)
    for base in rng.sample(real, min(len(real), n - len(out))):
        fam = [k for f in FAMILIES if base["proposed_kind"] in f for k in f if k != base["proposed_kind"]]
        kind = rng.choice(sorted(set(fam)) or [k for k in KINDS if k != base["proposed_kind"]])
        out.append(planted(base, base["bbox"], kind, "swapped"))
    return out


def read_meta(path: Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    if path.suffix == ".json":
        rows = json.loads(path.read_text())
    else:
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
    return {frame_key(r["frame"]): r for r in rows}


def frame_row(name: str, meta: dict, size: tuple) -> dict:
    video, _, second = name.rpartition("_")
    m = meta.get(name, {})

    def num(v, cast):
        try:
            return cast(v)
        except (TypeError, ValueError):
            return None

    night = m.get("night")
    if isinstance(night, str):
        night = night.strip().lower() in ("1", "true", "yes", "night")
    return {
        "frame": name, "video": m.get("video") or video or name, "second": num(m.get("second", second), int),
        "country": m.get("country"), "iso3": m.get("iso3"), "continent": m.get("continent"), "night": night,
        "width": num(m.get("width"), int) or size[0], "height": num(m.get("height"), int) or size[1],
        "annotators": [], "from_scratch": False, "skipped": {},
    }


def system_boxes(gold: dict, system: str = "teacher") -> list[dict]:
    """Every box a system proposed (planted items left out), with the verdict it earns: the item's ``final``
    for its first box in an item, and *wrong* for a further box of the same system merged into the same item
    (a duplicate on an object already boxed, rubric question 4)."""
    rows = []
    for it in gold["items"]:
        if it.get("planted"):
            continue
        boxes = [s for s in it.get("sources", []) if s.get("system") == system]
        for k, src in enumerate(boxes):
            rows.append({"item": it["id"], "frame": it["frame"], "bbox": src.get("bbox", it["bbox"]),
                         "duplicate": k > 0, "verdict": "wrong" if k > 0 else it.get("final")})
    return rows


def build(teacher: Path | None, proposals: dict[str, Path], name: str, *, meta: Path | None = None,
          frames: list[str] | None = None, teacher_version: str = "", guideline: str = "",
          min_score: float = MIN_SCORE, rate: float = PLANT_RATE, seed: int = 0) -> tuple[dict, dict]:
    ontology = load_ontology_v3()
    props, sizes, skipped = read_teacher(teacher, ontology) if teacher else ([], {}, {})
    for sys_name, path in proposals.items():
        props += read_proposals(sys_name, path, min_score)
    rows = read_meta(meta)
    for k, r in rows.items():
        if r.get("width") and r.get("height"):
            sizes.setdefault(k, (int(r["width"]), int(r["height"])))
    keep = [frame_key(f) for f in frames] if frames else sorted(set(sizes) | {p["frame"] for p in props})
    keep_set = set(keep)
    props = [p for p in props if p["frame"] in keep_set]
    items = merge(props)
    rng = random.Random(seed)
    items += plant(items, sizes, rate, rng)
    per_frame: dict[str, list[dict]] = {f: [] for f in keep}
    for it in items:
        per_frame[it["frame"]].append(it)
    shuffled = []
    for f in keep:  # items in random order within each frame, so planted ones do not come last
        rng.shuffle(per_frame[f])
        shuffled += per_frame[f]
    for i, it in enumerate(shuffled, start=1):
        it.update({"id": i, "verdicts": {}, "final": None, "kind": None, "attributes": {}, "bbox_final": None,
                   "added_by": None})
    keys = ["id", "frame", "bbox", "proposed_kind", "proposed_class", "proposed_by", "planted", "verdicts", "final",
            "kind", "attributes", "bbox_final", "added_by", "proposed_score", "proposed_attributes", "sources"]
    gold = {
        "info": {
            "name": name, "guideline": guideline or f"plan/gold_guideline.md of {dt.date.today()}",
            "teacher_version": teacher_version, "created": str(dt.date.today()),
            "pool": {"systems": (["teacher"] if teacher else []) + list(proposals), "min_score": min_score,
                     "merge_iou": MERGE_IOU, "plant_rate": rate, "seed": seed},
        },
        "frames": [frame_row(f, rows, sizes.get(f, (None, None))) for f in keep],
        "items": [{k: it[k] for k in keys} for it in shuffled],
        "ignore": [],
    }
    stats = {
        "frames": len(keep), "pooled": sum(not it["planted"] for it in shuffled),
        "planted": sum(it["planted"] for it in shuffled), "proposals": len(props), "teacher_skipped": skipped,
    }
    return gold, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--teacher", type=Path, help="teacher's full COCO export (instances_final.json)")
    ap.add_argument("--proposals", nargs="*", default=[], help="NAME=FILE in the group format, one per system")
    ap.add_argument("--meta", type=Path, help="CSV or JSON with one row per frame")
    ap.add_argument("--frames", type=Path, help="list of frames to keep (default: every frame seen)")
    ap.add_argument("--teacher-version", default="")
    ap.add_argument("--guideline", default="")
    ap.add_argument("--min-score", type=float, default=MIN_SCORE)
    ap.add_argument("--plant-rate", type=float, default=PLANT_RATE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    proposals = {}
    for spec in a.proposals:
        sys_name, _, path = spec.partition("=")
        if not path:
            ap.error(f"--proposals takes NAME=FILE, got {spec!r}")
        proposals[sys_name] = Path(path)
    frames = a.frames.read_text().split() if a.frames else None
    gold, stats = build(a.teacher, proposals, a.name, meta=a.meta, frames=frames, teacher_version=a.teacher_version,
                        guideline=a.guideline, min_score=a.min_score, rate=a.plant_rate, seed=a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(gold, ensure_ascii=False, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
