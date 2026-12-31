"""
Make an annotation pack from a gold pool: the frames and the items an annotator judges, and nothing else.

  python tools/gold/make_pack.py --pool dataset/gold/gold_pilot_v2.json --frames FRAMES_DIR \
      --out dataset/gold/pilot_pack [--name pilot] [--seed 0] [--min-side 16] [--limit N]

The pack folder holds ``pack.json`` and ``frames/``. The annotation page (tools/gold/review.html, served by
tools/gold/serve.py) reads it; tools/gold/merge.py turns the answers back into a gold file with the pool.

Blinding: an item in the pack carries only its id, frame, box, proposed kind and proposed class, with the class in
plain words and a one-line hint. Which system proposed it, its score, its sources, whether it was planted and any
attribute a system proposed are left out. Items are shuffled within each frame with the seed, so their order says
nothing either.

Frame order: seeded, continents in turn (a different continent order in each round), so that a pilot stopped half
way is still balanced across continents.

Items whose box is smaller than ``--min-side`` px on its shorter side (the guideline's 16 px: gold is scored only from
16 px up and smaller objects need no box) are not asked. A box that small on a larger object is found again when
the annotator adds the objects nobody proposed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from make_pool import BOX_KIND, FINE_KIND, KINDS, frame_key  # noqa: E402

ROOT = HERE.parents[1]
V3 = ROOT / "annotation_pipeline" / "models" / "ontology" / "traffic_ontology_v3.json"
MIN_SIDE = 16
ITEM_KEYS = ("id", "frame", "bbox", "proposed_kind", "proposed_class")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")

# One line per kind, from the guideline's table of the 18 kinds.
KIND_HINT = {
    "car-like vehicle": "Car of any body, SUV, van, taxi, pickup, jeep; not minibus taxis, small trucks, tuk-tuks.",
    "truck": "Truck of any size or body, semi-trailer as one box, tanker, tow truck; not pickups.",
    "bus": "City, school, double-decker or long-distance bus; minibus and shared taxi (matatu, jeepney).",
    "motorcycle or scooter": "The vehicle only, parked or ridden; its rider is a box of its own.",
    "bicycle": "The bicycle only, cargo bikes too; the cyclist is a rider.",
    "other vehicle": "Tuk-tuk, tempo, pedal rickshaw, cart, tractor, tram or train, sidecar tricycle.",
    "pedestrian": "Anyone on foot, head to feet; not people inside vehicles, not pictures of people.",
    "rider": "A person on a bicycle, motorcycle or scooter (passengers too), or on a vehicle's step; the person only.",
    "vehicle traffic light": "Signal head for vehicles, seen from any side; the housing, not the pole.",
    "pedestrian or bicycle signal": "Signal head with a walking or standing figure or a bicycle.",
    "traffic sign": "Plate of a road authority: rule, warning, direction, street name, chevron board; face only.",
    "shop sign or billboard": "Shop or business sign, brand logo, fuel price board, advertising board; no text kept.",
    "streetlight": "The whole street lamp, from the foot of its post to the lamp head.",
    "crossing marking": "A painted pedestrian crossing, one box per crossing.",
    "other road marking": "A painted arrow, stop line, give-way line, painted symbol or raised marker.",
    "cone, barrier, bollard or post": "Cone, barrier, rigid bollard, or thin post with a reflector.",
    "other infrastructure": "Manhole, parking meter, camera, guardrail, median, bus stop, toll booth, mirror.",
    "animal": "Any animal on or beside the road, each its own box.",
}

SIGN_FUNCTIONS = ["stop_sign", "yield_sign", "speed_limit_sign", "prohibitory_sign", "mandatory_sign",
                  "priority_sign", "warning_sign", "information_sign", "direction_sign", "variable_message_sign",
                  "temporary_sign", "cannot_tell"]
CT = "cannot_tell"


def fine_types_of(kind: str, v3: dict) -> list[str]:
    out = []
    for box in v3["box_classes"]:
        for fine in box["fine_types"]:
            k = FINE_KIND.get(fine) or BOX_KIND.get(box["name"])
            if k == kind:
                out.append(fine)
    return out


def attribute_spec(v3: dict) -> dict:
    """Per kind: the attribute fields, each with when it is required (handbook section 9, guideline section 3).

    ``need``: ``always`` (for right, group, corrected and added boxes), ``group`` (only to record the right type
    when the verdict is group), ``optional`` (behind one key). ``when``: show the field only if another field has a
    value (the text of a sign that has text)."""
    def choice(key, options, need, label):
        return {"key": key, "type": "choice", "options": options, "need": need, "label": label}

    def sub(kind, extra=(), need="group"):
        return choice("subtype", fine_types_of(kind, v3) + list(extra) + [CT], need, "type")

    lamp = choice("lamp", ["red", "yellow", "green", "off", CT], "always", "lit lamp")
    spec = {
        "car-like vehicle": [sub("car-like vehicle")],
        "truck": [sub("truck")],
        "bus": [sub("bus")],
        "motorcycle or scooter": [choice("subtype", ["motorcycle", "scooter", CT], "always", "which")],
        "bicycle": [sub("bicycle")],
        "other vehicle": [sub("other vehicle", ("tractor", "train", "other"), need="always")],
        "pedestrian": [sub("pedestrian")],
        "rider": [choice("on", ["bicycle", "motorcycle", "other"], "always", "riding on"),
                  sub("rider", need="optional")],
        "vehicle traffic light": [lamp, choice("subtype", ["tram_signal", "bus_signal", "railway_signal",
                                                           "flashing_beacon", "countdown_signal"], "optional",
                                               "special signal")],
        "pedestrian or bicycle signal": [choice("for", ["pedestrian", "bicycle", "both"], "always", "for whom"), lamp],
        "traffic sign": [choice("function", SIGN_FUNCTIONS, "always", "function"),
                         choice("has_text", ["true", "false"], "always", "has text"),
                         {"key": "text", "type": "text", "need": "always", "when": ["has_text", "true"],
                          "label": "text, exactly as read (lines separated by ' / ', ? for one unreadable character)"},
                         {"key": "language", "type": "text", "need": "optional", "when": ["has_text", "true"],
                          "label": "language code(s): en, fr, ar,en; empty for numbers only"}],
        "shop sign or billboard": [],
        "streetlight": [],
        "crossing marking": [],
        "other road marking": [choice("which", ["arrow", "stop_line", "give_way", "symbol", "raised_marker"],
                                      "always", "which")],
        "cone, barrier, bollard or post": [choice("which", ["cone", "barrier", "bollard", "post"], "always",
                                                  "which")],
        "other infrastructure": [choice("which", ["manhole", "parking_meter", "camera", "guardrail", "median",
                                                  "crash_cushion", "bus_stop", "toll", "mirror", "emergency_phone",
                                                  "other"], "always", "which")],
        "animal": [sub("animal", ("dog", "goat", "horse", "donkey", "other"))],
    }
    assert set(spec) == set(KINDS)
    return spec


def class_hints(v3: dict) -> dict:
    hints = {c["class_name"]: c.get("description") or "" for c in v3["classes"]}
    for box in v3["box_classes"]:
        hints.setdefault(box["name"], box.get("description") or "")
    return hints


def frame_order(frames: list[dict], seed: int) -> list[dict]:
    """Continents in turn, each round in a new seeded order; frames shuffled within a continent."""
    rng = random.Random(seed)
    by: dict[str, list[dict]] = {}
    for f in frames:
        by.setdefault(f.get("continent") or "unknown", []).append(f)
    queues = []
    for c in sorted(by):
        q = list(by[c])
        rng.shuffle(q)
        queues.append(q)
    out = []
    while any(queues):
        live = [q for q in queues if q]
        rng.shuffle(live)
        out += [q.pop() for q in live]
    return out


def short_side(b) -> float:
    return min(b[2] - b[0], b[3] - b[1])


def find_image(frames_dir: Path, name: str) -> Path | None:
    for suffix in IMAGE_SUFFIXES:
        p = frames_dir / f"{name}{suffix}"
        if p.exists():
            return p
    return None


def build(pool_path: Path, frames_dir: Path, out: Path, name: str, seed: int = 0, min_side: float = MIN_SIDE,
          limit: int | None = None, practice: bool = False) -> dict:
    pool = json.loads(pool_path.read_text())
    v3 = json.loads(V3.read_text())
    hints = class_hints(v3)
    rng = random.Random(seed + 1)
    frames = frame_order(pool["frames"], seed)
    if limit:
        frames = frames[:limit]
    (out / "frames").mkdir(parents=True, exist_ok=False)
    by_frame: dict[str, list[dict]] = {}
    for it in pool["items"]:
        by_frame.setdefault(it["frame"], []).append(it)
    pack_frames, pack_items, not_asked = [], [], 0
    for f in frames:
        src = find_image(frames_dir, frame_key(f["frame"]))
        if src is None:
            raise SystemExit(f"no image for frame {f['frame']} in {frames_dir}")
        shutil.copy2(src, out / "frames" / src.name)
        items = [] if f.get("from_scratch") else list(by_frame.get(f["frame"], []))
        rng.shuffle(items)
        asked = []
        for it in items:
            if short_side(it["bbox"]) < min_side:
                not_asked += 1
                continue
            row = {k: it[k] for k in ITEM_KEYS}
            cls = it.get("proposed_class") or ""
            row["class_words"] = cls.replace("_", " ")
            row["hint"] = hints.get(cls) or KIND_HINT.get(it["proposed_kind"], "")
            asked.append(row)
        pack_items += asked
        pack_frames.append({"frame": f["frame"], "file": src.name, "width": f.get("width"),
                            "height": f.get("height"), "country": f.get("country"),
                            "from_scratch": bool(f.get("from_scratch")), "items": [r["id"] for r in asked]})
    pack = {
        "name": name, "practice": practice, "guideline": pool["info"].get("guideline"), "min_side": min_side,
        "pool": {"name": pool["info"].get("name"), "sha1": hashlib.sha1(pool_path.read_bytes()).hexdigest()},
        "frames": pack_frames, "items": pack_items,
        "kinds": {k: {"hint": KIND_HINT[k]} for k in KINDS}, "attributes": attribute_spec(v3),
        "ignore_reasons": ["crowd", "row", "cluster", "too dark", "sign back"],
    }
    (out / "pack.json").write_text(json.dumps(pack, indent=1, ensure_ascii=False))
    return {"frames": len(pack_frames), "items": len(pack_items), "not_asked_under_min_side": not_asked}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-side", type=float, default=MIN_SIDE)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--practice", action="store_true", help="mark the pack as practice (never gold) in the page")
    a = ap.parse_args(argv)
    stats = build(a.pool, a.frames, a.out, a.name or a.out.name, a.seed, a.min_side, a.limit, a.practice)
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
