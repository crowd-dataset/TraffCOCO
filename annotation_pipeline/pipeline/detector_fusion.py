"""
detector_fusion.py

Merge detector proposals (see models/detection/detector_proposals.py) with
the boxes of the VLM -> LocateAnything chain.

Classes are compared by coarse group (car, person, traffic light, traffic
sign, ...), since a detector says "car" where the scene VLM may say "taxi"
or "kei car". For every group the detectors cover:

* a grounding box that matches a proposal of its group (IoU >= 0.5) keeps
  its own, finer label and takes the detector's box;
* a proposal that matches no grounding box is added with its general
  class;
* in ``replace`` mode a grounding box of the group that matches no
  proposal is dropped; in ``add`` mode it is kept.

Replace mode gave the best F1 on held-out Mapillary Vistas images
(2026-11-22): the grounding boxes the detectors do not confirm were mostly
wrong. Groups the detectors do not cover (pedestrian signals, cones,
streetlights, road markings, rare vehicles, ...) are left as they are.

A person or rider box lying at least ``BILLBOARD_INSIDE`` inside a
billboard or banner from the panoptic model is dropped: on the 200 Vistas
images most confident false person boxes were printed people on
billboards and posters (33 of 39 such boxes were false).

Streetlight boxes come from grounding only. When the panoptic model also
looked for lamp heads (Vistas "Street Light", the lamp head only), a
streetlight box is dropped if no lamp head lies at least ``LAMP_INSIDE``
inside it, or if it is less than ``LAMP_MIN_ASPECT`` times as tall as wide
(a lamp head alone or a lamp over a billboard). On the 100 reviewed CROWD
frames (2026-11-25) 32 of 103 streetlight boxes were wrong: part of a pole
with the lamp outside the box, trees, several poles in one box, a lamp head
alone. The check dropped 31 of the wrong boxes and 26 of the 67 right ones
(mostly distant lamps whose heads the panoptic model missed), so the
streetlight boxes left were 98% right.

Dashcam videos often carry a channel logo, watermark or title burned into
a corner of the picture, and the panoptic model takes it for a billboard
or sign. When the image size is given, a traffic-sign or commercial-sign
box is dropped if it lies in the top or bottom ``OVERLAY_BAND`` of the
frame, reaches into the outer ``OVERLAY_SIDE`` at the left or right, and
is at least ``OVERLAY_MIN_HEIGHT`` of the frame tall (small real signs at
the frame edge are kept). On the two reviewed sets of 100 CROWD frames
(2026-11-25) it dropped 29 of 38 overlay boxes and no real one; on the
200 Vistas images, which have no overlays, it dropped 1 of 1,093 right
sign boxes and 3 false ones. Overlays elsewhere (captions across the
middle) are not caught.

With ``detector_proposals.extra_groups`` the detectors also propose
bicycles, animals and other vehicles (rickshaws, carts, ...); these groups
are add-only (``ADD_ONLY_GROUPS``): a grounding box no detector confirms is
kept, since the scene VLM finds cows, carts and rickshaws the detectors miss.

Added boxes go through de-duplication and the conflict check like any
other box, so the scene VLM still decides their finer class, light state
or sign type. The conflict check keeps a detector box in its group and
does not drop a confident one (see conflict_check.py).
"""

from __future__ import annotations

import re
from typing import Any

MATCH_IOU = 0.5
BILLBOARD_INSIDE = 0.8
BILLBOARD_LABELS = frozenset({"Billboard", "Banner"})
LAMP_HEAD_LABEL = "Street Light"
LAMP_INSIDE = 0.5
LAMP_MIN_ASPECT = 0.7
OVERLAY_BAND = 0.2
OVERLAY_SIDE = 0.05
OVERLAY_MIN_HEIGHT = 0.03
OVERLAY_GROUPS = frozenset({"traffic_sign", "commercial_sign"})

CAR = frozenset({
    "car", "suv", "van", "taxi", "kei_car", "london_black_cab", "police_vehicle",
    "willys_jeep", "bakkie", "karwa_taxi", "pesero", "pickup_truck", "ambulance",
})
TRUCK = frozenset({
    "truck", "semi_trailer", "tanker_truck", "concrete_mixer", "tow_truck",
    "fire_truck", "jingle_truck", "road_train", "mining_truck", "snowplow",
})
BUS = frozenset({
    "city_bus", "school_bus", "double_decker_bus", "transmilenio_bus", "chiva_bus",
    "diablo_rojo", "car_rapide", "matatu", "danfo", "dala_dala", "jeepney",
    "minibus_taxi_sa", "songthaew", "angkot",
})
MOTORCYCLE = frozenset({"motorcycle", "scooter", "boda_boda", "habal_habal"})
PERSON = frozenset({
    "pedestrian", "child_pedestrian", "elderly_pedestrian", "traffic_police_officer",
    "wheelchair_user", "road_maintenance_worker", "street_vendor", "animal_herder",
    "traffic_controller",
})
RIDER = frozenset({"cyclist", "motorcyclist", "delivery_rider"})
COMMERCIAL = frozenset({"billboard", "shop_sign"})
CROSSWALK = frozenset({
    "zebra_crossing", "pedestrian_crossing_controlled", "school_crossing_marking",
    "ladder_crossing",
})
# Groups proposed only with detector_proposals.extra_groups. A teacher box
# of these groups that no detector confirms is kept even in replace mode:
# the scene VLM finds cows, carts and rickshaws the street-scene detectors
# miss.
BICYCLE = frozenset({"bicycle", "bakfiets_cargo_bike"})
OTHER_VEHICLE = frozenset({
    "auto_rickshaw", "tuk_tuk", "cycle_rickshaw", "becak", "xich_lo", "handcart", "bullock_cart",
    "nosimon", "electric_tempo", "qingqi_rickshaw", "tonga", "tricycle_ph", "donkey_cart",
})
ADD_ONLY_GROUPS = frozenset({"bicycle", "other_vehicle", "animal"})
PEDESTRIAN_SIGNALS = re.compile(
    r"^(pedestrian_signal|bicycle_signal|ampelmann_signal"
    r"|traffic_light_(pedestrian|bicycle|toucan).*)$"
)


def fusion_group(class_name: str, super_category: str | None) -> str | None:
    """Coarse group of an ontology class, or None if no detector covers it."""

    name = str(class_name or "").strip().lower().replace(" ", "_")
    if name in CAR:
        return "car"
    if name in TRUCK:
        return "truck"
    if name in BUS:
        return "bus"
    if name in MOTORCYCLE:
        return "motorcycle"
    if name in PERSON:
        return "person"
    if name in RIDER:
        return "rider"
    if name in COMMERCIAL:
        return "commercial_sign"
    if name in CROSSWALK:
        return "crosswalk"
    if name == "manhole_cover":
        return "manhole"
    if super_category == "traffic_signal" and not PEDESTRIAN_SIGNALS.match(name):
        return "traffic_light"
    if super_category == "traffic_sign":
        return "traffic_sign"
    return None


def extra_fusion_group(class_name: str, super_category: str | None = None) -> str | None:
    """Group of a class in ADD_ONLY_GROUPS (bicycle, other vehicle, animal), or None."""

    name = str(class_name or "").strip().lower().replace(" ", "_")
    if name in BICYCLE:
        return "bicycle"
    if name in OTHER_VEHICLE:
        return "other_vehicle"
    if name.endswith("_on_road"):
        return "animal"
    return None


# Groups that only the further proposal sources (detector_proposals.detectors "trained" or "precomputed")
# supply, such as a detector trained on the human labels of Mapillary Vistas. They are used only when such a
# source is on (``fuse_proposals(..., more_groups=True)``) and are add-only, like ADD_ONLY_GROUPS: a teacher box
# of these groups that no detector confirms is kept. Streetlights are not among them: a Vistas-trained detector
# boxes the lamp head only, so its streetlight boxes serve as lamp-head evidence, as the panoptic model's do.
SOURCE_ADD_ONLY_GROUPS = frozenset({
    "ped_bike_signal", "camera", "traffic_cone", "temp_barrier", "arrow", "stop_line", "give_way",
    "parking_meter", "tram",
})


def source_fusion_group(class_name: str, super_category: str | None = None) -> str | None:
    """Group of a class in SOURCE_ADD_ONLY_GROUPS, or None."""

    name = str(class_name or "").strip().lower().replace(" ", "_")
    if PEDESTRIAN_SIGNALS.match(name) or name == "ampelmann_signal":
        return "ped_bike_signal"
    if name == "traffic_camera":
        return "camera"
    if name == "traffic_cone":
        return "traffic_cone"
    if name in {"barricade", "construction_barrier", "water_filled_barrier"}:
        return "temp_barrier"
    if super_category == "road_marking" and name.endswith("_arrow"):
        return "arrow"
    if name == "stop_line":
        return "stop_line"
    if name in {"give_way_line", "shark_tooth_marking"}:
        return "give_way"
    if name in {"parking_meter", "parking_pay_station"}:
        return "parking_meter"
    if name == "tram":
        return "tram"
    return None


def _inside(inner: Any, outer: Any) -> float:
    """Share of ``inner`` that lies inside ``outer``."""

    try:
        ax1, ay1, ax2, ay2 = (float(v) for v in inner)
        bx1, by1, bx2, by2 = (float(v) for v in outer)
    except (TypeError, ValueError):
        return 0.0
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    area = (ax2 - ax1) * (ay2 - ay1)
    return iw * ih / area if area > 0 else 0.0


def _iou(a: Any, b: Any) -> float:

    try:
        ax1, ay1, ax2, ay2 = (float(v) for v in a)
        bx1, by1, bx2, by2 = (float(v) for v in b)
    except (TypeError, ValueError):
        return 0.0
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


PROTECTED_KEY = "detector_protected"


def is_protected(proposal: dict[str, Any], protect: dict[str, float] | None) -> bool:
    """True when a proposal's score reaches the protection score of its group (``protect`` maps a detector group,
    the proposal's ``detector_label``, to that score)."""

    if not protect:
        return False
    threshold = protect.get(str(proposal.get("detector_label") or ""))
    try:
        return threshold is not None and float(proposal.get("detector_confidence") or 0) >= float(threshold)
    except (TypeError, ValueError):
        return False


def fuse_proposals(
    detections: list[dict[str, Any]],
    proposals: list[dict[str, Any]],
    class_groups: dict[str, str],
    class_ids: dict[str, Any],
    mode: str = "replace",
    image_name: str = "",
    check_lamps: bool = False,
    image_size: tuple[float, float] | None = None,
    more_groups: bool = False,
    protect: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Return (fused detections, counts) for one image.

    ``class_groups`` maps ontology class names to super-categories and
    ``class_ids`` to ontology class ids. ``check_lamps`` turns on the
    streetlight check; set it only when the proposals include lamp heads.
    ``image_size`` (width, height) turns on the video-overlay check.
    ``more_groups`` (set when a further proposal source is on) also fuses the groups in
    SOURCE_ADD_ONLY_GROUPS, never adds a lamp head as an object, and takes a commercial-sign proposal of such a
    source as a billboard for the billboard check.
    ``protect`` (off when empty) maps detector groups to a score: a fused box whose detector score reaches its
    group's score is marked ``detector_protected``, and the later removal checks (conflict check, mask duplicate,
    shape and surface checks) keep it. Relabelling is not affected.
    """

    def group_of(name: str) -> str | None:
        sup = class_groups.get(name)
        group = fusion_group(name, sup) or extra_fusion_group(name, sup)
        if group is None and more_groups:
            group = source_fusion_group(name, sup)
        return group

    def name_of(detection: dict[str, Any]) -> str:
        return str(
            detection.get("class_name") or detection.get("final_label") or ""
        ).strip().lower().replace(" ", "_")

    billboards = [p["bbox"] for p in proposals if p.get("detector_label") in BILLBOARD_LABELS
                  or (more_groups and p.get("group") == "commercial_sign")]
    lamp_heads = [p["bbox"] for p in proposals if p.get("detector_label") == LAMP_HEAD_LABEL]
    if more_groups:
        proposals = [p for p in proposals if p.get("detector_label") != LAMP_HEAD_LABEL]

    def in_billboard(name: str, bbox: Any) -> bool:
        return group_of(name) in ("person", "rider") and any(
            _inside(bbox, b) >= BILLBOARD_INSIDE for b in billboards
        )

    proposals = [p for p in proposals if group_of(p.get("class_name", ""))]
    covered = {group_of(p["class_name"]) for p in proposals}
    counts = {
        "matched": 0, "added": 0, "dropped": 0, "kept_unmatched": 0, "in_billboard": 0,
        "streetlight_no_lamp": 0, "video_overlay": 0,
    }

    # Greedy one-to-one matching, best IoU first, within a group.
    pairs = []
    for i, detection in enumerate(detections):
        group = group_of(name_of(detection))
        if group not in covered:
            continue
        for j, proposal in enumerate(proposals):
            if group_of(proposal["class_name"]) != group:
                continue
            iou = _iou(detection.get("bbox"), proposal["bbox"])
            if iou >= MATCH_IOU:
                pairs.append((iou, i, j))
    matched_detection: dict[int, int] = {}
    used: set[int] = set()
    for _, i, j in sorted(pairs, reverse=True):
        if i in matched_detection or j in used:
            continue
        matched_detection[i] = j
        used.add(j)

    fused = []
    for i, detection in enumerate(detections):
        group = group_of(name_of(detection))
        if i in matched_detection:
            proposal = proposals[matched_detection[i]]
            fused.append({
                **detection,
                "grounding_bbox": detection.get("bbox"),
                "bbox": list(proposal["bbox"]),
                "detector": proposal.get("detector"),
                "detector_label": proposal.get("detector_label"),
                "detector_confidence": proposal.get("detector_confidence"),
                **({PROTECTED_KEY: True} if is_protected(proposal, protect) else {}),
            })
            counts["matched"] += 1
        elif (group in covered and mode == "replace" and group not in ADD_ONLY_GROUPS
              and group not in SOURCE_ADD_ONLY_GROUPS):
            counts["dropped"] += 1
        else:
            if group in covered:
                counts["kept_unmatched"] += 1
            fused.append(detection)

    stem = image_name.rsplit(".", 1)[0]
    for j, proposal in enumerate(proposals):
        if j in used:
            continue
        name = proposal["class_name"]
        fused.append({
            "object_id": f"det_{stem}_{j}",
            "bbox": list(proposal["bbox"]),
            "class_name": name,
            "final_label": name.replace("_", " "),
            "class_id": class_ids.get(name),
            "source": proposal.get("detector") or "detector",
            "detector": proposal.get("detector"),
            "detector_label": proposal.get("detector_label"),
            "detector_confidence": proposal.get("detector_confidence"),
            **({PROTECTED_KEY: True} if is_protected(proposal, protect) else {}),
            "annotation_postprocessing_applied": False,
            "semantic_verification_applied": False,
        })
        counts["added"] += 1

    kept = [d for d in fused if not in_billboard(name_of(d), d.get("bbox"))]
    counts["in_billboard"] = len(fused) - len(kept)
    if check_lamps:
        before = len(kept)
        kept = [
            d for d in kept
            if name_of(d) != "streetlight" or holds_lamp(d.get("bbox"), lamp_heads)
        ]
        counts["streetlight_no_lamp"] = before - len(kept)
    if image_size:
        before = len(kept)
        kept = [
            d for d in kept
            if group_of(name_of(d)) not in OVERLAY_GROUPS
            or not in_overlay_corner(d.get("bbox"), *image_size)
        ]
        counts["video_overlay"] = before - len(kept)
    return kept, counts


def in_overlay_corner(bbox: Any, width: float, height: float) -> bool:
    """Whether a box sits where videos put channel logos and titles."""

    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
        width, height = float(width), float(height)
    except (TypeError, ValueError):
        return False
    if width <= 0 or height <= 0:
        return False
    in_band = y2 <= OVERLAY_BAND * height or y1 >= (1 - OVERLAY_BAND) * height
    at_side = x1 <= OVERLAY_SIDE * width or x2 >= (1 - OVERLAY_SIDE) * width
    return in_band and at_side and y2 - y1 >= OVERLAY_MIN_HEIGHT * height


def holds_lamp(bbox: Any, lamp_heads: list[Any]) -> bool:
    """Whether a streetlight box is tall enough and holds a lamp head."""

    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return False
    if y2 - y1 < LAMP_MIN_ASPECT * (x2 - x1):
        return False
    return any(_inside(head, bbox) >= LAMP_INSIDE for head in lamp_heads)
