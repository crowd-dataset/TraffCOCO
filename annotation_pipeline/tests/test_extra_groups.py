"""Checks for the extra detector groups (bicycles, animals, other vehicles; detector_proposals.extra_groups)."""

from annotation_pipeline.models.detection.detector_proposals import (
    DEFAULT_PANOPTIC_CLASSES,
    DEFAULT_YOLO_CLASSES,
    DetectorProposalEngine,
)
from annotation_pipeline.pipeline.conflict_check import find_conflicts
from annotation_pipeline.pipeline.detector_fusion import extra_fusion_group, fuse_proposals, fusion_group

GROUPS = {
    "car": "vehicle",
    "truck": "vehicle",
    "motorcycle": "vehicle",
    "bicycle": "vehicle",
    "pedestrian": "road_user",
    "auto_rickshaw": "vehicle",
    "cycle_rickshaw": "vehicle",
    "handcart": "vehicle",
    "cow_on_road": "animal",
    "sheep_on_road": "animal",
    "wildlife_on_road": "animal",
    "donkey_cart": "animal",
}
IDS = {name: f"C{i}" for i, name in enumerate(GROUPS)}


def test_extra_groups_only_where_no_detector_group():
    assert extra_fusion_group("bicycle") == "bicycle"
    assert extra_fusion_group("auto_rickshaw", "vehicle") == "other_vehicle"
    assert extra_fusion_group("donkey_cart", "animal") == "other_vehicle"
    assert extra_fusion_group("cow_on_road", "animal") == "animal"
    assert extra_fusion_group("car", "vehicle") is None
    # The existing groups are unchanged.
    assert fusion_group("bicycle", "vehicle") is None
    assert fusion_group("auto_rickshaw", "vehicle") is None


def test_engine_adds_extra_classes_only_when_asked(tmp_path):
    off = DetectorProposalEngine(tmp_path, device="cpu")
    assert off.yolo_classes == DEFAULT_YOLO_CLASSES and off.panoptic_classes == DEFAULT_PANOPTIC_CLASSES
    on = DetectorProposalEngine(tmp_path, device="cpu", extra_groups=True)
    assert on.yolo_classes["bicycle"] == ("bicycle", 0.7)
    assert on.panoptic_classes["Other Vehicle"] == ("auto_rickshaw", 0.7)
    assert on.yolo_classes["car"] == DEFAULT_YOLO_CLASSES["car"]


def test_extra_groups_are_add_only():
    detections = [
        {"class_name": "cow_on_road", "bbox": [0, 0, 100, 80]},       # no detector box: kept
        {"class_name": "auto_rickshaw", "bbox": [200, 0, 300, 90]},   # matched: takes the detector box
        {"class_name": "car", "bbox": [400, 0, 500, 90]},             # car not confirmed: dropped (replace)
    ]
    proposals = [
        {"class_name": "auto_rickshaw", "bbox": [202, 1, 301, 92], "detector": "mask2former_vistas_panoptic",
         "detector_label": "Other Vehicle", "detector_confidence": 0.9},
        {"class_name": "bicycle", "bbox": [600, 10, 650, 60], "detector": "yolo11x",
         "detector_label": "bicycle", "detector_confidence": 0.8},
        {"class_name": "car", "bbox": [700, 0, 800, 90], "detector": "yolo11x", "detector_confidence": 0.9},
    ]
    fused, counts = fuse_proposals(detections, proposals, GROUPS, IDS)
    names = sorted(d["class_name"] for d in fused)
    assert names == ["auto_rickshaw", "bicycle", "car", "cow_on_road"]
    assert counts["dropped"] == 1 and counts["matched"] == 1 and counts["added"] == 2
    rickshaw = next(d for d in fused if d["class_name"] == "auto_rickshaw")
    assert rickshaw["bbox"] == [202, 1, 301, 92]


def test_detector_boxes_of_extra_groups_get_their_groups_options():
    detections = [
        {"class_name": "auto_rickshaw", "bbox": [0, 0, 100, 90], "detector": "mask2former_vistas_panoptic"},
        {"class_name": "wildlife_on_road", "bbox": [200, 0, 300, 90], "detector": "yolo11x"},
        {"class_name": "cow_on_road", "bbox": [400, 0, 500, 90]},     # found by the VLM alone: not asked
        {"class_name": "car", "bbox": [600, 0, 700, 90]},
    ]
    conflicts = find_conflicts(detections, GROUPS)
    rickshaw = conflicts[0]["candidates"]
    assert rickshaw[0] == "auto_rickshaw" and "cycle_rickshaw" in rickshaw and "handcart" in rickshaw
    assert "car" in rickshaw and len(rickshaw) <= 12
    animal = conflicts[1]["candidates"]
    assert animal[0] == "wildlife_on_road" and "cow_on_road" in animal and "sheep_on_road" in animal
    assert 2 not in conflicts
    car = conflicts[3]["candidates"]
    assert car[0] == "car" and "auto_rickshaw" not in car
