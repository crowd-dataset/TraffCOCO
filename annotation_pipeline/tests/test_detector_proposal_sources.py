"""The trained and precomputed proposal sources: off by default, thresholds per group, de-duplication."""

import json

import pytest

pytest.importorskip("torch")

from annotation_pipeline.models.detection import detector_proposals as dp  # noqa: E402
from annotation_pipeline.models.detection.detector_proposals import DetectorProposalEngine  # noqa: E402


def yolo_box(x, label="car", conf=0.9, cls="car"):
    return {"bbox": [x, 0, x + 50, 50], "class_name": cls, "detector": "yolo26x", "detector_label": label,
            "detector_confidence": conf}


def test_default_engine_unchanged(tmp_path, monkeypatch):
    engine = DetectorProposalEngine(tmp_path, device="cpu")
    assert not engine.dedup and engine.trained_weights is None and engine.precomputed == []
    assert set(engine._labels()) == {"yolo", "panoptic", "yolo_weights"}
    monkeypatch.setattr(engine, "_run_yolo", lambda paths: {"a.png": [yolo_box(0), yolo_box(2, conf=0.5)]})
    monkeypatch.setattr(engine, "_run_panoptic", lambda paths: {})
    out = engine.process_images([tmp_path / "a.png"])
    assert len(out["a.png"]) == 2  # no de-duplication without a further source


def test_precomputed_thresholds_classes_and_dedup(tmp_path, monkeypatch):
    f = tmp_path / "boxes.json"
    f.write_text(json.dumps({"a": [
        {"group": "car", "bbox": [1, 0, 51, 50], "score": 0.95},       # same car as YOLO's, higher score
        {"group": "truck", "bbox": [200, 0, 260, 60], "score": 0.3},   # below its threshold
        {"group": "truck", "bbox": [300, 0, 360, 60], "score": 0.6},
        {"group": "traffic_cone", "bbox": [400, 0, 420, 30], "score": 0.9},  # no table entry: not proposed
    ]}))
    engine = DetectorProposalEngine(
        tmp_path / "out", device="cpu", detectors=["yolo", "panoptic", "precomputed"],
        precomputed=[{"file": str(f), "name": "new", "classes": {"car": ["car", 0.5], "truck": ["truck", 0.4]}}])
    monkeypatch.setattr(engine, "_run_yolo", lambda paths: {"a.png": [yolo_box(0)]})
    monkeypatch.setattr(engine, "_run_panoptic", lambda paths: {
        "a.png": [{"bbox": [500, 0, 510, 10], "class_name": "streetlight", "detector": "m2f",
                   "detector_label": "Street Light", "detector_confidence": 0.6}]})
    out = engine.process_images([tmp_path / "a.png"])["a.png"]
    got = sorted((b["detector"], b["class_name"], b["bbox"][0]) for b in out)
    assert got == [("m2f", "streetlight", 500), ("new", "car", 1.0), ("new", "truck", 300.0)]
    labels = json.loads((tmp_path / "out" / "a.json").read_text())["labels"]
    assert labels["precomputed"][0]["name"] == "new"


def test_trained_source_needs_weights_and_uses_group_names(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        DetectorProposalEngine(tmp_path, device="cpu", detectors=["trained"])
    engine = DetectorProposalEngine(tmp_path, device="cpu", detectors=["trained"], trained_weights="det.pt",
                                    trained_classes={"bus": ["city_bus", 0.3]})
    assert engine.yolo_classes == {} and engine.panoptic_classes == {}
    assert engine._group_box("bus", [0, 0, 10, 10], 0.31, engine.trained_classes, "det")["class_name"] == "city_bus"
    assert engine._group_box("bus", [0, 0, 10, 10], 0.29, engine.trained_classes, "det") is None
    assert engine._group_box("car", [0, 0, 10, 10], 0.9, engine.trained_classes, "det") is None


def test_unknown_source_rejected(tmp_path):
    with pytest.raises(ValueError):
        DetectorProposalEngine(tmp_path, device="cpu", detectors=["yolo", "magic"])


def test_dedup_keeps_lamp_heads_and_other_groups():
    boxes = [yolo_box(0, conf=0.4), dict(yolo_box(0, conf=0.8), group="car"),
             {"bbox": [0, 0, 50, 50], "detector_label": "Street Light", "detector_confidence": 0.9},
             dict(yolo_box(0, conf=0.3), group="truck")]
    kept = dp.dedup_across_sources(boxes)
    assert len(kept) == 3 and kept[0]["detector_confidence"] == 0.8


def test_group_classes_map_back_to_their_fusion_group():
    from annotation_pipeline.pipeline.detector_fusion import extra_fusion_group, fusion_group, source_fusion_group

    ontology = json.load(open("annotation_pipeline/models/ontology/traffic_ontology_v2.json"))["classes"]
    sup = {e["class_name"]: e.get("super_category") for e in ontology}
    for group, (cls, _) in dp.DEFAULT_GROUP_CLASSES.items():
        assert cls in sup, cls
        if group == "streetlight":
            continue
        got = fusion_group(cls, sup[cls]) or extra_fusion_group(cls, sup[cls]) or source_fusion_group(cls, sup[cls])
        assert got == group, (group, cls, got)


def test_streetlight_boxes_of_a_source_are_lamp_heads(tmp_path):
    engine = DetectorProposalEngine(tmp_path, device="cpu", detectors=["precomputed"],
                                    precomputed=[{"file": "x.json", "classes": {"streetlight": ["streetlight", 0.2]}}])
    assert engine.checks_lamp_heads and engine.more_groups
    box = engine._group_box("streetlight", [0, 0, 10, 10], 0.5, engine.precomputed[0]["classes"], "x")
    assert box["detector_label"] == dp.LAMP_HEAD_LABEL
    own = engine._group_box("streetlight", [0, 0, 10, 10], 0.5, engine.precomputed[0]["classes"], "x", "lamp")
    assert own["class_name"] == "lamp"
