"""Switches for stage ablations: their defaults leave the pipeline as it was."""

import json
from pathlib import Path

import pytest

from annotation_pipeline.configs.settings import load_config
from annotation_pipeline.models.detection.detector_proposals import DetectorProposalEngine
from annotation_pipeline.models.ontology.ontology_models import OntologyEntry
from annotation_pipeline.pipeline.ontology_reasoner import OntologyReasoner

ROOT = Path(__file__).resolve().parents[2]


def entries(*names):
    return [OntologyEntry(class_id=str(k), class_name=n, embedding_text=n, grounding_prompt=n)
            for k, n in enumerate(names)]


def test_string_matching_by_name_words():
    table = entries("traffic_sign", "unreadable_traffic_sign", "car", "car_carrier", "bus")
    best = OntologyReasoner.string_candidates("Cars", table)
    assert [c.entry.class_name for c in best] == ["car", "car_carrier"] and best[0].final_score == 1.0
    sign = OntologyReasoner.string_candidates("traffic sign", table)
    assert [c.entry.class_name for c in sign] == ["traffic_sign", "unreadable_traffic_sign"]
    assert OntologyReasoner.string_candidates("zebra", table) == []
    assert OntologyReasoner.name_words("Glasses_buses bus trucks") == {"glass", "bus", "truck"}


def test_detectors_can_be_left_out():
    both = DetectorProposalEngine(Path("unused"), device="cpu")
    assert both.yolo_classes and both.panoptic_classes and both.checks_lamp_heads
    yolo = DetectorProposalEngine(Path("unused"), device="cpu", detectors=("yolo",))
    assert yolo.yolo_classes and yolo.panoptic_classes == {} and not yolo.checks_lamp_heads
    panoptic = DetectorProposalEngine(Path("unused"), device="cpu", detectors=["panoptic"])
    assert panoptic.yolo_classes == {} and panoptic.checks_lamp_heads
    with pytest.raises(ValueError):
        DetectorProposalEngine(Path("unused"), device="cpu", detectors=("yolo", "detr"))


def test_switch_defaults_and_patches(tmp_path):
    raw = json.loads((ROOT / "default.config").read_text())
    path = tmp_path / "config"
    path.write_text(json.dumps(raw))
    pipeline = load_config(path, ROOT).pipeline
    assert pipeline.grounding_retry is True and pipeline.ontology_matching == "embedding"
    target = raw.get("annotation_pipeline", raw)
    target.update(grounding_retry=False, ontology_matching="string")
    path.write_text(json.dumps(raw))
    pipeline = load_config(path, ROOT).pipeline
    assert pipeline.grounding_retry is False and pipeline.ontology_matching == "string"
