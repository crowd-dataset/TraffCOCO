"""The default configuration is the trained-detector configuration as it was run; the named off-the-shelf file is
the off-the-shelf configuration as it was run."""

import copy
import dataclasses
import json
from pathlib import Path

from annotation_pipeline.configs.settings import load_config
from annotation_pipeline.pipeline.model_files import ModelFileError, check_model_files

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data"
# Settings of the machine and the frame download, not of the teacher.
ENVIRONMENT = {"LOCATION_TREE", "benchmark", "download_random_frames", "num_images", "gold_channels",
               "run_yolo_inference", "run_yolo_training"}
# Paths of model files (pinned by checksum instead) and the records that pin them.
PINNED = {"detector_proposals.trained_weights", "detector_proposals.yolo_weights",
          "detector_proposals.trained_weights_sha256", "grounding_dino.model_id", "grounding_dino.hub_id",
          "grounding_dino.revision", "grounding_dino.model_sha256"}


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if k.startswith("_") or (not prefix and k in ENVIRONMENT):
            continue
        if isinstance(v, dict) and k not in ("trained_classes", "yolo_classes", "panoptic_classes"):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[prefix + k] = v
    return out


def compare(config: dict, run: dict, extra_ok: set) -> None:
    a, b = flat(config), flat(run)
    differ = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) - PINNED if a.get(k) != b.get(k) and k not in PINNED}
    differ = {k: v for k, v in differ.items() if not (k in extra_ok and k not in b)}
    assert differ == {}


def resolved(raw: dict, tmp_path: Path, name: str):
    path = tmp_path / name
    path.write_text(json.dumps(raw))
    c = load_config(path)
    return {part: {k: v for k, v in dataclasses.asdict(getattr(c, part)).items()
                   if k not in ("num_images", "benchmark", "download_random_frames", "run_yolo_training",
                                "run_yolo_inference")}
            for part in ("models", "pipeline")}


def test_default_is_the_trained_detector_run(tmp_path):
    default = json.loads((ROOT / "default.config").read_text())
    run = json.loads((DATA / "trained_detector_dev_run_config.json").read_text())
    compare(default, run, {"read_sign_text", "quality_gate.table", "quality_gate.veto_model", "quality_gate.target"})
    assert default["read_sign_text"] is False and "protect" not in default["detector_proposals"]
    assert default["detector_proposals"]["detectors"] == ["trained"]
    assert default["grounding_dino"]["revision"] == "0445d0a0ae5f"
    assert default["quality_gate"] == {"table": "tools/quality_gate_vistas_trained_detector.json",
                                       "veto_model": "tools/quality_gate_veto_vistas_trained_detector.json",
                                       "target": 0.92}
    # The same settings after loading, once the run's model paths are those of the default.
    filled = copy.deepcopy(run)
    for part, key in (("detector_proposals", "trained_weights"), ("detector_proposals", "yolo_weights"),
                      ("grounding_dino", "model_id")):
        filled[part][key] = default[part][key]
    for part in ("detector_proposals", "grounding_dino"):
        for key in ("trained_weights_sha256", "hub_id", "revision", "model_sha256"):
            if key in default[part]:
                filled[part][key] = default[part][key]
    filled["read_sign_text"] = False
    for key in ENVIRONMENT:
        filled[key] = default[key]
    assert resolved(default, tmp_path, "a.config") == resolved(filled, tmp_path, "b.config")


def test_named_file_is_the_off_the_shelf_run():
    named = json.loads((ROOT / "annotation_pipeline" / "configs" / "off_the_shelf.config").read_text())
    run = json.loads((DATA / "off_the_shelf_run_config.json").read_text())
    compare(named, run, {"read_sign_text", "verification_skip_detector_added", "grounding_dino",
                         "detector_proposals.extra_groups", "run_light_state", "run_occupant_check",
                         "run_two_wheeler", "quality_gate.table", "quality_gate.veto_model", "quality_gate.target"})
    assert named["verification_skip_detector_added"] == [] and named["grounding_backend"] == "locate_anything"
    assert named["quality_gate"]["table"] == "tools/quality_gate_vistas.json"
    # Every key of the default is there, so it can be copied to config as it is.
    assert set(json.loads((ROOT / "default.config").read_text())) <= set(named)


def test_missing_or_different_weights_stop_the_run(tmp_path):
    config = load_config(ROOT / "default.config")
    try:
        check_model_files(config, tmp_path, detector_runs=True, grounding_runs=False)
        raise AssertionError("a missing weights file must stop the run")
    except ModelFileError as exc:
        assert "trained detector weights" in str(exc) and "not published yet" in str(exc)
    weights = tmp_path / config.models.detector_proposals["trained_weights"]
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"not the weights")
    try:
        check_model_files(config, tmp_path, detector_runs=True, grounding_runs=False)
        raise AssertionError("a different weights file must stop the run")
    except ModelFileError as exc:
        assert "not the pinned file" in str(exc)
    assert check_model_files(config, tmp_path, detector_runs=False, grounding_runs=False) == []
    folder = tmp_path / config.models.grounding_dino["model_id"]
    try:
        check_model_files(config, tmp_path, detector_runs=False, grounding_runs=True)
        raise AssertionError("a missing grounder folder must stop the run")
    except ModelFileError as exc:
        assert "huggingface-cli download openmmlab-community/mm_grounding_dino_large_all --revision 0445d0a0ae5f" \
            in str(exc) and str(folder) in str(exc)
