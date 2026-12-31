"""The run manifest written next to an export."""

import json

from annotation_pipeline.pipeline import run_manifest as M


def make_code(root):
    (root / "annotation_pipeline" / "pipeline").mkdir(parents=True)
    (root / "annotation_pipeline" / "tests").mkdir()
    (root / "locateanything_runtime").mkdir()
    (root / "main.py").write_text("print(1)\n")
    (root / "common.py").write_text("y = 1\n")
    (root / "annotation_pipeline" / "pipeline" / "a.py").write_text("x = 1\n")
    (root / "annotation_pipeline" / "tests" / "test_a.py").write_text("t = 1\n")
    (root / "locateanything_runtime" / "b.py").write_text("z = 1\n")
    (root / "config").write_text('{"a": 1}\n')


def test_code_hash_covers_the_teacher_code_but_not_tests(tmp_path):
    make_code(tmp_path)
    first = M.code_hash(tmp_path)
    assert len(M.code_files(tmp_path)) == 4
    (tmp_path / "annotation_pipeline" / "tests" / "test_a.py").write_text("t = 2\n")
    assert M.code_hash(tmp_path) == first
    for f in ("common.py", "locateanything_runtime/b.py"):
        (tmp_path / f).write_text("changed = 1\n")
        assert M.code_hash(tmp_path) != first
        first = M.code_hash(tmp_path)


def test_models_are_recorded_and_compared_with_the_teacher_record(tmp_path, monkeypatch):
    make_code(tmp_path)
    monkeypatch.setattr(M, "HASH_CACHE", tmp_path / "cache.json")
    hub = tmp_path / "hf" / "hub" / "models--org--vlm"
    (hub / "refs").mkdir(parents=True)
    (hub / "refs" / "main").write_text("rev1")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf" / "hub"))
    (tmp_path / "w.pt").write_bytes(b"weights")
    config = {"vlm": {"qwen_model_id": "org/vlm", "gemma_model_id": "org/absent"},
              "det": {"yolo_weights": str(tmp_path / "w.pt")},
              "run_signal_type": False, "run_light_state": False, "run_two_wheeler": False}
    record = {"teacher_version": None, "huggingface_models": {"scene_vlm": {"id": "org/vlm", "revision": "rev1"}},
              "weight_files": {"w.pt": {"sha256": M.sha256_file(tmp_path / "w.pt")}}}
    (tmp_path / "teacher").mkdir()
    (tmp_path / "teacher" / "teacher_v1.json").write_text(json.dumps(record))
    (tmp_path / "CODE_ORIGIN").write_text("code_a3b46b4.tgz\n")
    m = M.build_manifest(tmp_path, tmp_path / "config", "silver-pilot-0", config=config)
    assert m["models"]["huggingface"]["org/vlm"]["revision"] == "rev1"
    assert m["teacher"]["matches_teacher_record"] is True and m["teacher"]["differences"] == []
    assert m["teacher"]["named_but_not_on_this_machine"] == ["org/absent"]
    assert m["code"]["origin"] == "code_a3b46b4.tgz" and m["dataset_version"] == "silver-pilot-0"
    (tmp_path / "w.pt").write_bytes(b"other weights")
    m = M.build_manifest(tmp_path, tmp_path / "config", config=config)
    assert m["teacher"]["matches_teacher_record"] is False
    assert m["teacher"]["differences"] == ["weight file w.pt: not a file of the teacher record"]


def test_only_loaded_weights_count(tmp_path, monkeypatch):
    make_code(tmp_path)
    monkeypatch.setattr(M, "HASH_CACHE", tmp_path / "cache.json")
    models = tmp_path / "annotation_pipeline" / "models"
    files = (("segmentation/sam2.1_hiera_large.pt", b"large"), ("segmentation/sam2.1_hiera_tiny.pt", b"tiny"),
             ("signal_type/signal_type.pt", b"sig"), ("light_state/light_state.pt", b"lamp"))
    code = (("signal_type/signal_type_classifier.py", b""), ("light_state/light_state_classifier.py", b""))
    for rel, data in files + code:
        (models / rel).parent.mkdir(parents=True, exist_ok=True)
        (models / rel).write_bytes(data)
    config = {"seg": {"sam2_model_id": "sam2.1_hiera_large"}, "run_light_state": False, "run_two_wheeler": False}
    large = M.sha256_file(models / "segmentation/sam2.1_hiera_large.pt")
    record = {"weight_files": {"sam2.1_hiera_large.pt": {"sha256": large},
                               "signal_type.pt": {"sha256": M.sha256_file(models / "signal_type/signal_type.pt")}}}
    (tmp_path / "teacher").mkdir()
    (tmp_path / "teacher" / "teacher_v1.json").write_text(json.dumps(record))
    m = M.build_manifest(tmp_path, tmp_path / "config", config=config)
    assert sorted(m["models"]["weight_files"]) == ["annotation_pipeline/models/segmentation/sam2.1_hiera_large.pt",
                                                   "annotation_pipeline/models/signal_type/signal_type.pt"]
    not_loaded = m["models"]["weight_files_present_not_loaded"]
    assert not_loaded == ["annotation_pipeline/models/light_state/light_state.pt",
                          "annotation_pipeline/models/segmentation/sam2.1_hiera_tiny.pt"]
    assert m["teacher"]["matches_teacher_record"] is True
