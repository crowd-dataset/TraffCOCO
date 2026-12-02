"""Per-box questions asked side by side (served VLM) give the same decisions as one at a time."""

import copy
import threading
from types import SimpleNamespace

from PIL import Image

import annotation_pipeline.models.vlm.model_loader as model_loader
from annotation_pipeline.pipeline.conflict_check import run_conflict_check


class FakeModel:
    """Answers by the first option that names a car or truck; counts concurrent calls."""

    def __init__(self, parallel):
        self.parallel_requests = parallel
        self.max_new_tokens = 8
        self.active = self.peak = 0
        self.lock = threading.Lock()

    def load(self):
        pass

    def unload(self):
        pass

    def infer(self, image_paths, prompt):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        lines = [line for line in prompt.splitlines() if line[:2] in {f"{c})" for c in "ABCDEFGHIJKL"}]
        pick = next((line[0] for line in lines if "truck" in line), "A")
        import time
        time.sleep(0.01)
        with self.lock:
            self.active -= 1
        return {"responses": [pick]}


def run(tmp_path, parallel):
    img = tmp_path / "f.png"
    Image.new("RGB", (400, 300)).save(img)
    dets = [
        {"class_name": "car", "bbox": [10 + 60 * k, 100, 60 + 60 * k, 160], "class_id": "c"} for k in range(5)
    ]
    model = FakeModel(parallel)
    original = model_loader.create_scene_model
    model_loader.create_scene_model = lambda config: model
    try:
        config = SimpleNamespace(paths=SimpleNamespace(outputs=tmp_path / f"out{parallel}"))
        by_image = {"f.png": copy.deepcopy(dets)}
        run_conflict_check(config, [img], by_image, {"car": "c", "truck": "t"},
                           {"car": "vehicle", "truck": "vehicle"})
    finally:
        model_loader.create_scene_model = original
    return by_image["f.png"], model.peak


def test_parallel_matches_sequential(tmp_path):
    seq, peak_seq = run(tmp_path, False)
    par, peak_par = run(tmp_path, True)
    assert [d["class_name"] for d in seq] == [d["class_name"] for d in par]
    assert [d.get("conflict_check") for d in seq] == [d.get("conflict_check") for d in par]
    assert peak_seq == 1
