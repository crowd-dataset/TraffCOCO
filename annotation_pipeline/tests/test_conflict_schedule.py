"""Scheduling settings of the verification (questions per frame and frames at once) change nothing but timing."""

import copy
import threading
import time
from types import SimpleNamespace

from PIL import Image

import annotation_pipeline.models.vlm.model_loader as model_loader
from annotation_pipeline.pipeline.conflict_check import run_conflict_check


class FakeModel:
    """A served model: answers by the first option that names a truck, else A; counts concurrent calls."""

    parallel_requests = True

    def __init__(self):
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
        time.sleep(0.02)
        with self.lock:
            self.active -= 1
        return {"responses": [pick]}


def run(tmp_path, name, **params):
    frames = []
    for k in range(4):
        img = tmp_path / f"f{k}.png"
        Image.new("RGB", (400, 300), (40 * k, 0, 0)).save(img)
        frames.append(img)
    dets = [
        {"class_name": "car", "bbox": [10 + 60 * k, 100, 60 + 60 * k, 160], "class_id": "c"} for k in range(5)
    ]
    model = FakeModel()
    original = model_loader.create_scene_model
    model_loader.create_scene_model = lambda config: model
    out = tmp_path / name
    try:
        config = SimpleNamespace(paths=SimpleNamespace(outputs=out), pipeline=SimpleNamespace(**params))
        by_image = {p.name: copy.deepcopy(dets) for p in frames}
        counts = run_conflict_check(config, frames, by_image, {"car": "c", "truck": "t"},
                                    {"car": "vehicle", "truck": "vehicle"})
    finally:
        model_loader.create_scene_model = original
    records = {p.name: p.read_text() for p in sorted((out / "conflict_check").glob("*.json"))}
    return by_image, counts, records, model.peak


def test_frames_at_once_match_one_by_one(tmp_path):
    base = run(tmp_path, "base")
    fast = run(tmp_path, "fast", verification_parallel_questions=2, verification_parallel_frames=3)
    assert base[0] == fast[0]
    assert base[1] == fast[1]
    assert base[2] == fast[2] and len(base[2]) == 4
    assert fast[3] > 2  # several frames' questions were in flight together


def test_defaults_keep_one_frame_at_a_time(tmp_path):
    by_image, counts, records, peak = run(tmp_path, "default")
    assert counts["checked"] > 0
    assert peak <= 16
