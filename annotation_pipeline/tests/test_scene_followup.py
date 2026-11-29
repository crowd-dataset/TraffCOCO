"""The follow-up question for looping scene answers is asked once per batch, not once per frame."""

from pathlib import Path
from types import SimpleNamespace

from annotation_pipeline.pipeline.scene_understanding import SceneUnderstandingEngine


class FakeModel:
    def __init__(self):
        self.calls = []

    def infer(self, image_paths, prompt):
        self.calls.append(list(image_paths))
        answers = {
            "a.png": '[{"observed_object":"bus","object_group":"vehicle","description":"x"}]',
            "b.png": '[{"observed_object":"cyclist","object_group":"road_user","description":"y"}]',
        }
        return {"responses": [answers[p.name] for p in image_paths], "generation_time": 1.0, "generated_tokens": 5}


def test_one_call_for_all_looping_frames(tmp_path):
    engine = SceneUnderstandingEngine.__new__(SceneUnderstandingEngine)
    engine.model = FakeModel()
    engine.config = SimpleNamespace(pipeline=SimpleNamespace(save_raw_outputs=False))
    engine.last_generation_time = 0.0
    engine.last_generated_tokens = 0
    car = {"object_id": 1, "observed_object": "car", "object_group": "vehicle", "description": "c"}
    looping = {Path("a.png"): [car], Path("b.png"): [car]}
    out = engine._ask_for_missing_objects_batch(looping, tmp_path)
    assert len(engine.model.calls) == 1 and len(engine.model.calls[0]) == 2
    assert [o["observed_object"] for o in out[Path("a.png")]] == ["bus"]
    assert [o["observed_object"] for o in out[Path("b.png")]] == ["cyclist"]
    assert out[Path("a.png")][0]["object_id"] == 2
