"""Frames checked at once: a sign description is asked with nothing else in flight, its budget travels with the
request, and the decisions and records equal those of one frame at a time."""

import copy
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from PIL import Image

import annotation_pipeline.models.vlm.model_loader as model_loader
from annotation_pipeline.pipeline import conflict_check as cc


class FakeServed:
    """A served model with a usage record and a per-call budget; notes any request in flight during a description."""

    parallel_requests = True
    records_usage = True
    per_call_budget = True

    def __init__(self):
        self.max_new_tokens = 8
        self.active = self.peak = 0
        self.describe_with_company = 0
        self.describe_budgets = []
        self.lock = threading.Lock()

    def load(self):
        pass

    def unload(self):
        pass

    def infer(self, image_paths, prompt, kind=None, max_new_tokens=None):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            if kind == "sign_describe":
                self.describe_budgets.append(max_new_tokens)
        time.sleep(0.01)
        with self.lock:
            if kind == "sign_describe" and self.active > 1:
                self.describe_with_company += 1
            self.active -= 1
        if kind == "sign_describe":
            return {"responses": ["a red octagon with white letters"]}
        lines = [line for line in prompt.splitlines() if line[:2] in {f"{c})" for c in "ABCDEFGHIJKL"}]
        pick = next((line[0] for line in lines if "truck" in line or "stop" in line), "A")
        return {"responses": [pick]}


def run(tmp_path, monkeypatch, name, **params):
    monkeypatch.setattr(cc, "_sign_index", lambda config, sign_classes: (None, list(sign_classes), None))
    monkeypatch.setattr(cc, "nearest_sign_classes", lambda *a, **k: ["stop_sign", "yield_sign"])
    frames = []
    for k in range(4):
        img = tmp_path / f"f{k}.png"
        Image.new("RGB", (400, 300), (40 * k, 0, 0)).save(img)
        frames.append(img)
    dets = [{"class_name": "car", "bbox": [10 + 60 * k, 100, 60 + 60 * k, 160], "class_id": "c"} for k in range(4)]
    dets += [{"class_name": "speed_limit_sign", "bbox": [300, 20 + 40 * k, 330, 50 + 40 * k], "class_id": "s"}
             for k in range(2)]
    model = FakeServed()
    monkeypatch.setattr(model_loader, "create_scene_model", lambda config: model)
    out = tmp_path / name
    config = SimpleNamespace(paths=SimpleNamespace(outputs=out), pipeline=SimpleNamespace(**params))
    by_image = {p.name: copy.deepcopy(dets) for p in frames}
    groups = {"car": "vehicle", "truck": "vehicle", "speed_limit_sign": "traffic_sign", "stop_sign": "traffic_sign",
              "yield_sign": "traffic_sign"}
    signs = {n: {"text": n, "hint": ""} for n in ("speed_limit_sign", "stop_sign", "yield_sign")}
    counts = cc.run_conflict_check(config, frames, by_image, {"car": "c", "truck": "t", "stop_sign": "s"}, groups,
                                   sign_classes=signs)
    records = {p.name: p.read_text() for p in sorted((out / "conflict_check").glob("*.json"))}
    return by_image, counts, records, model


def test_descriptions_alone_and_same_results(tmp_path, monkeypatch):
    base = run(tmp_path, monkeypatch, "base")
    fast = run(tmp_path, monkeypatch, "fast", verification_parallel_frames=3)
    assert base[0] == fast[0] and base[1] == fast[1] and base[2] == fast[2]
    assert base[1]["sign_type_changed"] == 8  # every sign box was described and asked its type
    assert fast[3].describe_with_company == 0
    assert fast[3].peak > 1  # other requests did run side by side
    assert set(base[3].describe_budgets) == set(fast[3].describe_budgets) == {cc.SIGN_DESCRIBE_TOKENS}
    assert base[3].max_new_tokens == fast[3].max_new_tokens == cc.ANSWER_TOKENS


def test_exclusive_kind_waits_for_and_blocks_others():
    inner = FakeServed()
    gated = cc._ExclusiveKinds(inner)

    def call(k):
        kind = "sign_describe" if k % 5 == 0 else "check_verify"
        return gated.infer(image_paths=[], prompt="A) truck", kind=kind)

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(call, range(60)))
    assert inner.describe_with_company == 0
    assert inner.peak > 1
    gated.max_new_tokens = 5  # attributes reach the wrapped model
    assert inner.max_new_tokens == 5


def test_model_without_per_call_budget_keeps_old_path(tmp_path, monkeypatch):
    by_image, counts, records, model = run(tmp_path, monkeypatch, "old")
    FakeServed.per_call_budget = False
    try:
        by_old, counts_old, records_old, model_old = run(tmp_path, monkeypatch, "old2")
    finally:
        FakeServed.per_call_budget = True
    assert by_image == by_old and counts == counts_old and records == records_old
    assert model_old.describe_budgets == [None] * len(model_old.describe_budgets)
    assert model_old.max_new_tokens == cc.ANSWER_TOKENS
