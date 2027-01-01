"""Message format of the scene's first question, and the switch that asks for each kind of object once.

Run: PYTHONPATH=. uv run --offline --no-project --with pytest --with loguru \
    pytest annotation_pipeline/tests/test_vllm_message_format.py
"""

import base64
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name, path):
    """Load a module from its file: importing it through its package would load every model backend."""

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vllm_client = _load("vllm_client_format_test", ROOT / "annotation_pipeline/models/vlm/vllm_client.py")
VllmVL = vllm_client.VllmVL

DONE = [b'data: {"choices": [{"index": 0, "delta": {"content": "[]"}, "finish_reason": "stop"}]}\n',
        b"data: [DONE]\n"]


class FakeResponse:
    def __enter__(self):
        return iter(DONE)

    def __exit__(self, *a):
        return False


@pytest.fixture
def sent(monkeypatch):
    bodies = []

    def urlopen(req, timeout=None):
        bodies.append(req.data)
        return FakeResponse()

    monkeypatch.setattr(vllm_client.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(vllm_client, "_looping", lambda text: False)
    return bodies


def todays_body(image: Path, prompt: str) -> bytes:
    """The request body exactly as the client built it before the message-format option."""

    data = base64.b64encode(image.read_bytes()).decode()
    body = {
        "model": "Qwen/Qwen3-VL-8B-Instruct",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
            {"type": "text", "text": prompt},
        ]}],
        "max_tokens": 4000,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "repetition_penalty": 1.05,
    }
    return json.dumps(body).encode()


def ask(client, image, prompt, kind):
    client.loaded = True
    client.infer([image], prompt, kind=kind)


def test_default_body_is_todays_byte_for_byte(sent, tmp_path):
    image = tmp_path / "f.png"
    image.write_bytes(b"\x89PNG fake")
    client = VllmVL("Qwen/Qwen3-VL-8B-Instruct")
    for kind in ("scene_first", "scene_follow_up", "check_verify", "other"):
        ask(client, image, "List the objects.", kind)
    assert sent == [todays_body(image, "List the objects.")] * 4


@pytest.mark.parametrize("fmt", ["system_text", "text_first"])
def test_new_formats_change_only_the_scene_first_question(sent, tmp_path, fmt):
    image = tmp_path / "f.png"
    image.write_bytes(b"\x89PNG fake")
    client = VllmVL("Qwen/Qwen3-VL-8B-Instruct", scene_first_format=fmt)
    ask(client, image, "List the objects.", "scene_first")
    for kind in ("scene_follow_up", "check_verify", "occupants"):
        ask(client, image, "Other question.", kind)
    first = json.loads(sent[0])
    url = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
    image_part = {"type": "image_url", "image_url": {"url": url}}
    if fmt == "system_text":
        assert first["messages"] == [{"role": "system", "content": "List the objects."},
                                     {"role": "user", "content": [image_part]}]
    else:
        assert first["messages"] == [{"role": "user", "content": [
            {"type": "text", "text": "List the objects."}, image_part]}]
    assert {k: v for k, v in first.items() if k != "messages"} == {
        k: v for k, v in json.loads(todays_body(image, "x")).items() if k != "messages"}
    assert sent[1:] == [todays_body(image, "Other question.")] * 3


def test_unknown_format_is_refused():
    with pytest.raises(ValueError):
        VllmVL("Qwen/Qwen3-VL-8B-Instruct", scene_first_format="image_last")


def test_one_entry_per_kind_switch(monkeypatch):
    scene = pytest.importorskip("annotation_pipeline.pipeline.scene_understanding")
    instruction = (ROOT / "annotation_pipeline/prompts/scene_compact.txt").read_text(encoding="utf-8")
    changed = scene.one_entry_per_kind(instruction)
    assert "List each kind of object once" in changed
    assert "Keep separate entries when appearance" not in changed
    assert changed.count("\n") == instruction.count("\n") + 2
    with pytest.raises(ValueError):
        scene.one_entry_per_kind("an instruction without the anchor sentences")

    class Paths:
        prompts = ROOT / "annotation_pipeline/prompts"

    class Models:
        scene_understanding_prompt = "scene_compact.txt"
        scene_one_entry_per_kind = False

    class Config:
        paths, models = Paths, Models

    class Model:
        model_name = "fake"

    off = scene.SceneUnderstandingEngine(Config, Model())
    assert off.scene_prompt == scene.load_prompt("scene_compact.txt", prompts_dir=Paths.prompts)
    Models.scene_one_entry_per_kind = True
    on = scene.SceneUnderstandingEngine(Config, Model())
    assert on.scene_prompt == scene.one_entry_per_kind(off.scene_prompt)
