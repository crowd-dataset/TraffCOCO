"""Usage record of the vLLM client: same text returned, counters that add up, servers without usage.

Run: PYTHONPATH=. uv run --offline --no-project --with pytest --with loguru \
    pytest annotation_pipeline/tests/test_vllm_usage.py
"""

import importlib.util
import json
from pathlib import Path

import pytest

from annotation_pipeline.pipeline.vlm_usage import infer_as, reset_usage, usage_summary, write_usage

# Load the client module from its file: importing it through its package would load every model backend.
_SPEC = importlib.util.spec_from_file_location(
    "vllm_client_under_test", Path(__file__).resolve().parents[1] / "models" / "vlm" / "vllm_client.py")
vllm_client = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(vllm_client)
VllmVL = vllm_client.VllmVL


def sse(pieces, usage=None, finish="stop"):
    """Server-sent events as vLLM streams them: content chunks, a finish chunk, then a usage chunk with no
    choices (the last chunk, when ``include_usage`` is on)."""

    lines = []
    for p in pieces:
        lines.append({"choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]})
    lines.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    if usage is not None:
        lines.append({"choices": [], "usage": usage})
    out = [f"data: {json.dumps(x)}\n".encode() for x in lines] + [b"\n", b"data: [DONE]\n"]
    return out


class FakeResponse:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return iter(self.lines)

    def __exit__(self, *a):
        return False


@pytest.fixture
def client(monkeypatch, tmp_path):
    streams = []

    def urlopen(req, timeout=None):
        return FakeResponse(streams.pop(0))

    monkeypatch.setattr(vllm_client.urllib.request, "urlopen", urlopen)
    # The client's loop test lives in the Hugging Face backend module (torch); the same rule for entries:
    # three identical entries count as a loop.
    monkeypatch.setattr(vllm_client, "_looping", lambda text: text.count('"description":"same"') >= 3)
    img = tmp_path / "f.png"
    img.write_bytes(b"\x89PNG fake")
    c = VllmVL("m")
    c.loaded = True
    reset_usage()
    yield c, streams, img
    reset_usage()


ANSWER = ['[\n{"observed_object":"car","description":"red car"}', ',\n{"observed_object":"bus","description":"x"}\n]']


def test_same_text_with_and_without_usage(client):
    c, streams, img = client
    streams.append(sse(ANSWER, usage={"prompt_tokens": 900, "completion_tokens": 30, "total_tokens": 930}))
    with_usage = c.infer([img], "p", kind="scene_first")
    streams.append(sse(ANSWER, usage=None))
    without = c.infer([img], "p", kind="scene_first")
    assert with_usage["responses"] == without["responses"] == ["".join(ANSWER)]
    assert with_usage["total_tokens"] == 30 and without["total_tokens"] == 0


def test_counters_add_up(client, tmp_path):
    c, streams, img = client
    for n in (10, 20, 30):
        streams.append(sse(ANSWER, usage={"prompt_tokens": 100, "completion_tokens": n}))
    c.infer([img, img], "p", kind="scene_first")
    c.infer([img], "p", kind="check_verify")
    streams.append(sse(["A"], usage={"prompt_tokens": 50, "completion_tokens": 4000}, finish="length"))
    c.infer(img, "p", kind="check_verify")
    loop = '{"observed_object":"sign","description":"same"},' * 40
    streams.append(sse([loop[i:i + 50] for i in range(0, len(loop), 50)], usage=None))
    c.infer([img], "p")  # no kind: the default
    s = usage_summary()
    k = s["kinds"]
    assert k["scene_first"]["calls"] == 2 and k["scene_first"]["completion_tokens"] == 30
    assert k["check_verify"]["calls"] == 2 and k["check_verify"]["prompt_tokens"] == 150
    assert k["check_verify"]["finish_reasons"] == {"stop": 1, "length": 1}
    assert k["other"]["loop_stops"] == 1 and k["other"]["finish_reasons"] == {"loop_stop": 1}
    assert k["other"]["no_usage"] == 1 and k["scene_first"]["content_chunks"] == 4  # two pieces per answer
    t = s["total"]
    for field in ("calls", "prompt_tokens", "completion_tokens", "completion_chars", "content_chunks", "loop_stops",
                  "no_usage"):
        assert t[field] == sum(u[field] for u in k.values())
    assert t["calls"] == 5 and sum(t["finish_reasons"].values()) == 5
    path = write_usage(tmp_path / "vlm_usage.json")
    assert json.loads(path.read_text())["total"]["calls"] == 5


def test_server_without_usage_still_works(client):
    c, streams, img = client
    streams.append(sse(ANSWER, usage=None, finish=None))
    out = c.infer([img], "p", kind="scene_follow_up")
    assert out["responses"] == ["".join(ANSWER)] and out["generated_tokens"] == 0
    u = usage_summary()["kinds"]["scene_follow_up"]
    assert u["calls"] == 1 and u["no_usage"] == 1 and u["finish_reasons"] == {"none": 1}


def test_failed_request_is_counted_and_gives_empty_answer(client):
    c, streams, img = client  # no stream queued: urlopen raises IndexError twice
    assert c.infer([img], "p", kind="recovery")["responses"] == [""]
    assert usage_summary()["kinds"]["recovery"]["finish_reasons"] == {"error": 2}


def test_infer_as_passes_kind_only_to_recording_models():
    class Plain:
        def infer(self, image_paths, prompt):
            return {"responses": [prompt]}

    class Recording:
        records_usage = True

        def infer(self, image_paths, prompt, kind="other"):
            return {"responses": [kind]}

    assert infer_as(Plain(), "scene_first", image_paths=[], prompt="p")["responses"] == ["p"]
    assert infer_as(Recording(), "scene_first", image_paths=[], prompt="p")["responses"] == ["scene_first"]
    assert write_usage is not None
