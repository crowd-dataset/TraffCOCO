"""A per-call token budget of the vLLM client: concurrent calls keep their own budgets, the client's stays.

Run: PYTHONPATH=. uv run --offline --no-project --with pytest --with loguru \
    pytest annotation_pipeline/tests/test_vllm_budget.py
"""

import importlib.util
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Load the client module from its file: importing it through its package would load every model backend.
_SPEC = importlib.util.spec_from_file_location(
    "vllm_client_budget_test", Path(__file__).resolve().parents[1] / "models" / "vlm" / "vllm_client.py")
vllm_client = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(vllm_client)


class FakeResponse:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return iter(self.lines)

    def __exit__(self, *a):
        return False


def test_concurrent_calls_keep_their_own_budget(monkeypatch, tmp_path):
    seen = []
    lock = threading.Lock()

    def urlopen(req, timeout=None):
        body = json.loads(req.data)
        prompt = body["messages"][0]["content"][1]["text"]
        time.sleep(0.01)  # let the calls overlap
        with lock:
            seen.append((prompt, body["max_tokens"]))
        chunk = {"choices": [{"index": 0, "delta": {"content": "A"}, "finish_reason": "stop"}]}
        return FakeResponse([f"data: {json.dumps(chunk)}\n".encode(), b"data: [DONE]\n"])

    monkeypatch.setattr(vllm_client.urllib.request, "urlopen", urlopen)
    img = tmp_path / "f.png"
    img.write_bytes(b"\x89PNG fake")
    c = vllm_client.VllmVL("m")
    c.loaded = True
    c.max_new_tokens = 8
    assert c.per_call_budget

    def call(k):
        if k % 2:
            return c.infer([img], f"long {k}", kind="sign_describe", max_new_tokens=48)
        return c.infer([img], f"short {k}", kind="check_verify")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(call, range(40)))
    assert len(seen) == 40
    assert all(budget == (48 if prompt.startswith("long") else 8) for prompt, budget in seen)
    assert c.max_new_tokens == 8
