"""
Scene VLM served by vLLM (OpenAI-compatible HTTP API).

The Hugging Face backends run one batch of a few frames at a time, in
4-bit, and a batch waits for its longest answer: the scene stage took
2.8 h of the 4.4 h for 100 CROWD frames (2026-11-20). A vLLM server keeps
many requests in flight and batches them token by token, so this client
sends each image as its own request, all at once (up to
``max_concurrency``), and returns the answers in order in the same
dictionary as HFVLM.infer.

Answers are streamed: one that starts repeating entries
(``RepeatedEntryStop.looping``, the same test as the HF backends) is cut
off by closing its stream, and the cut-off text is returned as the HF
backends return it.

Start the server first, e.g.
  vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8011 --max-model-len 16384 \
      --limit-mm-per-prompt '{"image": 1}' --gpu-memory-utilization 0.4
and set ``models.vllm_url`` (default http://127.0.0.1:8011/v1).
"""

from __future__ import annotations

import base64
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from custom_logger import CustomLogger

logger = CustomLogger(__name__)

LOOP_CHECK_EVERY = 200  # characters between loop checks


def _looping(text: str) -> bool:
    from annotation_pipeline.models.vlm.hf_vlm import RepeatedEntryStop

    return RepeatedEntryStop(None, 0).looping(text)


class VllmVL:
    """Same interface as the HF scene backends: load(), infer(image_paths, prompt), unload()."""

    def __init__(
        self,
        model_id: str,
        url: str = "http://127.0.0.1:8011/v1",
        max_new_tokens: int = 4000,
        repetition_penalty: float | None = 1.05,
        max_concurrency: int = 64,
        # A request waits in the server's queue with no data until it is
        # scheduled; with 100 frames in flight that took over 900 s
        # (2026-11-29, a whole batch lost), so allow an hour.
        timeout: float = 3600,
    ) -> None:
        self.model_id = model_id
        self.model_name = model_id
        self.url = url.rstrip("/")
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty
        self.max_concurrency = max_concurrency
        self.timeout = timeout
        self.loaded = False
        self.stopped = 0
        # Callers may send several requests at once (conflict check).
        self.parallel_requests = True

    def load(self) -> None:
        with urllib.request.urlopen(f"{self.url}/models", timeout=30) as r:
            served = [m["id"] for m in json.load(r).get("data", [])]
        if self.model_id not in served:
            raise RuntimeError(f"vLLM at {self.url} serves {served}, not {self.model_id}")
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def _one(self, image_path: Path, prompt: str) -> tuple[str, int]:
        data = base64.b64encode(Path(image_path).read_bytes()).decode()
        mime = "image/png" if str(image_path).lower().endswith(".png") else "image/jpeg"
        body = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
                {"type": "text", "text": prompt},
            ]}],
            "max_tokens": self.max_new_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.repetition_penalty is not None:
            body["repetition_penalty"] = self.repetition_penalty
        req = urllib.request.Request(
            f"{self.url}/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        text, tokens, checked = "", 0, 0
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                if chunk.get("usage"):
                    tokens = chunk["usage"].get("completion_tokens", tokens)
                for choice in chunk.get("choices") or []:
                    text += (choice.get("delta") or {}).get("content") or ""
                if len(text) - checked >= LOOP_CHECK_EVERY:
                    checked = len(text)
                    if _looping(text):
                        self.stopped += 1
                        break  # closing the stream aborts the request on the server
        return text, tokens

    def _safe_one(self, image_path: Path, prompt: str) -> tuple[str, int]:
        """One request, tried twice; a failure gives an empty answer for that image only."""

        for attempt in (1, 2):
            try:
                return self._one(image_path, prompt)
            except Exception as exc:
                logger.warning("vLLM request for '{}' failed (try {}): {}", Path(image_path).name, attempt, exc)
        return "", 0

    def infer(self, image_paths: list[Path] | Path, prompt: str) -> dict[str, Any]:
        if isinstance(image_paths, (str, Path)):
            image_paths = [Path(image_paths)]
        if not self.loaded:
            raise RuntimeError("Model has not been loaded.")
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max(1, min(self.max_concurrency, len(image_paths)))) as pool:
            results = list(pool.map(lambda p: self._safe_one(p, prompt), image_paths))
        elapsed = time.perf_counter() - start
        responses = [t for t, _ in results]
        tokens = [n for _, n in results]
        logger.info("vLLM: {} image(s) in {:.1f} s, {} tokens", len(image_paths), elapsed, sum(tokens))
        return {
            "responses": responses,
            "generation_time": elapsed,
            "generated_tokens": max(tokens, default=0),
            "total_tokens": sum(tokens),
        }
