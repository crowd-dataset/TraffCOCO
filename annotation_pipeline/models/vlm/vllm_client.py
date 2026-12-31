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

Usage record: every request adds its prompt and completion tokens, seconds, finish reason and whether the loop
test closed its stream to a counter per kind of call (``kind``: the scene's first answer, its follow-up, each kind
of verification question, ...), kept in ``annotation_pipeline/pipeline/vlm_usage.py``, which also writes the
summary. Each scene answer also gets one log line. The record never changes a request or the text returned. A
server that sends no usage leaves the token counts out (counted as ``no_usage``).

Message format of the scene's first question (``scene_first_format``, config key
``scene_understanding.vllm_message_format``): ``image_first`` (the default: one user message with the image and then
the text, as every other question), ``system_text`` (the instruction as a system message; the user message holds
only the image) or ``text_first`` (one user message with the text and then the image). The server's prefix cache
reuses only what is equal from the start of a request, so the last two let every frame share the instruction's
tokens. All other questions keep the default.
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

from annotation_pipeline.pipeline.vlm_usage import DEFAULT_KIND, record as _record

logger = CustomLogger(__name__)

LOOP_CHECK_EVERY = 200  # characters between loop checks
MESSAGE_FORMATS = ("image_first", "system_text", "text_first")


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
        scene_first_format: str = "image_first",
    ) -> None:
        if scene_first_format not in MESSAGE_FORMATS:
            raise ValueError(f"vllm_message_format must be one of {MESSAGE_FORMATS}, not {scene_first_format!r}")
        self.scene_first_format = scene_first_format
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
        self.records_usage = True
        # infer() takes a per-call token budget.
        self.per_call_budget = True

    def load(self) -> None:
        with urllib.request.urlopen(f"{self.url}/models", timeout=30) as r:
            served = [m["id"] for m in json.load(r).get("data", [])]
        if self.model_id not in served:
            raise RuntimeError(f"vLLM at {self.url} serves {served}, not {self.model_id}")
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def _messages(self, image_path: Path, prompt: str, kind: str) -> list[dict[str, Any]]:
        """The request's messages; the message format applies to the scene's first question only."""

        data = base64.b64encode(Path(image_path).read_bytes()).decode()
        mime = "image/png" if str(image_path).lower().endswith(".png") else "image/jpeg"
        image = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}
        text = {"type": "text", "text": prompt}
        fmt = self.scene_first_format if kind == "scene_first" else "image_first"
        if fmt == "system_text":
            return [{"role": "system", "content": prompt}, {"role": "user", "content": [image]}]
        if fmt == "text_first":
            return [{"role": "user", "content": [text, image]}]
        return [{"role": "user", "content": [image, text]}]

    def _one(self, image_path: Path, prompt: str, kind: str = DEFAULT_KIND,
             max_new_tokens: int | None = None) -> tuple[str, int]:
        body = {
            "model": self.model_id,
            "messages": self._messages(image_path, prompt, kind),
            "max_tokens": self.max_new_tokens if max_new_tokens is None else max_new_tokens,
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
        text, tokens, checked, chunks = "", 0, 0, 0
        prompt_tokens = completion_tokens = None
        finish, loop_stop = "", False
        start = time.perf_counter()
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
                    prompt_tokens = chunk["usage"].get("prompt_tokens", prompt_tokens)
                    completion_tokens = chunk["usage"].get("completion_tokens", completion_tokens)
                for choice in chunk.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content") or ""
                    text += piece
                    chunks += bool(piece)
                    finish = choice.get("finish_reason") or finish
                if len(text) - checked >= LOOP_CHECK_EVERY:
                    checked = len(text)
                    if _looping(text):
                        self.stopped += 1
                        loop_stop = True
                        break  # closing the stream aborts the request on the server
        seconds = time.perf_counter() - start
        finish = "loop_stop" if loop_stop else (finish or "none")
        _record(kind, prompt_tokens, completion_tokens, seconds, finish, loop_stop, len(text), chunks)
        if kind.startswith("scene"):
            logger.info(
                "vLLM answer: frame '{}' kind {} finish {} prompt_tokens {} completion_tokens {} chunks {} chars {} "
                "seconds {:.1f} loop_stop {}",
                Path(image_path).name, kind, finish, prompt_tokens, completion_tokens, chunks, len(text), seconds,
                loop_stop,
            )
        return text, tokens

    def _safe_one(self, image_path: Path, prompt: str, kind: str = DEFAULT_KIND,
                  max_new_tokens: int | None = None) -> tuple[str, int]:
        """One request, tried twice; a failure gives an empty answer for that image only."""

        for attempt in (1, 2):
            start = time.perf_counter()
            try:
                return self._one(image_path, prompt, kind, max_new_tokens)
            except Exception as exc:
                _record(kind, None, None, time.perf_counter() - start, "error", False, 0)
                logger.warning("vLLM request for '{}' failed (try {}): {}", Path(image_path).name, attempt, exc)
        return "", 0

    def infer(self, image_paths: list[Path] | Path, prompt: str, kind: str = DEFAULT_KIND,
              max_new_tokens: int | None = None) -> dict[str, Any]:
        """Answer ``prompt`` for each image; ``max_new_tokens`` overrides the client's budget for this call only
        (callers that share the client across threads must not change ``self.max_new_tokens``)."""
        if isinstance(image_paths, (str, Path)):
            image_paths = [Path(image_paths)]
        if not self.loaded:
            raise RuntimeError("Model has not been loaded.")
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max(1, min(self.max_concurrency, len(image_paths)))) as pool:
            results = list(pool.map(lambda p: self._safe_one(p, prompt, kind, max_new_tokens), image_paths))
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
