"""Usage record of the served VLM: counters per kind of call, for one process.

The vLLM client (``annotation_pipeline/models/vlm/vllm_client.py``) adds every request: prompt and completion
tokens, seconds, finish reason, and whether its loop test closed the stream. Callers name the kind of call with
``infer_as`` (the scene's first answer, its follow-up, each kind of verification question, ...); a model without a
usage record is called exactly as before. ``write_usage`` writes the summary next to the export. Standard library
only, so that the pipeline stages can import it without loading a model backend.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

DEFAULT_KIND = "other"

_USAGE_LOCK = threading.Lock()
_USAGE: dict[str, dict[str, Any]] = {}


def record(kind: str, prompt_tokens: int | None, completion_tokens: int | None, seconds: float,
           finish: str, loop_stop: bool, chars: int, chunks: int = 0) -> None:
    """Add one request to the counters of its kind (thread-safe).

    ``chunks``: content pieces of the stream, about one token each, which also count an answer whose stream was
    closed before the server sent its usage (a loop stop).
    """

    with _USAGE_LOCK:
        u = _USAGE.setdefault(kind, {
            "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "completion_chars": 0, "content_chunks": 0,
            "seconds": 0.0, "finish_reasons": {}, "loop_stops": 0, "no_usage": 0,
        })
        u["calls"] += 1
        u["seconds"] += seconds
        u["completion_chars"] += chars
        u["content_chunks"] += chunks
        u["finish_reasons"][finish] = u["finish_reasons"].get(finish, 0) + 1
        u["loop_stops"] += int(loop_stop)
        if prompt_tokens is None and completion_tokens is None:
            u["no_usage"] += 1
        u["prompt_tokens"] += prompt_tokens or 0
        u["completion_tokens"] += completion_tokens or 0


def usage_summary() -> dict[str, Any]:
    """Counters per kind of call, and their total, for this process."""

    with _USAGE_LOCK:
        kinds = json.loads(json.dumps(_USAGE))
    total: dict[str, Any] = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "completion_chars": 0,
                             "content_chunks": 0, "seconds": 0.0, "finish_reasons": {}, "loop_stops": 0, "no_usage": 0}
    for u in kinds.values():
        for k, v in u.items():
            if k == "finish_reasons":
                for reason, n in v.items():
                    total[k][reason] = total[k].get(reason, 0) + n
            else:
                total[k] += v
    return {"kinds": kinds, "total": total}


def reset_usage() -> None:
    with _USAGE_LOCK:
        _USAGE.clear()


def write_usage(path: Path) -> Path | None:
    """Write the usage summary as JSON; nothing when no request was made."""

    summary = usage_summary()
    if not summary["kinds"]:
        return None
    Path(path).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return Path(path)


def infer_as(model: Any, kind: str, **kwargs: Any) -> Any:
    """``model.infer(**kwargs)``, naming the kind of call for a model that keeps a usage record."""

    if getattr(model, "records_usage", False):
        return model.infer(kind=kind, **kwargs)
    return model.infer(**kwargs)
