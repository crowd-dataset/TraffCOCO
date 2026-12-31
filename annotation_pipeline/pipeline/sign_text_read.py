"""
Text read per traffic-sign box: one question on the crop of each box, asked one box at a time.

For every box whose class is a traffic sign (ontology super-category ``traffic_sign``) and whose shorter side is at
least ``min_side`` pixels, the VLM is shown the box in its context and asked whether the sign carries text, what the
text says, in which language and what the sign means. The answer is stored with that box, so every text belongs to
one box (``detection["sign_text_read"]``).

Privacy: only traffic signs are read. Shop signs, billboards, advertisements and number plates are never asked, by
class name as well as by group, even if a class of that kind were ever placed in the traffic-sign group.

The answer is one compact line of JSON; the meaning is asked only for signs with text (for signs without text it
was guessed). For a served VLM the questions of a whole run go out on a fixed schedule, ``workers`` at a time, in
the same order every run (frame by frame, box by box), as the verification questions do. Off by default (config
``read_sign_text``).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from PIL import Image

from annotation_pipeline.pipeline.conflict_check import _box, _label, _response_text, make_crop
from annotation_pipeline.pipeline.vlm_usage import infer_as

SIGN_GROUP = "traffic_sign"
NEVER_READ = frozenset({"shop_sign", "billboard"})
NEVER_READ_WORDS = ("plate", "billboard", "shop", "advert", "poster")
MIN_WINDOW = 200
ANSWER_TOKENS = 128
WORKERS = 16
KIND = "sign_text"
PROMPT = (
    "The red box marks a traffic sign. Read only the sign inside the red box. Reply with one line of compact JSON "
    'and nothing else. If the sign has no text: {"text_present":false}. If it has text: '
    '{"text_present":true,"text":"the exact text, its lines joined by a space",'
    '"language":"language code(s), e.g. en or ar,en","meaning":"what it tells road users, at most 10 words"}'
)
FIELDS = ("text_present", "text", "language", "meaning")


def may_read(label: str, class_groups: dict[str, str] | None) -> bool:
    """Whether a box of this class may be read: a traffic sign, never a shop sign, billboard, advert or plate."""
    name = (label or "").lower()
    if name in NEVER_READ or any(word in name for word in NEVER_READ_WORDS):
        return False
    return (class_groups or {}).get(label) == SIGN_GROUP


def short_side(detection: dict[str, Any]) -> float | None:
    box = _box(detection)
    return None if box is None else min(box[2] - box[0], box[3] - box[1])


def boxes_to_read(detections: list[dict[str, Any]], class_groups: dict[str, str] | None,
                  min_side: float) -> list[int]:
    """Indices of the boxes to read, in order."""
    out = []
    for i, detection in enumerate(detections):
        side = short_side(detection)
        if side is not None and side >= min_side and may_read(_label(detection), class_groups):
            out.append(i)
    return out


def parse_reply(reply: str) -> dict[str, Any]:
    """The answer's fields and a status: ``ok``, ``cut_off`` (the JSON never closes) or ``unparsable``."""
    text = (reply or "").strip()
    start = text.find("{")
    if start < 0:
        return {"status": "unparsable"}
    end = text.rfind("}")
    if end < start:
        return {"status": "cut_off"}
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        # A JSON object that opens but never closes properly at the end of the reply was cut off.
        return {"status": "cut_off" if not re.search(r"}\s*(```)?\s*$", text) else "unparsable"}
    if not isinstance(data, dict) or "text_present" not in data:
        return {"status": "unparsable"}
    present = data["text_present"]
    if isinstance(present, str):
        present = present.strip().lower() in ("true", "yes")
    present = bool(present)

    def field(key):
        return str(data.get(key) or "").strip() if present else ""

    return {"status": "ok", "text_present": present, "text": field("text"), "language": field("language"),
            "meaning": field("meaning")}


def ask(model: Any, crop: Path) -> str:
    if getattr(model, "per_call_budget", False):
        result = infer_as(model, KIND, image_paths=[crop], prompt=PROMPT, max_new_tokens=ANSWER_TOKENS)
    else:
        old = model.max_new_tokens
        model.max_new_tokens = ANSWER_TOKENS
        try:
            result = infer_as(model, KIND, image_paths=[crop], prompt=PROMPT)
        finally:
            model.max_new_tokens = old
    return _response_text(result)


def read_many(model: Any, frames: list[tuple[str, Path, list[dict[str, Any]]]],
              class_groups: dict[str, str] | None, out_dir: Path, min_side: float,
              workers: int = WORKERS) -> list[dict[str, Any]]:
    """Ask every readable sign box of several frames (``(stem, image path, detections)``), ``workers`` questions at
    a time on a fixed schedule (frame by frame, box by box; one at a time unless the model is served); store each
    answer with its box and return one record per box in that order (frame, index, class, box, short side, seconds
    of its question, raw reply and the parsed fields)."""
    jobs = []
    for stem, image_path, detections in frames:
        wanted = boxes_to_read(detections, class_groups, min_side)
        if not wanted:
            continue
        with Image.open(image_path) as image:
            for i in wanted:
                crop = make_crop(image, _box(detections[i]), Path(out_dir) / "crops" / f"{stem}_text{i}.png",
                                 MIN_WINDOW)
                jobs.append((stem, detections, i, crop))

    def one(job):
        started = time.perf_counter()
        reply = ask(model, job[3])
        return reply, time.perf_counter() - started

    n = workers if getattr(model, "parallel_requests", False) else 1
    if n > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(one, jobs))
    else:
        results = [one(job) for job in jobs]
    records = []
    for (stem, detections, i, _), (reply, seconds) in zip(jobs, results):
        parsed = parse_reply(reply)
        detections[i]["sign_text_read"] = parsed
        records.append({"frame": stem, "index": i, "label": _label(detections[i]),
                        "bbox": list(_box(detections[i])), "short_side": short_side(detections[i]),
                        "seconds": round(seconds, 3), "reply": reply, **parsed})
    return records


def use_as_sign_text(detections: list[dict[str, Any]]) -> int:
    """Let each box's own reading decide the text the export writes (``sign_text``): a parsed answer with text
    replaces it, a parsed answer without text removes it; an unparsable or cut-off answer leaves it as it was.
    Returns the number of boxes changed."""
    changed = 0
    for detection in detections:
        read = detection.get("sign_text_read")
        if not read or read.get("status") != "ok":
            continue
        before = detection.get("sign_text")
        if read["text_present"]:
            detection["sign_text"] = {k: read[k] for k in ("text", "language", "meaning") if read.get(k)}
        else:
            detection.pop("sign_text", None)
        changed += detection.get("sign_text") != before
    return changed


def read_sign_texts(model: Any, image_path: Path, image_stem: str, detections: list[dict[str, Any]],
                    class_groups: dict[str, str] | None, out_dir: Path, min_side: float,
                    workers: int = WORKERS) -> list[dict[str, Any]]:
    """The readable sign boxes of one frame (see ``read_many``)."""
    return read_many(model, [(image_stem, Path(image_path), detections)], class_groups, out_dir, min_side, workers)
