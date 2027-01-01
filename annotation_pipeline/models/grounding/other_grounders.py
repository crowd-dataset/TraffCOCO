"""Grounders other than LocateAnything-3B, behind the config key ``models.grounding_backend``.

Each one has LocateAnything's interface, ``generate_batch(images, prompts) -> raw outputs``, and writes its boxes in
LocateAnything's own reply format (``<ref>name</ref><box><x1><y1><x2><y2></box>``, coordinates 0 to 1000 of the
image), so the parser, the matching to scene objects, the retry, the cache and everything after the grounding stage
stay exactly as they are. The prompt is LocateAnything's: the grounding phrases of a frame joined by ``</c>``.

* ``grounding_dino``: Grounding DINO (``IDEA-Research/grounding-dino-base``, Apache-2.0) through transformers. Each
  distinct phrase is its own query ("phrase."), so every box belongs to the phrase that was asked and no phrase is
  cut by the text length limit. The same class runs the other models of this family that transformers loads with
  the same interface (``grounding_dino.model_id``, e.g. a local copy of LLMDet or MM-Grounding-DINO). Thresholds are
  the example values of each model's own model card, set before any scoring and never chosen on scored frames;
  the defaults are Grounding DINO base's (box 0.4, text 0.3); config ``grounding_dino.box_threshold`` and
  ``text_threshold``.
* ``vlm_boxes``: the served scene VLM (Qwen3-VL-8B through vLLM) asked once per frame for the boxes of all its
  phrases as JSON. Qwen3-VL gives boxes on a 0 to 1000 grid of the image; a reply with a coordinate above 1000 is
  dropped and counted, rather than guessed.
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

from custom_logger import CustomLogger

logger = CustomLogger(__name__)

GDINO_MODEL_ID = "IDEA-Research/grounding-dino-base"
GDINO_BOX_THRESHOLD = 0.4
GDINO_TEXT_THRESHOLD = 0.3
GDINO_QUERIES_PER_PASS = 8
VLM_BOX_TOKENS = 3072
VLM_BOX_KIND = "grounding_boxes"
VLM_BOX_PROMPT = (
    "Find every instance of each of these objects in the image: {names}. Reply with JSON only: a list of "
    '{{"label": one of the names exactly as given, "bbox_2d": [x1, y1, x2, y2]}}, one entry per instance, '
    "coordinates on a 0 to 1000 grid of the image. Leave out objects that are not visible. An empty list [] if none."
)


def phrases(prompt: str) -> list[str]:
    """The distinct grounding phrases of a LocateAnything prompt, in their first order."""
    seen: list[str] = []
    for part in str(prompt or "").split("</c>"):
        name = part.strip()
        if name and name not in seen:
            seen.append(name)
    return seen


def to_reply(boxes: list[tuple[str, list[float]]]) -> str:
    """Boxes (phrase, [x1, y1, x2, y2] on the 0 to 1000 grid) in LocateAnything's reply format."""
    out = []
    for name, (x1, y1, x2, y2) in boxes:
        out.append(f"<ref>{name}</ref><box><{x1:.0f}><{y1:.0f}><{x2:.0f}><{y2:.0f}></box>")
    return "".join(out)


def parse_vlm_boxes(reply: str, names: list[str]) -> tuple[list[tuple[str, list[float]]], int]:
    """Boxes of a JSON reply whose label is one of ``names`` (case ignored); returns them and how many entries were
    dropped (unknown label, malformed box, coordinate outside 0 to 1000)."""
    text = re.sub(r"^```(?:json)?|```$", "", str(reply or "").strip(), flags=re.MULTILINE).strip()
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return [], 0
    try:
        items = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return [], 1
    lookup = {n.casefold(): n for n in names}
    boxes, dropped = [], 0
    for item in items if isinstance(items, list) else []:
        try:
            name = lookup.get(str(item.get("label", "")).strip().casefold())
            box = [float(v) for v in item.get("bbox_2d")]
        except (AttributeError, TypeError, ValueError):
            dropped += 1
            continue
        if name is None or len(box) != 4 or min(box) < 0 or max(box) > 1000:
            dropped += 1
            continue
        boxes.append((name, box))
    return boxes, dropped


class GroundingDinoGrounder:
    """Grounding DINO with one query per phrase."""

    def __init__(self, config: Any) -> None:
        settings = dict(getattr(config.models, "grounding_dino", None) or {})
        self.model_id = str(settings.get("model_id", GDINO_MODEL_ID))
        # A folder inside the repository (the default names one) is found from the project root, whatever the
        # working directory; a Hugging Face id is loaded at its pinned revision when one is given.
        if self.model_id.startswith("annotation_pipeline/"):
            self.model_id = str(Path(__file__).resolve().parents[3] / self.model_id)
        self.revision = None if Path(self.model_id).exists() else settings.get("revision")
        self.box_threshold = float(settings.get("box_threshold", GDINO_BOX_THRESHOLD))
        self.text_threshold = float(settings.get("text_threshold", GDINO_TEXT_THRESHOLD))
        self.per_pass = int(settings.get("queries_per_pass", GDINO_QUERIES_PER_PASS))
        self.model = None
        self.processor = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.model_id, revision=self.revision).to(self.device).eval()
        logger.info("Grounding DINO loaded: {} (box {}, text {}).", self.model_id, self.box_threshold,
                    self.text_threshold)

    def boxes(self, image, names: list[str]) -> list[tuple[str, list[float]]]:
        import torch

        self.load()
        width, height = image.size
        out = []
        for start in range(0, len(names), self.per_pass):
            group = names[start:start + self.per_pass]
            texts = [f"{n.lower()}." for n in group]
            inputs = self.processor(images=[image] * len(group), text=texts, return_tensors="pt",
                                    padding=True).to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            results = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=self.box_threshold, text_threshold=self.text_threshold,
                target_sizes=[(height, width)] * len(group))
            for name, result in zip(group, results):
                for box in result["boxes"].tolist():
                    x1, y1, x2, y2 = box
                    out.append((name, [max(0.0, min(1000.0, x1 / width * 1000)),
                                       max(0.0, min(1000.0, y1 / height * 1000)),
                                       max(0.0, min(1000.0, x2 / width * 1000)),
                                       max(0.0, min(1000.0, y2 / height * 1000))]))
        return out

    def generate_batch(self, images: list, prompts: list[str]) -> list[str]:
        if len(images) != len(prompts):
            raise ValueError("Number of images and prompts must match.")
        return [to_reply(self.boxes(image, phrases(prompt))) for image, prompt in zip(images, prompts)]


class VlmBoxGrounder:
    """The served scene VLM asked for boxes."""

    def __init__(self, config: Any, model: Any = None) -> None:
        self.config = config
        self.model = model
        self.dropped = 0

    def load(self) -> None:
        if self.model is None:
            from annotation_pipeline.models.vlm.model_loader import create_scene_model

            self.model = create_scene_model(self.config)
        if not getattr(self.model, "parallel_requests", False):
            raise RuntimeError("grounding_backend vlm_boxes needs the served scene VLM (vLLM).")
        if not getattr(self.model, "loaded", False):
            self.model.load()

    def generate_batch(self, images: list, prompts: list[str]) -> list[str]:
        from annotation_pipeline.pipeline.vlm_usage import infer_as

        if len(images) != len(prompts):
            raise ValueError("Number of images and prompts must match.")
        self.load()
        replies = []
        with tempfile.TemporaryDirectory() as tmp:
            for k, (image, prompt) in enumerate(zip(images, prompts)):
                names = phrases(prompt)
                if not names:
                    replies.append("")
                    continue
                path = Path(tmp) / f"frame{k}.png"
                image.save(path)
                answer = infer_as(self.model, VLM_BOX_KIND, image_paths=[path],
                                  prompt=VLM_BOX_PROMPT.format(names="; ".join(names)),
                                  max_new_tokens=VLM_BOX_TOKENS)
                boxes, dropped = parse_vlm_boxes((answer.get("responses") or [""])[0], names)
                if dropped:
                    self.dropped += dropped
                    logger.warning("Grounding by the VLM: {} entr(ies) dropped in this frame ({} so far).", dropped,
                                   self.dropped)
                replies.append(to_reply(boxes))
        return replies


BACKENDS = {"grounding_dino": GroundingDinoGrounder, "vlm_boxes": VlmBoxGrounder}


def build_grounder(config: Any):
    """The grounder named by ``models.grounding_backend``; None for LocateAnything (the caller builds it)."""
    name = str(config.models.grounding_backend).strip().lower()
    if name in ("locate_anything", "locateanything", ""):
        return None
    if name not in BACKENDS:
        raise ValueError(f"Unknown grounding_backend '{name}'; use locate_anything, {', '.join(sorted(BACKENDS))}.")
    logger.info("Grounding backend: {}.", name)
    return BACKENDS[name](config)
