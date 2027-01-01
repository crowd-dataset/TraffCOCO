"""
Drop pedestrian boxes that are vehicle occupants.

Drivers and passengers seen through a car, bus or auto-rickshaw window were
boxed and kept as pedestrians: on 300 IDD validation frames (2026-11-29)
about 70 of the 214 pedestrian boxes that matched no IDD person were
occupants, and no dataset labels occupants as pedestrians. A box test alone
cannot tell an occupant from a pedestrian standing in front of or behind
a car (on 1,540 Mapillary Vistas validation images, dropping every
pedestrian box inside a vehicle box removed 156 unmatched boxes but also
89 real people). So a pedestrian box that lies at least ``INSIDE`` within
a box of a vehicle with a cabin is asked one more question, in both option
orders: is the person inside a vehicle or outside? It is dropped only when
both answers say inside.

Measured offline with the served Qwen3-VL-8B (2026-11-29): on Vistas, 190
of 407 candidates dropped, 154 of them matching no Vistas person (81%);
on IDD 88 of 180, 70 of them matching no IDD person or rider (80%). Most
wrong drops are pedestrians half hidden behind a car.
"""

from __future__ import annotations
from annotation_pipeline.pipeline.vlm_usage import infer_as

import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

from annotation_pipeline.pipeline.conflict_check import (
    PARALLEL_QUESTIONS,
    PROMPT,
    _box,
    _inside_fraction,
    _label,
    _response_text,
    make_crop,
    parse_answer,
)
from custom_logger import CustomLogger

logger = CustomLogger(__name__)

PEDESTRIANS = {"pedestrian", "child_pedestrian", "elderly_pedestrian"}
# Vehicles with a cabin a person can sit in (two-wheelers are left to the
# rider step).
CABIN = {
    "car", "suv", "van", "taxi", "kei_car", "pickup_truck", "police_vehicle", "ambulance", "minibus",
    "city_bus", "school_bus", "double_decker_bus", "truck", "auto_rickshaw", "tuk_tuk", "electric_tempo",
    "qingqi_rickshaw", "jeepney", "songthaew", "london_black_cab", "willys_jeep", "tram", "fire_truck",
    "semi_trailer", "tanker_truck", "transmilenio_bus", "chiva_bus", "diablo_rojo", "jingle_truck",
}
INSIDE = 0.8
OPTIONS = ["occupant", "outside"]
OPTION_TEXT = {
    "occupant": "a person inside a vehicle (a driver or passenger seen through a window or door)",
    "outside": "a person outside any vehicle (walking, standing, or riding a bicycle or motorcycle)",
}


def build_occupant_prompt(options: list[str]) -> str:
    lines = [f"{letter}) {OPTION_TEXT[o]}" for letter, o in zip("AB", options)]
    return PROMPT.format(options="\n".join(lines))


def occupant_candidates(detections: list[dict[str, Any]]) -> list[int]:
    """Pedestrian boxes lying at least INSIDE within a cabin vehicle's box."""

    boxes = [_box(d) for d in detections]
    labels = [_label(d) for d in detections]
    cabins = [b for b, label in zip(boxes, labels) if label in CABIN and b is not None]
    return [
        i for i, (b, label) in enumerate(zip(boxes, labels))
        if label in PEDESTRIANS and b is not None and any(_inside_fraction(b, c) >= INSIDE for c in cabins)
    ]


def _ask_occupant(model: Any, crop: Path) -> list[str | None]:
    answers = []
    for options in (OPTIONS, OPTIONS[::-1]):
        result = infer_as(model, "occupants", image_paths=[crop], prompt=build_occupant_prompt(options))
        text = _response_text(result)
        answer = parse_answer(text, options)
        if answer is None:
            lowered = text.lower()
            found = [o for o in options if OPTION_TEXT[o].lower() in lowered]
            answer = found[0] if len(found) == 1 else None
        answers.append(answer)
    return answers


def drop_vehicle_occupants(
    model: Any,
    image_paths: list[Path],
    detections_by_image: dict[str, list[dict[str, Any]]],
    crop_dir: Path | None = None,
) -> dict[str, int]:
    """Ask about every candidate and drop those both orders call occupants.

    ``model`` is a loaded scene VLM. Changes ``detections_by_image`` in
    place and returns counts.
    """

    counts = {"asked": 0, "dropped": 0}
    tmp = None
    if crop_dir is None:
        tmp = tempfile.TemporaryDirectory()
        crop_dir = Path(tmp.name)
    workers = PARALLEL_QUESTIONS if getattr(model, "parallel_requests", False) else 1
    try:
        for path in image_paths:
            detections = detections_by_image.get(path.name) or []
            candidates = occupant_candidates(detections)
            if not candidates:
                continue
            with Image.open(path) as image:
                crops = {
                    i: make_crop(image, _box(detections[i]), crop_dir / f"{path.stem}_occ{i}.png")
                    for i in candidates
                }

            def ask(i: int) -> list[str | None]:
                try:
                    return _ask_occupant(model, crops[i])
                except Exception as exc:
                    logger.warning("Occupant question failed in '{}': {}", path.name, exc)
                    return [None, None]

            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    answers = dict(zip(candidates, pool.map(ask, candidates)))
            else:
                answers = {i: ask(i) for i in candidates}
            drop = {i for i, a in answers.items() if a == ["occupant", "occupant"]}
            for i, a in answers.items():
                logger.info(
                    "Occupant check | {} box {} | answers {} -> {}",
                    path.name, _box(detections[i]), a, "dropped" if i in drop else "kept",
                )
            counts["asked"] += len(candidates)
            counts["dropped"] += len(drop)
            detections_by_image[path.name] = [d for i, d in enumerate(detections) if i not in drop]
    finally:
        if tmp is not None:
            tmp.cleanup()
    return counts
