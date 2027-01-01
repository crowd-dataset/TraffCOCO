"""Synthetic inputs for the gold tools: a teacher export and detector files for two frames."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def teacher_coco() -> dict:
    """Two 1280x720 frames. Fine-class categories, as the teacher's full export writes them."""
    cats = ["car", "pedestrian", "guide_information_sign", "traffic_light_red", "curb", "bollard"]
    anns = [
        (1, "car", [100, 400, 200, 120]),
        (1, "car", [98, 398, 204, 124]),  # a second teacher box on the same car
        (1, "pedestrian", [600, 380, 40, 110]),
        (1, "guide_information_sign", [900, 100, 120, 80]),
        (1, "curb", [0, 600, 1280, 40]),  # surface class: no box
        (2, "car", [300, 420, 180, 100]),
        (2, "traffic_light_red", [700, 80, 30, 70]),
        (2, "bollard", [50, 500, 20, 60]),
    ]
    return {
        "images": [{"id": 1, "file_name": "vidA_10.png", "width": 1280, "height": 720},
                   {"id": 2, "file_name": "vidB_20.png", "width": 1280, "height": 720}],
        "categories": [{"id": i + 1, "name": c} for i, c in enumerate(cats)],
        "annotations": [{"id": n + 1, "image_id": f, "category_id": cats.index(c) + 1, "bbox": b,
                         "detector_confidence": 0.9, "attributes": dict(ATTRS.get(c, {}))}
                        for n, (f, c, b) in enumerate(anns)],
    }


# Text the teacher read: kept on traffic signs only; a number plate is never kept.
ATTRS = {
    "guide_information_sign": {"text": "Centrum", "language": "Polish", "meaning": "to the centre"},
    "car": {"text": "AB-123-CD", "license_plate": "AB-123-CD"},
}


def xyxy(x, y, w, h):
    return [x, y, x + w, y + h]


def detector_files() -> dict:
    yolo = {
        "vidA_10": [
            {"group": "car", "bbox": xyxy(104, 402, 198, 118), "score": 0.95, "cls": "car"},  # same car
            {"group": "person", "bbox": xyxy(1100, 400, 30, 90), "score": 0.8, "cls": "person"},  # new person
            {"group": "car", "bbox": xyxy(500, 300, 50, 40), "score": 0.1, "cls": "car"},  # below 0.15
        ],
        "vidB_20.png": [
            {"group": "traffic_light", "bbox": xyxy(701, 81, 30, 70), "score": 0.6, "cls": "traffic light"},
        ],
    }
    m2f = {
        "vidA_10": [
            {"group": "rider", "bbox": xyxy(600, 380, 40, 110), "score": 0.7, "cls": "Motorcyclist"},  # other kind
            {"group": "traffic_sign", "bbox": xyxy(905, 102, 118, 80), "score": 0.5, "cls": "Traffic Sign (Front)"},
        ],
        "vidB_20": [{"group": "car", "bbox": xyxy(310, 425, 170, 95), "score": 0.4, "cls": "Car"}],
    }
    yw = {"vidB_20": [{"group": "bus", "bbox": xyxy(900, 300, 300, 200), "score": 0.3, "cls": "bus"}]}
    return {"yolo": yolo, "m2f": m2f, "yoloworld": yw}


@pytest.fixture
def inputs(tmp_path):
    t = tmp_path / "teacher.json"
    t.write_text(json.dumps(teacher_coco()))
    props = {}
    for name, data in detector_files().items():
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(data))
        props[name] = p
    meta = tmp_path / "meta.csv"
    meta.write_text("frame,video,second,country,iso3,continent,night\nvidA_10,vidA,10,Kenya,KEN,Africa,0\n"
                    "vidB_20,vidB,20,Peru,PER,South America,1\n")
    return t, props, meta
