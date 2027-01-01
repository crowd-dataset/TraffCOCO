"""A frame whose grounding pass found nothing gets zero boxes, not an error."""

import json

from annotation_pipeline.pipeline.annotation import AnnotationEngine


class _Visualizer:
    def __init__(self):
        self.calls = []

    def visualize(self, image_path, detections, output_path):
        self.calls.append(list(detections))


def _engine(tmp_path, cache):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "frame_1.json").write_text(json.dumps(cache))
    visualizer = _Visualizer()
    engine = AnnotationEngine(cache_dir, tmp_path / "out", visualizer=visualizer)
    return engine, visualizer


def test_empty_grounding_gives_zero_boxes(tmp_path):
    cache = {"scene_objects": [{"object_id": 1, "label": "car"}],
             "grounding_detections": []}
    engine, visualizer = _engine(tmp_path, cache)
    assert engine.annotate_image(tmp_path / "frame_1.png") == []
    assert engine.last_frame_had_no_grounding is True
    assert visualizer.calls == [[]]


def test_grounded_frame_still_reports_boxes(tmp_path):
    cache = {"scene_objects": [{"object_id": 1, "label": "car"}],
             "grounding_detections": [{"object_id": 1, "label": "car",
                                       "bbox": [1, 2, 30, 40], "score": 0.9}]}
    engine, _ = _engine(tmp_path, cache)
    engine.annotate_image(tmp_path / "frame_1.png")
    assert engine.last_frame_had_no_grounding is False
