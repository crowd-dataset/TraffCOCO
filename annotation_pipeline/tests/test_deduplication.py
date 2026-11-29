"""Tests for annotation_pipeline.pipeline.deduplication."""

from annotation_pipeline.pipeline.deduplication import deduplicate_detections


def _det(object_id, class_name, bbox, score=0.5):
    return {
        "object_id": object_id,
        "class_name": class_name,
        "bbox": bbox,
        "ontology_score": score,
    }


def test_mixed_scene_and_detector_ids_merge():
    """A scene box (int id) absorbing a detector box ("det_..." id) and another scene box."""
    detections = [
        _det(1, "car", [100, 100, 200, 200], score=0.9),
        _det("det_x_0", "car", [101, 100, 200, 201], score=0.5),
        _det(2, "truck", [100, 101, 201, 200], score=0.4),
    ]
    kept, removed = deduplicate_detections(detections)
    assert removed == 2
    assert len(kept) == 1
    assert kept[0]["object_id"] == 1
    assert kept[0]["merged_object_ids"] == [2, "det_x_0"]
