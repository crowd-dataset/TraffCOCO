"""Protection of confident detector boxes from the later removal checks (off unless a score table is given)."""

import numpy as np
from PIL import Image

from annotation_pipeline.pipeline.conflict_check import NOT_A_SIGN, decide
from annotation_pipeline.pipeline.detector_fusion import PROTECTED_KEY, fuse_proposals, is_protected
from annotation_pipeline.pipeline.shape_check import check_upright_shapes, remove_mask_duplicates

GROUPS = {"car": "vehicle", "traffic_cone": "temporary_object", "unreadable_traffic_sign": "traffic_sign"}
IDS = {k: i for i, k in enumerate(GROUPS)}
PROTECT = {"car": 0.5, "traffic_cone": 0.8}


def prop(cls, x, score, label=None):
    return {"class_name": cls, "bbox": [x, 0, x + 40, 80], "detector": "src", "detector_label": label or cls,
            "detector_confidence": score}


def test_is_protected_needs_table_group_and_score():
    assert not is_protected(prop("car", 0, 0.9), None)
    assert not is_protected(prop("car", 0, 0.9), {})
    assert is_protected(prop("car", 0, 0.5), PROTECT)
    assert not is_protected(prop("car", 0, 0.49), PROTECT)
    assert not is_protected(prop("bus", 0, 0.99), PROTECT)


def test_fusion_marks_only_with_a_table():
    dets = [{"object_id": "o1", "class_name": "car", "bbox": [0, 0, 40, 80]}]
    props = [prop("car", 1, 0.9), prop("car", 300, 0.9), prop("car", 600, 0.3)]
    fused, _ = fuse_proposals(dets, props, GROUPS, IDS)
    assert not any(PROTECTED_KEY in d for d in fused)
    fused, counts = fuse_proposals(dets, props, GROUPS, IDS, protect=PROTECT)
    assert counts["matched"] == 1 and counts["added"] == 2
    assert [bool(d.get(PROTECTED_KEY)) for d in fused] == [True, True, False]


def _mask(tmp_path, name, box, size=(200, 200)):
    arr = np.zeros(size, dtype=np.uint8)
    x0, y0, x1, y1 = box
    arr[y0:y1, x0:x1] = 255
    path = tmp_path / f"{name}.png"
    Image.fromarray(arr).save(path)
    return {"mask_path": str(path)}


def test_mask_duplicate_check_keeps_protected_box(tmp_path):
    def image():
        return [
            {"class_name": "car", "bbox": [0, 0, 100, 100], "segmentation": _mask(tmp_path, "a", (0, 0, 100, 100))},
            {"class_name": "car", "bbox": [10, 10, 60, 60], "segmentation": _mask(tmp_path, "b", (10, 10, 60, 60))},
        ]

    plain = {"x.png": image()}
    remove_mask_duplicates(plain, GROUPS)
    assert len(plain["x.png"]) == 1
    guarded = {"x.png": image()}
    guarded["x.png"][1][PROTECTED_KEY] = True
    counts = remove_mask_duplicates(guarded, GROUPS)
    assert len(guarded["x.png"]) == 2 and counts["dropped"] == 0


def test_shape_check_does_not_drop_protected_box(tmp_path):
    def image():
        return [{"class_name": "traffic_cone", "bbox": [0, 0, 150, 40],
                 "segmentation": _mask(tmp_path, "w", (0, 0, 150, 40))}]

    plain = {"x.png": image()}
    check_upright_shapes(plain)
    guarded = {"x.png": image()}
    guarded["x.png"][0][PROTECTED_KEY] = True
    check_upright_shapes(guarded)
    assert len(plain["x.png"]) == 0 and len(guarded["x.png"]) == 1


def test_conflict_check_keeps_protected_box_on_not_seen():
    detections = [
        {"class_name": "unreadable_traffic_sign", "bbox": [0, 0, 20, 20], "detector": "src",
         "detector_confidence": 0.4, PROTECTED_KEY: True},
        {"class_name": "unreadable_traffic_sign", "bbox": [50, 0, 70, 20], "detector": "src",
         "detector_confidence": 0.4},
    ]
    conflicts = {i: {"kind": "verify", "candidates": ["unreadable_traffic_sign", NOT_A_SIGN], "partners": {}}
                 for i in range(2)}
    kept = decide(detections, conflicts, {0: NOT_A_SIGN, 1: NOT_A_SIGN}, IDS, GROUPS)
    assert [d["bbox"] for d in kept] == [[0, 0, 20, 20]]
    assert kept[0]["conflict_check"]["action"] == "kept_detector_box"
