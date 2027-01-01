"""The A1 speed lever ``verification_skip_kinds``: questions of the listed kinds are not asked."""

from annotation_pipeline.pipeline.conflict_check import skip_kinds

FOUND = {0: {"kind": "verify"}, 1: {"kind": "extra_box"}, 2: {"kind": "light_state"}, 3: {"kind": "extra_box"}}


def test_nothing_is_skipped_by_default():
    assert skip_kinds(FOUND, ()) is FOUND and skip_kinds(FOUND, None) is FOUND


def test_listed_kinds_are_left_out():
    assert sorted(skip_kinds(FOUND, ("extra_box",))) == [0, 2]
    assert skip_kinds(FOUND, ["verify", "extra_box", "light_state"]) == {}


def test_skip_detector_added_only_for_listed_kinds_and_det_boxes():
    from annotation_pipeline.pipeline.conflict_check import skip_detector_added

    detections = [{"object_id": "det_x_0"}, {"object_id": 3}, {"object_id": "det_x_1"}, {"object_id": "det_x_2"}]
    found = {0: {"kind": "verify"}, 1: {"kind": "verify"}, 2: {"kind": "light_state"}, 3: {"kind": "mover_verify"}}
    assert skip_detector_added(found, detections, ()) is found
    assert sorted(skip_detector_added(found, detections, ("verify", "mover_verify"))) == [1, 2]


def test_has_sign_box():
    from annotation_pipeline.pipeline.conflict_check import has_sign_box

    groups = {"stop_sign": "traffic_sign", "car": "vehicle"}
    assert has_sign_box([{"class_name": "car"}, {"class_name": "stop_sign"}], groups)
    assert not has_sign_box([{"class_name": "car"}], groups) and not has_sign_box([], groups)


def test_sign_like_detector_boxes_keep_their_question():
    from annotation_pipeline.pipeline.conflict_check import skip_detector_added

    groups = {"stop_sign": "traffic_sign", "car": "vehicle"}
    detections = [{"object_id": "det_a", "class_name": "car"}, {"object_id": "det_b", "class_name": "shop_sign"},
                  {"object_id": "det_c", "class_name": "stop_sign"}]
    found = {0: {"kind": "verify"}, 1: {"kind": "verify"}, 2: {"kind": "verify"}}
    assert sorted(skip_detector_added(found, detections, ("verify",), groups)) == [1, 2]
