"""Checks for the signal-head type step (vehicle / pedestrian / bicycle)."""

from PIL import Image

from annotation_pipeline.pipeline.signal_type import assign_signal_types, label_for, new_label


def p(vehicle=0.0, pedestrian=0.0, bicycle=0.0):
    return {"vehicle": vehicle, "pedestrian": pedestrian, "bicycle": bicycle}


def test_type_change_keeps_the_lit_lamp():
    assert new_label("traffic_light_red", p(pedestrian=0.9, vehicle=0.1)) == "traffic_light_pedestrian_red"
    assert new_label("traffic_light_3_phase", p(pedestrian=0.9, vehicle=0.1)) == "pedestrian_signal"
    assert new_label("traffic_light_yellow", p(pedestrian=0.9, vehicle=0.1)) == "pedestrian_signal"
    assert new_label("traffic_light_bicycle_green", p(vehicle=0.95)) == "traffic_light_green"
    assert new_label("pedestrian_signal", p(vehicle=0.9)) == "traffic_light_3_phase"
    assert label_for("bicycle", "yellow") == "traffic_light_bicycle_yellow"


def test_unsure_same_type_or_other_signals_stay():
    assert new_label("traffic_light_red", p(pedestrian=0.6, vehicle=0.4)) is None
    assert new_label("traffic_light_red", p(vehicle=0.9)) is None
    assert new_label("traffic_light_red", p(bicycle=0.85, vehicle=0.15)) is None  # bicycle needs 0.9
    assert new_label("traffic_light_arrow_left", p(pedestrian=0.99)) is None
    assert new_label("stop_sign", p(pedestrian=0.99)) is None


class Fake:
    def __init__(self, answers):
        self.answers = answers

    def predict(self, image, boxes):
        return [self.answers[tuple(b)] for b in boxes]


def test_assign_relabels_in_place(tmp_path):
    img = tmp_path / "f_1.png"
    Image.new("RGB", (64, 64)).save(img)
    dets = [
        {"class_name": "traffic_light_green", "bbox": [1, 1, 9, 20]},
        {"class_name": "traffic_light_red", "bbox": [20, 1, 28, 20]},
        {"class_name": "car", "bbox": [30, 30, 60, 60]},
    ]
    fake = Fake({(1, 1, 9, 20): p(pedestrian=0.95, vehicle=0.05), (20, 1, 28, 20): p(vehicle=0.97)})
    counts = assign_signal_types([img], {"f_1.png": dets}, {"traffic_light_pedestrian_green": "c9"}, classifier=fake)
    assert counts == {"checked": 2, "changed": 1}
    assert dets[0]["class_name"] == "traffic_light_pedestrian_green"
    assert dets[0]["class_id"] == "c9"
    assert dets[0]["alternative_labels"] == ["traffic_light_green"]
    assert dets[0]["signal_type"]["pedestrian"] == 0.95
    assert dets[1]["class_name"] == "traffic_light_red" and "signal_type" in dets[1]
    assert "signal_type" not in dets[2]


def test_missing_checkpoint_changes_nothing(tmp_path):
    img = tmp_path / "f_2.png"
    Image.new("RGB", (16, 16)).save(img)
    dets = [{"class_name": "traffic_light_red", "bbox": [1, 1, 5, 9]}]
    counts = assign_signal_types([img], {"f_2.png": dets}, {}, checkpoint=tmp_path / "none.pt")
    assert counts == {"checked": 0, "changed": 0} and dets[0]["class_name"] == "traffic_light_red"
