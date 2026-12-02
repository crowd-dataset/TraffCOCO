"""Checks for the lamp-state step (red / yellow / green / off of upright vehicle lights)."""

from PIL import Image

from annotation_pipeline.models.light_state.light_state_classifier import is_upright
from annotation_pipeline.pipeline.light_state import assign_light_states, new_state_label


def p(red=0.0, yellow=0.0, green=0.0, off=0.0):
    return {"red": red, "yellow": yellow, "green": green, "off": off}


def test_sure_state_replaces_the_vlm_state():
    assert new_state_label("traffic_light_yellow", p(red=0.95), 0.9) == "traffic_light_red"
    assert new_state_label("traffic_light_3_phase", p(green=0.92), 0.9) == "traffic_light_green"
    assert new_state_label("traffic_light_red", p(off=0.99), 0.9) == "traffic_light_off"


def test_unsure_same_state_or_other_signals_stay():
    assert new_state_label("traffic_light_yellow", p(red=0.8, yellow=0.2), 0.9) is None
    assert new_state_label("traffic_light_red", p(red=0.99), 0.9) is None
    assert new_state_label("traffic_light_pedestrian_red", p(green=0.99), 0.9) is None
    assert new_state_label("traffic_light_arrow_left", p(red=0.99), 0.9) is None
    assert new_state_label("car", p(red=0.99), 0.9) is None


def test_only_upright_heads():
    assert is_upright([0, 0, 10, 30])
    assert not is_upright([0, 0, 30, 10])


class Fake:
    threshold = 0.9

    def __init__(self, answers):
        self.answers = answers

    def predict(self, image, boxes):
        return [self.answers[tuple(b)] for b in boxes]


def test_assign_relabels_upright_vehicle_lights_in_place(tmp_path):
    img = tmp_path / "f_1.png"
    Image.new("RGB", (64, 64)).save(img)
    dets = [
        {"class_name": "traffic_light_yellow", "bbox": [1, 1, 9, 25]},
        {"class_name": "traffic_light_green", "bbox": [20, 1, 28, 25]},
        {"class_name": "traffic_light_red", "bbox": [30, 30, 60, 40]},  # horizontal: left alone
        {"class_name": "pedestrian_signal", "bbox": [40, 1, 46, 20]},
    ]
    fake = Fake({(1, 1, 9, 25): p(red=0.96), (20, 1, 28, 25): p(green=0.99)})
    counts = assign_light_states([img], {"f_1.png": dets}, {"traffic_light_red": "c3"}, classifier=fake)
    assert counts == {"checked": 2, "changed": 1}
    assert dets[0]["class_name"] == "traffic_light_red" and dets[0]["class_id"] == "c3"
    assert dets[0]["alternative_labels"] == ["traffic_light_yellow"]
    assert dets[1]["class_name"] == "traffic_light_green" and dets[1]["light_state"]["green"] == 0.99
    assert "light_state" not in dets[2] and "light_state" not in dets[3]


def test_missing_checkpoint_changes_nothing(tmp_path):
    img = tmp_path / "f_2.png"
    Image.new("RGB", (16, 16)).save(img)
    dets = [{"class_name": "traffic_light_yellow", "bbox": [1, 1, 5, 12]}]
    counts = assign_light_states([img], {"f_2.png": dets}, {}, checkpoint=tmp_path / "none.pt")
    assert counts == {"checked": 0, "changed": 0}
    assert dets[0]["class_name"] == "traffic_light_yellow"
