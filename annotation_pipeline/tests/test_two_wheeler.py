"""Checks for the two-wheeler step (motorcycle / scooter)."""

from PIL import Image

from annotation_pipeline.pipeline.two_wheeler import assign_two_wheeler_types, new_type_label


def p(motorcycle=0.0, scooter=0.0):
    return {"motorcycle": motorcycle, "scooter": scooter}


def test_sure_type_replaces_the_vlm_type():
    assert new_type_label("motorcycle", p(scooter=0.95, motorcycle=0.05), 0.9) == "scooter"
    assert new_type_label("scooter", p(motorcycle=0.93, scooter=0.07), 0.9) == "motorcycle"


def test_unsure_same_type_or_other_classes_stay():
    assert new_type_label("motorcycle", p(scooter=0.8, motorcycle=0.2), 0.9) is None
    assert new_type_label("scooter", p(scooter=0.99), 0.9) is None
    assert new_type_label("boda_boda", p(scooter=0.99), 0.9) is None
    assert new_type_label("bicycle", p(scooter=0.99), 0.9) is None


class Fake:
    threshold = 0.9

    def __init__(self, answers):
        self.answers = answers

    def predict(self, image, boxes):
        return [self.answers[tuple(b)] for b in boxes]


def test_assign_relabels_in_place(tmp_path):
    img = tmp_path / "f_1.png"
    Image.new("RGB", (64, 64)).save(img)
    dets = [
        {"class_name": "motorcycle", "bbox": [1, 1, 20, 30]},
        {"class_name": "scooter", "bbox": [30, 1, 50, 30]},
        {"class_name": "car", "bbox": [1, 40, 60, 60]},
    ]
    fake = Fake({(1, 1, 20, 30): p(scooter=0.97, motorcycle=0.03), (30, 1, 50, 30): p(scooter=0.99)})
    counts = assign_two_wheeler_types([img], {"f_1.png": dets}, {"scooter": "c5"}, classifier=fake)
    assert counts == {"checked": 2, "changed": 1}
    assert dets[0]["class_name"] == "scooter" and dets[0]["class_id"] == "c5"
    assert dets[0]["alternative_labels"] == ["motorcycle"]
    assert dets[1]["class_name"] == "scooter" and dets[1]["two_wheeler"]["scooter"] == 0.99
    assert "two_wheeler" not in dets[2]


def test_missing_checkpoint_changes_nothing(tmp_path):
    img = tmp_path / "f_2.png"
    Image.new("RGB", (16, 16)).save(img)
    dets = [{"class_name": "motorcycle", "bbox": [1, 1, 9, 12]}]
    counts = assign_two_wheeler_types([img], {"f_2.png": dets}, {}, checkpoint=tmp_path / "none.pt")
    assert counts == {"checked": 0, "changed": 0}
    assert dets[0]["class_name"] == "motorcycle"
