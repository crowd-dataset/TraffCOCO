"""Pedestrian boxes inside a vehicle box are asked once more; both orders saying 'inside' drops them."""

from PIL import Image

from annotation_pipeline.pipeline.occupants import drop_vehicle_occupants, occupant_candidates


def det(label, box):
    return {"class_name": label, "bbox": list(box)}


class FakeModel:
    """Says 'inside' for the box whose crop name is listed, in either option order."""

    def __init__(self, inside_names, flip=False):
        self.inside_names, self.flip, self.calls = inside_names, flip, 0

    def infer(self, image_paths, prompt):
        self.calls += 1
        inside = any(n in image_paths[0].name for n in self.inside_names)
        first_is_inside = prompt.index("inside a vehicle") < prompt.index("outside any vehicle")
        if self.flip:  # always picks option A: a position-biased model
            return {"responses": ["A"]}
        return {"responses": ["A" if inside == first_is_inside else "B"]}


def scene():
    return [
        det("car", (100, 100, 400, 300)),
        det("pedestrian", (150, 120, 200, 200)),   # inside the car box: candidate
        det("pedestrian", (500, 100, 540, 260)),   # on the pavement: not a candidate
        det("motorcycle", (600, 150, 700, 300)),
        det("pedestrian", (620, 100, 680, 250)),   # on a two-wheeler: left to the rider step
    ]


def test_candidates_are_pedestrians_inside_cabin_vehicles():
    assert occupant_candidates(scene()) == [1]


def test_drop_needs_both_orders(tmp_path):
    img = tmp_path / "f.png"
    Image.new("RGB", (800, 400)).save(img)
    by_image = {"f.png": scene()}
    counts = drop_vehicle_occupants(FakeModel(["occ1"]), [img], by_image, crop_dir=tmp_path / "c")
    assert counts == {"asked": 1, "dropped": 1}
    assert len(by_image["f.png"]) == 4

    by_image = {"f.png": scene()}
    counts = drop_vehicle_occupants(FakeModel([], flip=True), [img], by_image, crop_dir=tmp_path / "c")
    assert counts == {"asked": 1, "dropped": 0}
    assert len(by_image["f.png"]) == 5
