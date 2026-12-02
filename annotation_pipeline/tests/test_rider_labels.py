"""Checks for the rider step: a rider's class follows the two-wheeler under them."""

from annotation_pipeline.pipeline.conflict_check import align_rider_labels


def det(label, box):
    return {"class_name": label, "bbox": list(box)}


def test_pedestrian_on_a_bicycle_becomes_a_cyclist():
    dets = [det("pedestrian", (100, 100, 140, 220)), det("bicycle", (90, 160, 150, 240))]
    assert align_rider_labels({"f.png": dets}, {"cyclist": "c1"}) == 1
    assert dets[0]["class_name"] == "cyclist"
    assert dets[0]["class_id"] == "c1"
    assert dets[0]["alternative_labels"] == ["pedestrian"]
    assert dets[0]["rider_of"] == "bicycle"


def test_pedestrian_on_a_motorcycle_becomes_a_motorcyclist():
    dets = [det("pedestrian", (100, 100, 150, 220)), det("motorcycle", (85, 170, 165, 250))]
    align_rider_labels({"f.png": dets}, {})
    assert dets[0]["class_name"] == "motorcyclist"


def test_pedestrian_beside_or_behind_a_bicycle_stays():
    # Walking next to a parked bicycle: little overlap.
    beside = [det("pedestrian", (100, 100, 140, 220)), det("bicycle", (135, 170, 200, 230))]
    # A bicycle across the person's head height (behind them, higher in the frame).
    behind = [det("pedestrian", (100, 100, 140, 220)), det("bicycle", (95, 95, 145, 130))]
    assert align_rider_labels({"a.png": beside, "b.png": behind}, {}) == 0
    assert beside[0]["class_name"] == behind[0]["class_name"] == "pedestrian"


def test_cyclist_on_a_motorcycle_is_still_corrected():
    dets = [det("cyclist", (100, 100, 150, 220)), det("motorcycle", (85, 150, 165, 250))]
    align_rider_labels({"f.png": dets}, {})
    assert dets[0]["class_name"] == "motorcyclist"


def test_scooter_rider_with_a_high_handlebar_becomes_a_motorcyclist():
    # The scooter's top is a quarter of the way down the person box.
    dets = [det("pedestrian", (100, 100, 150, 220)), det("scooter", (90, 130, 160, 230))]
    assert align_rider_labels({"f.png": dets}, {}) == 1
    assert dets[0]["class_name"] == "motorcyclist"
