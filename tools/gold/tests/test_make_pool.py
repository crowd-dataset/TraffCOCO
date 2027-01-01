from make_pool import KINDS, build, group_of, iou, kind_of_fine
from annotation_pipeline.models.ontology.ontology_v3 import load_ontology_v3


def pooled(gold):
    return [it for it in gold["items"] if not it["planted"]]


def find(gold, frame, kind):
    return [it for it in pooled(gold) if it["frame"] == frame and it["proposed_kind"] == kind]


def test_kinds_of_fine_classes():
    o = load_ontology_v3()
    assert kind_of_fine("suv", o) == "car-like vehicle"
    assert kind_of_fine("matatu", o) == "bus"
    assert kind_of_fine("fire_truck", o) == "truck"
    assert kind_of_fine("tricycle_ph", o) == "other vehicle"
    assert kind_of_fine("traffic_light_pedestrian_red", o) == "pedestrian or bicycle signal"
    assert kind_of_fine("speed_limit_sign", o) == "traffic sign"
    assert kind_of_fine("shop sign", o) == "shop sign or billboard"
    assert kind_of_fine("curb", o) is None


def test_every_box_class_has_a_kind():
    from make_pool import BOX_KIND

    o = load_ontology_v3()
    missing = [b["name"] for b in o.box_classes if b["name"] not in BOX_KIND]
    assert missing == []
    assert set(BOX_KIND.values()) <= set(KINDS)


def test_group_of():
    assert group_of("car-like vehicle", "van") == "car"
    assert group_of("other vehicle", None, "tram") == "tram"
    assert group_of("other vehicle", None, "train") == "tram"  # Vistas: on rails
    assert group_of("other vehicle", None, "tractor") == "other_vehicle"
    assert group_of("vehicle traffic light", None, "tram_signal") == "traffic_light"
    assert group_of("animal", None, "dog") == "animal"
    assert group_of("other road marking", "straight_arrow") == "arrow"
    assert group_of("other road marking") is None
    assert group_of("cone, barrier, bollard or post", None, "barrier") == "temp_barrier"
    assert group_of("cone, barrier, bollard or post", None, "bollard") is None


def test_pool_merges_within_kind(inputs):
    teacher, props, meta = inputs
    gold, stats = build(teacher, props, "t", meta=meta, rate=0)
    assert stats["pooled"] == 9 and stats["planted"] == 0
    car = find(gold, "vidA_10", "car-like vehicle")
    assert len(car) == 1
    assert car[0]["proposed_by"] == ["teacher", "yolo"]
    assert car[0]["bbox"] == [100, 400, 300, 520]  # the teacher's box is kept
    sign = find(gold, "vidA_10", "traffic sign")[0]
    assert sign["proposed_by"] == ["teacher", "m2f"] and sign["proposed_class"] == "guide_information_sign"
    # the same box under another kind stays a separate item
    assert len(find(gold, "vidA_10", "pedestrian")) == 2  # teacher's and YOLO's person far apart
    assert find(gold, "vidA_10", "rider")[0]["proposed_by"] == ["m2f"]
    # a box below 0.15 is dropped; the surface class 'curb' gives no item
    assert all(it["proposed_score"] >= 0.15 for it in pooled(gold))
    assert stats["teacher_skipped"] == {"curb": 1}


def test_pool_without_teacher_keeps_higher_score(tmp_path):
    import json

    p = tmp_path / "a.json"
    p.write_text(json.dumps({"f_1": [{"group": "car", "bbox": [0, 0, 100, 100], "score": 0.3},
                                     {"group": "car", "bbox": [2, 2, 100, 100], "score": 0.9}]}))
    gold, _ = build(None, {"a": p}, "t", rate=0)
    assert len(gold["items"]) == 1 and gold["items"][0]["bbox"] == [2, 2, 100, 100]


def test_file_format(inputs):
    teacher, props, meta = inputs
    gold, _ = build(teacher, props, "gold_test", meta=meta, teacher_version="abc", rate=0.05)
    assert gold["info"]["name"] == "gold_test" and gold["info"]["teacher_version"] == "abc"
    f = {r["frame"]: r for r in gold["frames"]}
    assert f["vidB_20"]["night"] is True and f["vidB_20"]["iso3"] == "PER" and f["vidB_20"]["second"] == 20
    assert f["vidA_10"]["width"] == 1280 and f["vidA_10"]["annotators"] == []
    ids = [it["id"] for it in gold["items"]]
    assert ids == list(range(1, len(ids) + 1))
    for it in gold["items"]:
        assert it["verdicts"] == {} and it["final"] is None and it["bbox_final"] is None and it["added_by"] is None
        x1, y1, x2, y2 = it["bbox"]
        assert x2 > x1 and y2 > y1
    assert gold["ignore"] == []


def test_planted_boxes(inputs):
    teacher, props, meta = inputs
    gold, stats = build(teacher, props, "t", meta=meta, rate=0.5, seed=3)
    planted = [it for it in gold["items"] if it["planted"]]
    assert stats["pooled"] == 9 and len(planted) == round(0.5 * 9)
    bg = [it for it in planted if it["sources"][0]["how"] == "background"]
    sw = [it for it in planted if it["sources"][0]["how"] == "swapped"]
    assert len(bg) == len(planted) // 2 and len(sw) == len(planted) - len(bg)
    for it in bg:
        assert all(iou(it["bbox"], p["bbox"]) < 0.1 for p in pooled(gold) if p["frame"] == it["frame"])
        x1, y1, x2, y2 = it["bbox"]
        assert 0 <= x1 and x2 <= 1280 and 0 <= y1 and y2 <= 720
    for it in sw:
        twins = [p for p in pooled(gold) if p["frame"] == it["frame"] and p["bbox"] == it["bbox"]]
        assert twins and all(p["proposed_kind"] != it["proposed_kind"] for p in twins)
    # planted items look like the others to a tool that hides 'planted' and 'sources'
    assert all(it["proposed_by"] for it in planted)


def test_default_rate_gives_five_percent(tmp_path):
    import json

    boxes = {f"v_{i}": [{"group": "car", "bbox": [100 * j, 10, 100 * j + 50, 60], "score": 0.9} for j in range(10)]
             for i in range(10)}
    p = tmp_path / "d.json"
    p.write_text(json.dumps(boxes))
    m = tmp_path / "m.json"
    m.write_text(json.dumps([{"frame": f, "width": 1280, "height": 720} for f in boxes]))
    gold, stats = build(None, {"d": p}, "t", meta=m)
    assert stats["pooled"] == 100 and stats["planted"] == 5


def test_text_only_on_traffic_signs(inputs):
    teacher, props, meta = inputs
    gold, _ = build(teacher, props, "t", meta=meta, rate=0)
    sign = find(gold, "vidA_10", "traffic sign")[0]
    assert sign["proposed_attributes"] == {"text": "Centrum", "language": "Polish", "meaning": "to the centre"}
    car = find(gold, "vidA_10", "car-like vehicle")[0]
    assert car["proposed_attributes"] == {}  # the plate the teacher read is dropped


def test_clean_attributes():
    from make_pool import clean_attributes

    assert clean_attributes("shop sign or billboard", {"text": "BBVA", "language": "es"}) == {}
    assert clean_attributes("traffic sign", {"text": "STOP", "plate": "x"}) == {"text": "STOP"}
    assert clean_attributes("vehicle traffic light", {"lamp": "red"}) == {"lamp": "red"}


def test_second_teacher_box_is_a_duplicate(inputs):
    from make_pool import system_boxes

    teacher, props, meta = inputs
    gold, _ = build(teacher, props, "t", meta=meta, rate=0)
    car = find(gold, "vidA_10", "car-like vehicle")[0]
    assert car["proposed_by"] == ["teacher", "yolo"]
    assert [s.get("duplicate", False) for s in car["sources"]] == [False, True, False]
    car["final"] = "right"
    rows = [r for r in system_boxes(gold, "teacher") if r["item"] == car["id"]]
    assert [(r["verdict"], r["duplicate"]) for r in rows] == [("right", False), ("wrong", True)]
    assert len(system_boxes(gold, "teacher")) == 7  # every teacher box but the surface class
    assert [r["verdict"] for r in system_boxes(gold, "yolo") if r["item"] == car["id"]] == ["right"]


def test_frames_have_skip_field(inputs):
    teacher, props, meta = inputs
    gold, _ = build(teacher, props, "t", meta=meta, rate=0)
    assert all(f["skipped"] == {} for f in gold["frames"])
