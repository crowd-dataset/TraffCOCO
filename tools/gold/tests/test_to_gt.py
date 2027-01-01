import sys
from pathlib import Path

from to_gt import convert

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "evaluation" / "vistas"))
from score_groups import match_frame  # noqa: E402


def item(i, pkind, cls, bbox, final, **kw):
    it = {"id": i, "frame": "v_1", "bbox": bbox, "proposed_kind": pkind, "proposed_class": cls,
          "proposed_by": ["teacher"], "planted": False, "verdicts": {}, "final": final, "kind": None,
          "attributes": {}, "bbox_final": None, "added_by": None}
    it.update(kw)
    return it


def gold():
    items = [
        item(1, "car-like vehicle", "suv", [0, 0, 100, 100], "right", bbox_final=[0, 0, 110, 100]),
        item(2, "bus", "matatu", [200, 0, 300, 100], "group", kind="bus"),
        item(3, "traffic sign", "stop_sign", [400, 0, 450, 50], "wrong"),
        item(4, "pedestrian", "pedestrian", [500, 0, 540, 100], "wrong", kind="rider"),  # relabelled
        item(5, "rider", "motorcyclist", [600, 0, 640, 100], "right"),
        item(6, "pedestrian", "pedestrian", [601, 0, 640, 100], "wrong", kind="rider"),  # rider already boxed
        item(7, "streetlight", "streetlight", [700, 0, 720, 80], "unsure"),
        item(8, "car-like vehicle", "car", [800, 0, 900, 100], "wrong", planted=True),
        item(9, "car-like vehicle", "car", [900, 0, 990, 100], "right", planted=True),
        item(10, "other road marking", "straight_arrow", [0, 600, 100, 700], "right"),
        item(11, "cone, barrier, bollard or post", "bollard", [150, 600, 170, 660], "right"),
        item(12, None, None, [1000, 0, 1100, 100], "right", proposed_by=[], added_by="a1", kind="truck",
             proposed_kind=None),
        item(13, "other vehicle", "auto_rickshaw", [300, 300, 400, 400], "group", kind="other vehicle",
             attributes={"subtype": "tram"}),
    ]
    frames = [{"frame": "v_1", "width": 1280, "height": 720}, {"frame": "v_2", "width": 1280, "height": 720}]
    ignore = [{"frame": "v_1", "bbox": [0, 300, 200, 400], "kind": "pedestrian", "why": "crowd"}]
    return {"frames": frames, "items": items, "ignore": ignore}


def by_item(gt):
    return {b.get("item"): b for b in gt["v_1"]["boxes"] if "item" in b}


def test_convert():
    gt, stats = convert(gold())
    assert set(gt) == {"v_1", "v_2"} and gt["v_2"]["boxes"] == []
    b = by_item(gt)
    assert b[1] == {"group": "car", "name": "suv", "bbox": [0, 0, 110, 100], "item": 1}  # bbox_final used
    assert b[2]["group"] == "bus" and b[2]["name"] == "bus"  # group verdict: not the proposed fine class
    assert 3 not in b
    assert b[4]["group"] == "rider"  # relabelled from pedestrian
    assert b[5]["group"] == "rider" and 6 not in b  # the duplicate relabel is dropped
    assert 8 not in b and 9 not in b  # planted never become boxes
    assert b[10]["group"] == "arrow"
    assert 11 not in b  # bollards have no scoring group
    assert b[12]["group"] == "truck"  # object added by an annotator
    assert b[13]["group"] == "tram"
    ign = [x for x in gt["v_1"]["boxes"] if x["group"] == "ignore"]
    assert len(ign) == 2  # the unsure streetlight and the crowd region
    assert stats["planted, left out"] == 2 and stats["relabelled"] == 1 and stats["relabelled, already boxed"] == 1


def test_all_groups_keeps_bollards():
    gt, _ = convert(gold(), all_groups=True)
    assert by_item(gt)[11]["group"] == "cone_barrier_bollard_post"


def test_frames_filter():
    gt, _ = convert(gold(), frames={"v_2"})
    assert list(gt) == ["v_2"]


def test_scorer_reads_it():
    gt, _ = convert(gold())
    preds = [{"group": "car", "bbox": [0, 0, 108, 100]}, {"group": "traffic_sign", "bbox": [400, 0, 450, 50]},
             {"group": "person", "bbox": [10, 310, 30, 390]}]  # last one lies in the crowd region
    pv, real, gv = match_frame(gt["v_1"]["boxes"], preds)
    assert pv == ["tp", "fp", None]
    assert gv.count("fn") == len(real) - 1


def test_object_added_twice_is_one_box():
    g = gold()
    g["items"].append(item(14, None, None, [1002, 0, 1100, 100], "right", proposed_by=[], added_by="a2", kind="truck",
                           proposed_kind=None))
    gt, stats = convert(g)
    assert 12 in by_item(gt) and 14 not in by_item(gt)
    assert stats["added"] == 1 and stats["added, already boxed"] == 1


def test_wrong_box_with_a_corrected_object():
    g = gold()
    g["items"].append(item(15, "truck", "truck", [0, 400, 300, 700], "wrong", kind="truck",
                           bbox_final=[0, 450, 120, 700]))  # box over two trucks: one corrected
    g["items"].append(item(16, "truck", "truck", [400, 400, 500, 500], "wrong", kind="truck"))  # no new box: none
    gt, _ = convert(g)
    b = by_item(gt)
    assert b[15]["bbox"] == [0, 450, 120, 700] and b[15]["group"] == "truck" and 16 not in b


def test_sign_back_is_an_ignore_region():
    g = gold()
    g["items"].append(item(17, "traffic sign", "speed_limit_sign", [700, 200, 740, 240], "unsure",
                           kind="traffic sign", attributes={"back": True}))
    g["items"].append(item(18, "traffic sign", "stop_sign", [800, 200, 840, 240], "group",
                           kind="traffic sign", attributes={"back": True}))  # whatever the verdict
    gt, stats = convert(g)
    ign = [b for b in gt["v_1"]["boxes"] if b["group"] == "ignore" and b["name"] == "traffic sign (back)"]
    assert [b["bbox"] for b in ign] == [[700, 200, 740, 240], [800, 200, 840, 240]]
    assert 18 not in by_item(gt) and stats["ignore (sign back)"] == 2


def test_skipped_frame_is_left_out():
    g = gold()
    g["frames"][0]["skipped"] = {"a1": "disturbing"}
    gt, stats = convert(g)
    assert list(gt) == ["v_2"] and stats["frames skipped by an annotator, left out"] == 1


def test_text_outside_signs_is_flagged():
    from to_gt import text_outside_signs

    g = gold()
    g["items"].append(item(19, "shop sign or billboard", "shop_sign", [0, 0, 50, 50], "right",
                           kind="shop sign or billboard", attributes={"text": "BBVA"}))
    g["items"].append(item(20, "traffic sign", "stop_sign", [60, 0, 90, 30], "right", kind="traffic sign",
                           attributes={"function": "stop_sign", "text": "STOP", "language": "en"}))
    assert text_outside_signs(g) == [19]
    _, stats = convert(g)
    assert stats["warning: text outside traffic signs"] == 1


def test_cannot_tell_keeps_the_kind_group():
    g = gold()
    g["items"].append(item(21, "other vehicle", "auto_rickshaw", [500, 300, 560, 360], "group",
                           kind="other vehicle", attributes={"subtype": "cannot_tell"}))
    g["items"].append(item(22, "traffic sign", "speed_limit_sign", [600, 300, 630, 330], "group",
                           kind="traffic sign", attributes={"function": "cannot_tell"}))
    b = by_item(convert(g)[0])
    assert b[21]["group"] == "other_vehicle" and b[22]["group"] == "traffic_sign"


def test_streetlight_switch(monkeypatch):
    import importlib

    import score_groups

    whole = [{"group": "streetlight", "bbox": [100, 0, 140, 400]}]  # gold: the whole streetlight
    head = {"group": "streetlight", "bbox": [100, 0, 140, 60]}  # a prediction of the lamp head only
    wide = {"group": "streetlight", "bbox": [60, 0, 400, 420]}  # a loose box around the whole streetlight
    try:
        monkeypatch.delenv("STREETLIGHT_IOU", raising=False)
        sg = importlib.reload(score_groups)
        assert sg.match_frame(whole, [head])[0] == ["fp"]
        assert sg.match_frame(whole, [wide])[0] == ["tp"]  # the lamp-head rule accepts a loose cover
        monkeypatch.setenv("STREETLIGHT_IOU", "1")
        sg = importlib.reload(score_groups)
        assert sg.match_frame(whole, [head])[0] == ["fp"]
        assert sg.match_frame(whole, [wide])[0] == ["fp"]  # IoU 0.12: no match
        assert sg.match_frame(whole, [{"group": "streetlight", "bbox": [98, 0, 142, 395]}])[0] == ["tp"]
    finally:
        monkeypatch.delenv("STREETLIGHT_IOU", raising=False)
        importlib.reload(score_groups)
