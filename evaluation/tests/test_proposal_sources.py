"""Tests for evaluation/proposal_sources.py and evaluation/vistas/prepare_ids.py."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "vistas"))

import proposal_sources as ps  # noqa: E402
from prepare_ids import frame_boxes  # noqa: E402


def box(group, x, score=1.0, w=40):
    return {"group": group, "bbox": [x, 0, x + w, 40], "score": score}


def gt_frame(*boxes):
    return {"width": 1000, "height": 100,
            "boxes": [{"group": g, "name": g, "bbox": [x, 0, x + 40, 40]} for g, x in boxes]}


def test_union_drops_overlap_of_same_group_only():
    a = {"f": [box("car", 0, 0.9)]}
    b = {"f": [box("car", 2, 0.5), box("truck", 2, 0.5), box("car", 300, 0.4)]}
    u = ps.union([a, b])["f"]
    assert [(x["group"], x["bbox"][0]) for x in u] == [("car", 0), ("truck", 2), ("car", 300)]


def test_thresholds_are_chosen_per_group_and_useless_groups_dropped():
    gt = {"f": gt_frame(("car", 0), ("car", 100))}
    pred = {"f": [box("car", 0, 0.9), box("car", 100, 0.6), box("car", 500, 0.3), box("bus", 700, 0.9)]}
    thr = ps.choose_thresholds(gt, pred, 0, None)
    assert thr["car"] == 0.6  # keeps both real cars, drops the false one; ties go to the higher threshold
    assert thr["bus"] == ps.DROPPED  # no bus in the ground truth: F1 is 0 at every threshold


def test_frames_without_predictions_count_their_misses(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"a": [box("car", 0)]}))
    gt = {"a": gt_frame(("car", 0)), "b": gt_frame(("car", 0))}
    pred = ps.load(str(p), sorted(gt), False)
    assert ps.totals(ps.counts(gt, pred, 0, None)) == (1, 0, 1)


def test_signals_as_lights(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"a": [box("ped_bike_signal", 0)]}))
    assert ps.load(str(p), ["a"], True)["a"][0]["group"] == "traffic_light"


def test_bootstrap_of_identical_arms_is_zero():
    gt = {f"f{i}": gt_frame(("car", 0)) for i in range(5)}
    per = ps.counts(gt, {k: [box("car", 0)] for k in gt}, 0, None)
    assert ps.bootstrap(per, per, sorted(gt), 50, 0) == (0.0, 0.0, 0.0)


def test_main_end_to_end(tmp_path, capsys):
    gt = {"f1": gt_frame(("car", 0), ("bus", 200)), "f2": gt_frame(("car", 0))}
    (tmp_path / "gt.json").write_text(json.dumps(gt))
    (tmp_path / "present.json").write_text(json.dumps({"f1": [box("car", 0, 0.5)], "f2": []}))
    (tmp_path / "new.json").write_text(json.dumps({"f1": [box("bus", 200, 0.8)], "f2": [box("car", 0, 0.7)]}))
    g = str(tmp_path / "gt.json")
    out = tmp_path / "r.json"
    rc = ps.main(["--choice-gt", g, "--report-gt", g, "--min-side", "0", "--n", "20", "--fixed", "present",
                  "--source", f"present={tmp_path / 'present.json'},{tmp_path / 'present.json'}",
                  "--source", f"new={tmp_path / 'new.json'},{tmp_path / 'new.json'}", "--out", str(out)])
    assert rc == 0
    r = json.loads(out.read_text())
    assert r["thresholds"]["present"] is None
    assert r["choice"]["present + new"]["F1"] == 1.0
    assert r["report"]["present"]["TP"] == 1 and r["report"]["present"]["FN"] == 2
    assert "best per group" in r["report"]
    assert "minus present" in capsys.readouterr().out


def test_prepare_ids_boxes_from_polygons():
    poly = {"objects": [{"label": "object--vehicle--car", "polygon": [[10, 20], [50, 20], [50, 60]]},
                        {"label": "nature--sky", "polygon": [[0, 0], [5, 5], [0, 5]]}]}
    boxes, unmapped = frame_boxes(poly, 0.5)
    assert boxes == [{"group": "car", "name": "object--vehicle--car", "bbox": [5.0, 10.0, 25.5, 30.5]}]
    assert unmapped == {"nature--sky"}


def test_prepare_ids_merges_labels_without_instances():
    poly = {"objects": [{"label": "human--person--person-group", "polygon": [[0, 0], [10, 10], [0, 10]]},
                        {"label": "human--person--person-group", "polygon": [[100, 50], [120, 60], [100, 60]]}]}
    boxes, _ = frame_boxes(poly, 1.0, frozenset({"human--person--person-group"}))
    assert boxes == [{"group": "ignore", "name": "human--person--person-group", "bbox": [0, 0, 121, 61]}]


def test_present_proposals_to_groups():
    sys.path.insert(0, str(HERE.parents[1]))
    from present_proposals import to_groups

    props = {"a.png": [
        {"bbox": [0, 0, 10, 10], "class_name": "car", "detector": "yolo26x", "detector_confidence": 0.8},
        {"bbox": [0, 0, 10, 10], "class_name": "city_bus", "detector": "m2f", "detector_confidence": 0.9},
        {"bbox": [0, 0, 5, 5], "class_name": "streetlight", "detector": "m2f", "detector_confidence": 0.9},
    ], "b.png": []}
    out = to_groups(props, {"car": "vehicle", "city_bus": "vehicle", "streetlight": "street_furniture"})
    assert [b["group"] for b in out["all"]["a"]] == ["car", "bus"]
    assert out["yolo26x"]["a"][0]["score"] == 0.8 and out["m2f"]["b"] == [] and out["yolo26x"]["b"] == []


def test_compose_best_per_group_takes_only_the_picked_source():
    from compose_proposals import compose

    preds = {
        "present": {"f": [dict(box("car", 0, 0.9), cls="car"), dict(box("rider", 100, 0.8), cls="cyclist")]},
        "trained": {"f": [box("car", 2, 0.7), box("rider", 300, 0.9), box("car", 500, 0.1)]},
    }
    thr = {"present": None, "trained": {"car": 0.5, "rider": 0.5}}
    out = compose(preds, thr, "best per group", {"car": "trained", "rider": "present"})["f"]
    assert [(b["group"], b["bbox"][0], b["source"]) for b in out] == [("rider", 100, "present"), ("car", 2, "trained")]
    assert out[0]["class_name"] == "cyclist" and "class_name" not in out[1]
    alone = compose(preds, thr, "trained", {})["f"]
    assert sorted(b["bbox"][0] for b in alone) == [2, 300]
    both = compose(preds, thr, "present + trained", {})["f"]
    assert sorted(b["bbox"][0] for b in both) == [0, 100, 300]  # the trained car overlaps the present one


def test_compare_group_files(tmp_path, capsys):
    from compare_group_files import main as compare

    gt = {"f1": gt_frame(("car", 0), ("bus", 200)), "f2": gt_frame(("car", 0)), "f3": gt_frame()}
    (tmp_path / "gt.json").write_text(json.dumps(gt))
    (tmp_path / "a.json").write_text(json.dumps({"f1": [box("car", 0), box("bus", 200)], "f2": [box("car", 0)]}))
    (tmp_path / "b.json").write_text(json.dumps({"f1": [box("car", 0)]}))
    (tmp_path / "frames.txt").write_text("f1\nf2\n")
    out = tmp_path / "r.json"
    assert compare(["--gt", str(tmp_path / "gt.json"), "--frames", str(tmp_path / "frames.txt"), "--n", "50",
                    "--pred", f"a={tmp_path / 'a.json'}", "--pred", f"b={tmp_path / 'b.json'}", "--pair", "a:b",
                    "--min-side", "0", "--out", str(out)]) == 0
    r = json.loads(out.read_text())["sides"]["0"]
    assert r["files"]["a"]["F1"] == 1.0 and r["files"]["b"]["TP_FP_FN"] == [1, 0, 2]
    assert r["pairs"]["a:b"]["all"][0] == 0.5 and r["pairs"]["a:b"]["groups"]["bus"][0] == 1.0
