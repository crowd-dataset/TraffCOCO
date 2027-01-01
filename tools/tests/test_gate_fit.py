"""
Tests of tools/gate_rows.py and tools/fit_gate_table.py on made-up data.

  uv run --offline --no-project --with pytest pytest tools/tests/test_gate_fit.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools import fit_gate_table as fg  # noqa: E402
from tools import gate_rows as gr  # noqa: E402

ONTOLOGY = {"classes": [{"class_name": "car", "super_category": "vehicle"},
                        {"class_name": "pedestrian", "super_category": "person"}]}


def test_rows_match_by_group_and_leave_ignore_boxes_out():
    gt = {"a": {"boxes": [{"group": "car", "bbox": [0, 0, 100, 50]}, {"group": "person", "bbox": [200, 0, 240, 90]},
                          {"group": "ignore", "bbox": [400, 0, 600, 200]}]}}
    coco = {"images": [{"id": 1, "file_name": "a.jpg", "width": 800, "height": 600}],
            "categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "pedestrian"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 100, 50], "detector_confidence": 0.9},
                {"id": 2, "image_id": 1, "category_id": 1, "bbox": [200, 0, 40, 90], "object_id": "det_3",
                 "detector_confidence": 0.5},
                {"id": 3, "image_id": 1, "category_id": 2, "bbox": [450, 50, 50, 50]},
                {"id": 4, "image_id": 1, "category_id": 2, "bbox": [700, 300, 30, 60]}]}
    res = gr.rows_from_export(gt, coco, ONTOLOGY)
    verdicts = [(r["cls"], r["src"], r["r"]) for r in res["rows"]]
    assert verdicts == [("car", "matched", "TP"), ("car", "added", "FP_wronggroup"), ("pedestrian", "grnd", "FP")]
    assert res["objects"] == {"0": 2, "16": 2, "24": 2, "32": 2}
    assert res["rows"][0]["gside"] == 50 and res["rows"][0]["tp"] and len(res["rows"][0]["features"]) > 10


def row(fr, conf, tp, cls="car", src="added"):
    return {"fr": fr, "r": "TP" if tp else "FP", "gside": 50.0 if tp else None, "cls": cls, "src": src,
            "conf": conf, "bbox": [0, 0, 50, 50]}


def key(r):
    return f"{r['cls']}|{r['src']}"


def test_fit_keeps_the_confident_boxes_for_a_high_target():
    rows = [row("f", c / 10, c >= 5) for c in range(10)] + [row("f", None, False, src="grnd") for _ in range(5)]
    table = fg.fit(rows, key, 0.9)
    assert table["car|grnd"] is None
    # the cut moves row by row, so a block whose first row still keeps the precision at the target is kept whole
    assert fg.fit([row("f", 0.9, True)] * 20 + [row("f", 0.1, False)] * 20, key, 0.9) == {"car|added": 0.0}
    assert fg.fit([row("f", 0.9, True)] * 20 + [row("f", 0.1, False)] * 20, key, 0.97) == {"car|added": 0.9}
    assert 0.4 < table["car|added"] <= 0.5
    kept = fg.apply(rows, key, table)
    assert all(r["r"] == "TP" for r in kept) and len(kept) == 5
    assert fg.fit(rows, key, 0.3) == {"car|added": 0.0, "car|grnd": 0.0}


def test_fit_all_reports_cross_validation_and_rare_keys():
    frames = [f"f{i}" for i in range(20)]
    gt = {f: {"boxes": [{"group": "car", "bbox": [0, 0, 50, 50]}]} for f in frames}
    rows = [row(f, 0.9, True) for f in frames] + [row(f, 0.1, False) for f in frames]
    rows += [row("f0", 0.5, False, cls="pedestrian")]
    res = fg.fit_all(gt, rows, ONTOLOGY, ["0"], ["0.97"], "made-up", min_rows=5, log=lambda s: None)
    fit = res["fits"]["0"]
    assert fit["rare_groups"] == ["person|added"] and fit["fitted_on"] == "made-up"
    t = fit["targets"]["0.97"]
    assert t["table"] == {"car|added": 0.9, "rare|added": None}
    # in the fold that holds the one rare box, its key is unseen in training and is kept: 20 right of 21
    assert t["cv_precision"] == round(20 / 21, 3) and t["cv_recall"] == 1.0


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print(json.dumps("ok"))


def test_choice_is_the_lowest_target_reaching_the_precision(tmp_path):
    from tools import choose_gate_target as cg
    assert cg.choose({"0.88": 0.87, "0.9": 0.905, "0.92": 0.93}, 0.90) == "0.9"
    assert cg.choose({"0.88": 0.87, "0.9": 0.89}, 0.90) is None
    assert cg.choose({"0.95": 0.96, "0.9": 0.91}, 0.90) == "0.9"
    frames = ["a", "b"]
    gt = {f: {"boxes": [{"group": "car", "bbox": [0, 0, 100, 50]}]} for f in frames}
    coco = {"images": [{"id": i, "file_name": f"{f}.jpg", "width": 800, "height": 600} for i, f in enumerate(frames)],
            "categories": [{"id": 1, "name": "car"}],
            "annotations": [{"id": 1, "image_id": 0, "category_id": 1, "bbox": [0, 0, 100, 50],
                             "detector_confidence": 0.9, "object_id": "det_1"},
                            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [0, 0, 100, 50],
                             "detector_confidence": 0.8, "object_id": "det_2"},
                            {"id": 3, "image_id": 1, "category_id": 1, "bbox": [400, 300, 500, 360],
                             "detector_confidence": 0.3, "object_id": "det_3"}]}
    table = {"fits": {"24": {"rare_groups": [], "targets": {
        "0.8": {"table": {"car|added": 0.0}}, "0.9": {"table": {"car|added": 0.5}},
        "0.95": {"table": {"car|added": 0.85}}}}}}
    for name, data in (("gt", gt), ("coco", coco), ("table", table), ("ont", ONTOLOGY)):
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
    (tmp_path / "frames.txt").write_text("a\nb\n")
    args = ["--gt", str(tmp_path / "gt.json"), "--frames", str(tmp_path / "frames.txt"), "--instances",
            str(tmp_path / "coco.json"), "--table", str(tmp_path / "table.json"), "--ontology",
            str(tmp_path / "ont.json"), "--veto", "0", "--out", str(tmp_path / "c.json")]
    assert cg.main(args) == 0
    res = json.loads((tmp_path / "c.json").read_text())
    assert res["chosen"] == "0.9" and res["targets"]["0.8"]["TP_FP_FN"] == [2, 1, 0]
    assert res["targets"]["0.95"]["TP_FP_FN"] == [1, 0, 1]
    assert cg.main(args + ["--precision", "1.01"]) == 4
    assert cg.main(args + ["--report-only"]) == 0 and json.loads((tmp_path / "c.json").read_text())["chosen"] is None
