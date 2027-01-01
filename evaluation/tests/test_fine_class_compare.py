"""Fine-class comparison of two runs: box matching, agreement and the rickshaw family."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fine_class_compare as fc  # noqa: E402


def box(cls, group, bbox):
    return {"cls": cls, "group": group, "bbox": bbox}


def test_agreement_counts_changed_classes():
    a = {"f": [box("stop_sign", "traffic_sign", [0, 0, 10, 10]), box("car", "car", [20, 20, 40, 40])]}
    b = {"f": [box("yield_sign", "traffic_sign", [0, 0, 10, 9]), box("car", "car", [20, 20, 40, 40]),
               box("bus", "bus", [50, 50, 60, 60])]}
    r = fc.agreement(a, b)
    assert r["matched"] == 2 and r["differ"] == 1
    assert r["by_group"]["traffic_sign"] == {"matched": 1, "differ": 1}
    assert r["top_changes"] == [["stop_sign", "yield_sign", 1]]


def test_rickshaw_family_and_paired_difference():
    gt = {"f": {"boxes": [{"name": "autorickshaw", "group": "other_vehicle", "bbox": [0, 0, 10, 10]}]},
          "g": {"boxes": [{"name": "autorickshaw", "group": "other_vehicle", "bbox": [0, 0, 10, 10]}]}}
    a = {"f": [box("cart", "other_vehicle", [0, 0, 10, 10])], "g": [box("tuk_tuk", "other_vehicle", [0, 0, 10, 10])]}
    b = {"f": [box("auto_rickshaw", "other_vehicle", [0, 0, 10, 10])],
         "g": [box("tuk_tuk", "other_vehicle", [0, 0, 10, 10])]}
    fa, fb = fc.rickshaw_family(gt, a), fc.rickshaw_family(gt, b)
    assert fa == {"f": [0, 1], "g": [1, 1]} and fb == {"f": [1, 1], "g": [1, 1]}
    r = fc.compare_family(fa, fb, 200, 0)
    assert r["difference"] == 0.5 and r["interval"][0] >= 0


def test_group_files_are_taken_as_they_are_and_clusters_resample(tmp_path):
    import json
    groups = {"x__d1__1": [box("car", "car", [0, 0, 10, 10])]}
    p = tmp_path / "g.json"
    p.write_text(json.dumps(groups))
    assert fc.to_groups([str(p)], "unused", tmp_path, "a") == groups
    fa = {f"x__d{k % 3}__{k}": [k % 2, 1] for k in range(12)}
    fb = {f: [1, 1] for f in fa}
    r = fc.compare_family(fa, fb, 300, 0, "__(.+)__")
    assert r["difference"] == 0.5 and r["interval"][0] <= 0.5 <= r["interval"][1]


def test_render_says_no_claim_and_uses_the_section_name():
    fam = {"a": {"matched": 0, "share_right": 0.0}, "b": {"matched": 30, "share_right": 0.9},
           "difference": 0.9, "interval": [0.8, 1.0]}
    res = {"vistas": {"agreement": {"matched": 1, "differ": 0, "by_group": {}, "top_changes": []},
                      "families": {"sign kind": fam}}}
    text = fc.render(res, "A", "B", name="fine classes, A against B")
    assert "| vistas | sign kind | 0 of 0 (0.000) | 27 of 30 (0.900) | no claim |" in text
    assert text.startswith("<!-- fine classes, A against B: start -->")
