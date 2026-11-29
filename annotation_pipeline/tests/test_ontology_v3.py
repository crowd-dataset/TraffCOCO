"""Checks for the v3 ontology (box classes over the v2 fine classes)."""

import json
import subprocess
import sys
from pathlib import Path

from annotation_pipeline.models.ontology.ontology_v3 import OntologyV3, load_ontology_v3

ROOT = Path(__file__).resolve().parents[2]
ONTOLOGY_DIR = ROOT / "annotation_pipeline" / "models" / "ontology"


def _v2_names():
    v2 = json.loads((ONTOLOGY_DIR / "traffic_ontology_v2.json").read_text(encoding="utf-8"))
    return [c["class_name"] for c in v2["classes"]]


def test_v3_file_is_up_to_date():
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "make_ontology_v3.py"), "--check"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_every_v2_class_has_a_place():
    o = load_ontology_v3()
    for name in _v2_names():
        assert o.is_known(name), name


def test_box_ids_are_fixed_and_unique():
    o = load_ontology_v3()
    ids = [b["id"] for b in o.box_classes]
    assert ids == list(range(1, len(ids) + 1))
    assert len({b["name"] for b in o.box_classes}) == len(ids)


def test_duplicates_surfaces_and_states():
    o = load_ontology_v3()
    assert o.fine_type("guard_rail") == "guardrail"
    assert o.box_class("guard_rail") == "guardrail"
    assert o.box_class("bakkie") == "pickup_truck"
    assert o.box_class("traffic_light_red") == "traffic_light"
    assert o.box_class("traffic_light_3_phase") == "traffic_light"
    assert o.box_class("matatu") == "minibus"
    assert o.box_class("speed_limit_sign") == "speed_limit_sign"
    assert o.box_class("sidewalk") is None
    assert o.box_class("lane_divider_solid") is None
    assert not o.is_known("no_such_class")


def test_language_and_local_name_variants_merge():
    o = load_ontology_v3()
    for name in ("stop_sign_cn", "stop_sign_kh", "stop_sign_pr", "stop_sign_cu", "stop_sign_ca_m"):
        assert o.fine_type(name) == "stop_sign", name
    assert o.fine_type("stop_sign_jp") == "stop_sign_jp"  # inverted triangle: a different sign
    assert o.fine_type("yield_sign_us") == "yield_sign"
    assert o.fine_type("clearway_sign") == "no_stopping_sign"
    assert o.fine_type("traffic_light_bus") == "bus_signal"
    assert o.fine_type("tuk_tuk") == "auto_rickshaw"
    assert o.fine_type("boda_boda") == "motorcycle"
    for name in ("matatu", "danfo", "dala_dala", "angkot"):
        assert o.fine_type(name) == "minibus", name
    assert o.box_class("minibus") == "minibus"
    assert o.fine_type("bus_lane_sign_uk") == "bus_lane_sign"
    assert o.fine_type("bus_only_lane_sign_kr") == "bus_lane_sign"
    v3 = json.loads((ONTOLOGY_DIR / "traffic_ontology_v3.json").read_text(encoding="utf-8"))
    names = [c["class_name"] for c in v3["classes"]]
    assert len(names) == len(set(names))
    assert not set(v3["aliases"]) & set(names)
    assert set(v3["aliases"].values()) <= set(names)
    fines = [f for b in v3["box_classes"] for f in b["fine_types"]]
    assert sorted(fines) == sorted(c["class_name"] for c in v3["classes"] if c["box_class"])
    stop = next(c for c in v3["classes"] if c["class_name"] == "stop_sign")
    assert "停" in stop["embedding_text"]  # the search still finds the merged variants


def test_convert_coco_keeps_fine_type_and_drops_surfaces():
    o = load_ontology_v3()
    coco = {
        "info": {"description": "t"},
        "images": [{"id": 1, "file_name": "a.png"}],
        "categories": [
            {"id": 1, "name": "traffic light red"},
            {"id": 2, "name": "sidewalk"},
            {"id": 3, "name": "guard_rail"},
            {"id": 4, "name": "made_up"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5],
             "attributes": {"text": "x"}},
            {"id": 2, "image_id": 1, "category_id": 2, "bbox": [0, 0, 5, 5]},
            {"id": 3, "image_id": 1, "category_id": 3, "bbox": [0, 0, 5, 5]},
            {"id": 4, "image_id": 1, "category_id": 4, "bbox": [0, 0, 5, 5]},
        ],
    }
    out, stats = o.convert_coco(coco)
    names = {c["id"]: c["name"] for c in out["categories"]}
    assert len(out["categories"]) == len(o.box_classes)
    got = [(names[a["category_id"]], a["attributes"]["fine_type"]) for a in out["annotations"]]
    assert got == [("traffic_light", "traffic_light_red"), ("guardrail", "guardrail")]
    assert out["annotations"][0]["attributes"]["text"] == "x"
    assert stats["surface_dropped"] == {"sidewalk": 1}
    assert stats["unknown_dropped"] == {"made_up": 1}
    assert coco["categories"][0]["name"] == "traffic light red"  # input unchanged


def test_box_class_names_accepted_as_fine_names():
    o = OntologyV3({
        "box_classes": [{"id": 1, "name": "warning_sign", "supercategory": "traffic_sign"}],
        "classes": [], "aliases": {},
    })
    assert o.box_class("warning_sign") == "warning_sign"
