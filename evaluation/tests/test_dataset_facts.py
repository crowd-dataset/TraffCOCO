import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset_facts import frame_facts, ontology_facts  # noqa: E402


def test_ontology_counts_places_standards_and_groups():
    classes = [
        {"class_name": "van", "country": "Global (all)", "super_category": "vehicle", "traffic_standard": "Global"},
        {"class_name": "matatu", "country": "Kenya", "super_category": "vehicle", "traffic_standard": None},
        {"class_name": "bridge", "country": "Peru, Global", "super_category": "road_infrastructure",
         "traffic_standard": "MUTCD", "common_confusions": ["tunnel"]},
    ]
    facts, groups = ontology_facts(classes)
    assert facts["fine classes"] == 3
    assert facts["valid worldwide"] == 2
    assert facts["tied to countries or regions"] == 1
    assert facts["name a traffic standard"] == 1
    assert facts["list confusable classes"] == 1
    assert facts["fall in no scoring group"] == 1
    assert groups == {"car": 2, "truck": 1, "bus": 1}


def test_frame_counts():
    rows = [
        {"video": "a", "country": "Kenya", "continent": "Africa", "time_of_day": "day"},
        {"video": "a", "country": "Kenya", "continent": "Africa", "time_of_day": "night"},
    ]
    facts = frame_facts(rows)
    assert (facts["frames"], facts["videos"], facts["country"]["Kenya"]) == (2, 1, 2)
