"""Checks for the scene answer parser: compact one-object-per-line answers survive one broken object."""

from annotation_pipeline.pipeline.scene_understanding import SceneUnderstandingEngine


def parse(text):
    engine = SceneUnderstandingEngine.__new__(SceneUnderstandingEngine)
    return engine._parse_json_response(text)


def test_compact_answer_with_a_broken_object_keeps_the_others():
    text = (
        "[\n"
        '{"observed_object":"white car","object_group":"vehicle","description":"a","confidence":1.0},\n'
        '{"observed_object":"sign","object_group":"traffic_sign","description":"b" "confidence":0.9},\n'
        '{"observed_object":"pedestrian","object_group":"road_user","description":"c","confidence":1.0}\n'
        "]"
    )
    names = [o["observed_object"] for o in parse(text)]
    assert names == ["white car", "pedestrian"]


def test_indented_answer_still_parses():
    text = '```json\n[\n  {\n    "object_id": 1,\n    "observed_object": "bus"\n  },\n]\n```'
    assert [o["observed_object"] for o in parse(text)] == ["bus"]


def test_truncated_compact_answer_keeps_whole_lines():
    text = '[\n{"observed_object":"car"},\n{"observed_object":"van"},\n{"observed_obj'
    assert [o["observed_object"] for o in parse(text)] == ["car", "van"]
