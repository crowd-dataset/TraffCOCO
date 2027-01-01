"""The verification record file of a frame keeps every question of the run, also of boxes a pass dropped."""

import json

from annotation_pipeline.pipeline import conflict_check as cc


def rec(box, kind="verify", label="car", answer="car"):
    return {"label": label, "bbox": box, "kind": kind, "label_before": label, "candidates": [label, "truck"],
            "answer": answer, "action": "confirmed"}


def test_first_write_is_unchanged(tmp_path):
    path = tmp_path / "f.json"
    records = [rec([1, 2, 3, 4]), rec([5, 6, 7, 8])]
    cc.write_records(path, records)
    assert path.read_text(encoding="utf-8") == json.dumps(records, indent=2)


def test_later_pass_merges_and_keeps_dropped_boxes(tmp_path):
    path = tmp_path / "g.json"
    dropped, kept = rec([1, 2, 3, 4], answer="none of these"), rec([5, 6, 7, 8])
    cc.write_records(path, [dropped, kept])
    later = rec([9, 9, 20, 20], kind="rider_type", label="motorcyclist")
    cc.write_records(path, [kept, later])  # the second pass sees only the boxes still present
    assert json.loads(path.read_text(encoding="utf-8")) == [dropped, kept, later]


def test_a_record_asked_again_is_replaced_in_place(tmp_path):
    path = tmp_path / "h.json"
    first, other = rec([1, 2, 3, 4]), rec([5, 6, 7, 8])
    cc.write_records(path, [first, other])
    again = dict(first, answer="truck", action="relabelled")
    cc.write_records(path, [again])
    assert json.loads(path.read_text(encoding="utf-8")) == [again, other]


def test_a_file_from_an_earlier_process_is_replaced(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps([rec([1, 1, 2, 2])]), encoding="utf-8")
    new = [rec([5, 6, 7, 8])]
    cc.write_records(path, new)
    assert json.loads(path.read_text(encoding="utf-8")) == new
