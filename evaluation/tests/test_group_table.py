"""Tests of evaluation/group_table.py: per-group P, R and F1 of several prediction files."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import group_table as G  # noqa: E402

GT = {"f1": {"width": 100, "height": 100, "boxes": [
    {"group": "car", "bbox": [0, 0, 40, 40]}, {"group": "car", "bbox": [50, 50, 90, 90]},
    {"group": "person", "bbox": [0, 50, 30, 95]}]},
    "f2": {"width": 100, "height": 100, "boxes": [{"group": "person", "bbox": [10, 10, 40, 60]}]}}
PRED = {"f1": [{"group": "car", "bbox": [0, 0, 40, 40], "score": 0.9},
               {"group": "car", "bbox": [60, 0, 99, 30], "score": 0.2},
               {"group": "person", "bbox": [0, 50, 30, 95], "score": 0.8}],
        "f2": [{"group": "person", "bbox": [10, 10, 40, 60], "score": 0.4}]}


def test_counts_per_group():
    tp, fp, fn = G.counts(GT, PRED, 0, None)
    assert (tp["car"], fp["car"], fn["car"]) == (1, 1, 1)
    assert (tp["person"], fp["person"], fn["person"]) == (2, 0, 0)


def test_threshold_and_frames_and_table(tmp_path, capsys):
    (tmp_path / "gt.json").write_text(json.dumps(GT))
    (tmp_path / "p.json").write_text(json.dumps(PRED))
    (tmp_path / "frames.txt").write_text("f1\n")
    G.main([str(tmp_path / "gt.json"), f"a={tmp_path / 'p.json'}@0.5", "--min-side", "0", "--min-objects", "1",
            "--frames", str(tmp_path / "frames.txt")])
    lines = capsys.readouterr().out.strip().split("\n")
    rows = {line.split("\t")[0]: line.split("\t")[1:] for line in lines[1:]}
    assert rows["car"] == ["2", "100.0", "50.0", "0.667"] and rows["person"] == ["1", "100.0", "100.0", "1.000"]
