"""Cost model: teacher and student costs from timing folders, the curve fit and the generated section."""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cost_model as cm  # noqa: E402


def make(tmp_path: Path) -> tuple[Path, Path, Path]:
    timing = tmp_path / "timing"
    for run, frames in (("a_x", 2), ("b_x_ref", 2), ("b_x_lever", 2)):
        (timing / run / "random_frames").mkdir(parents=True)
        for k in range(frames):
            (timing / run / "random_frames" / f"f{k}.png").write_bytes(b"")
    (timing / "progress.log").write_text(
        "2026-01-01 00:00:00 start a_x\n2026-01-01 00:01:40 end a_x EXIT 0\n"
        "2026-01-01 00:02:00 start b_x_ref\n2026-01-01 00:02:40 end b_x_ref EXIT 0\n"
        "2026-01-01 00:03:00 start b_x_lever\n2026-01-01 00:03:20 end b_x_lever EXIT 0\n")
    student = tmp_path / "student"
    (student / "human_png" / "images" / "train").mkdir(parents=True)
    for k in range(10):
        (student / "human_png" / "images" / "train" / f"t{k}.jpg").write_bytes(b"")
    (student / "train_human_1799.log").write_text("5 epochs completed in 0.010 hours.\n")
    (student / "progress.log").write_text("2026-01-01 01:00:00 trained\n2026-01-01 01:00:30 predicted\n")
    (student / "predict.log").write_text("7 boxes on 100 frames -> a.json\n3 boxes on 50 frames -> b.json\n")
    curve = tmp_path / "curve.json"
    curve.write_text(json.dumps({"sets": {"s": {"models": {
        "teacher_100": {"f1": 0.5}, "teacher_1000": {"f1": 0.6}, "human_100": {"f1": 0.9}}}}}))
    return timing, student, curve


def test_costs_and_fit(tmp_path):
    timing, student, curve = make(tmp_path)
    teacher = cm.teacher_costs(timing)
    assert teacher["x"] == {"frames": 2, "released": 50.0, "with_setting": 40.0}
    s = cm.student_costs(student, "human_1799")
    assert math.isclose(s["train_seconds_per_image_epoch"], 36 / 50) and s["label_seconds_per_frame"] == 0.2
    fit = cm.fit_curve(json.loads(curve.read_text()))["s"]
    assert math.isclose(fit["a"] + fit["b"] * math.log(1000), 0.6)


def test_docs_section(tmp_path):
    timing, student, curve = make(tmp_path)
    doc = tmp_path / "results.md"
    doc.write_text("# Results\n")
    args = ["--timing", str(timing), "--student", str(student), "--curve", str(curve), "--docs", str(doc)]
    cm.main(args)
    first = doc.read_text()
    assert first.count(cm.START) == 1 and "| 20,000 | 11.6 | 9.3 |" in first
    cm.main(args)
    assert doc.read_text() == first


def test_stored_result_human_times_and_figure(tmp_path):
    timing, student, curve = make(tmp_path)
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps({"f": {"boxes": [{"bbox": [0, 0, 30, 30]}, {"bbox": [0, 0, 10, 30]}]},
                              "g": {"boxes": [{"bbox": [0, 0, 40, 50]}]}}))
    stored, doc = tmp_path / "cost.json", tmp_path / "results.md"
    doc.write_text("# Results\n")
    cm.main(["--timing", str(timing), "--student", str(student), "--curve", str(curve), "--gt", f"x={gt}",
             "--json", str(stored)])
    result = json.loads(stored.read_text())
    assert result["boxes_per_frame"] == {"x": 1.0}
    box = [h for h in result["human"] if h["per"] == "box"][0]
    assert box["seconds_per_frame"] == {"x": box["seconds"]}
    cm.main(["--stored", str(stored), "--docs", str(doc)])
    assert "Published times of human annotation" in doc.read_text()
