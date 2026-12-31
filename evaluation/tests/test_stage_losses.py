"""Stage tracing of detector boxes through a run, and the simulated protection of confident detector boxes."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import detector_protection  # noqa: E402
import stage_losses  # noqa: E402


def box(group, x, score=0.9):
    return {"group": group, "cls": group, "bbox": [x, 0, x + 50, 50], "score": score}


def test_stage_reasons_and_protection(tmp_path):
    run = tmp_path / "run"
    for part in ("logs", "detector_proposals", "conflict_check"):
        (run / part).mkdir(parents=True)
    (run / "logs" / "r.log").write_text(
        "x - shape_check - Duplicate check | image='f.png' | dropped car box [100.0, 0.0, 150.0, 50.0] "
        "(80% of its mask lies on car box [90.0, 0.0, 160.0, 50.0])\n")
    cache = [{"bbox": b, "group": "car"} for b in ([0, 0, 50, 50], [100, 0, 150, 50], [200, 0, 250, 50])]
    (run / "detector_proposals" / "f.json").write_text(json.dumps({"proposals": cache}))
    (run / "conflict_check" / "f.json").write_text(json.dumps(
        [{"label": "car", "bbox": [200, 0, 250, 50], "kind": "verify", "action": "dropped_not_seen"}]))
    gt = {"f": {"boxes": [{"group": "car", "bbox": [x, 0, x + 50, 50]} for x in (0, 100, 200)]}}
    dets = {"f": [box("car", 0), box("car", 100, 0.6), box("car", 200, 0.3)]}
    export = {"f": [box("car", 0)]}
    res = stage_losses.analyse(run, dets, export, gt, ["f"], 0, None)
    assert res["tp"]["car"] == {"detector TP": 3, "object still found": 1, "lost: mask duplicate check (car)": 1,
                                "lost: conflict check: verify/dropped_not_seen": 1}
    out, counts = detector_protection.simulate(res, export, {"car": 0.5}, removals_only=True)
    assert counts == {"tp put back": 1, "fp put back": 0} and len(out["f"]) == 2
    out, counts = detector_protection.simulate(res, export, {"car": 0.2}, removals_only=True)
    assert counts["tp put back"] == 2


def test_thresholds_reach_target():
    gt = {"f": {"boxes": [{"group": "car", "bbox": [x, 0, x + 50, 50]} for x in range(0, 1000, 100)]}}
    pred = {"f": [box("car", x, 0.9 - x / 10000) for x in range(0, 1000, 100)]
            + [box("car", 2000 + x, 0.5 - x / 10000) for x in range(0, 1000, 100)]}
    res = detector_protection.thresholds(gt, pred, 0.95, 5, 0)
    assert 0.5 < res["car"] <= 0.9
