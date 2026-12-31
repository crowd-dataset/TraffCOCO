"""Stage ablation: stage times from a log, replay exactness, and the generated section of the results file."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stage_ablation as sa  # noqa: E402

LOG = """2026-12-06 10:00:00,1 - INFO     - __main__ - start
2026-12-06 10:00:10,1 - INFO     - __main__ - ONTOLOGY REASONING
2026-12-06 10:00:12,1 - INFO     - __main__ - LOCATE ANYTHING GROUNDING
2026-12-06 10:00:30,1 - INFO     - __main__ - DETECTOR PROPOSALS
2026-12-06 10:00:40,1 - INFO     - __main__ - FINAL SAM 2 SEGMENTATION
2026-12-06 10:01:40,1 - INFO     - __main__ - done
"""


def test_stage_seconds(tmp_path):
    log = tmp_path / "run.log"
    log.write_text(LOG)
    assert sa.stage_seconds(log) == {"scene": 10, "ontology": 2, "grounding": 18, "detectors": 10,
                                     "fusion and VLM verification": 60}


def test_replay_exactness(tmp_path):
    paths = []
    for k in range(2):
        p = tmp_path / f"r{k}.json"
        use = {"conflict_check": {"replayed": 5, "no_stored_reply": k}}
        p.write_text(json.dumps({"stored_replies": {"use": use}}))
        paths.append(str(p))
    assert sa.replay_exactness(paths) == {"conflict_check.replayed": 10, "conflict_check.no_stored_reply": 1}


RESULTS = {
    "reference": "A", "repeat": "A2", "min_side": 24.0, "resamples": 2000, "seed": 0, "real": 0.005,
    "sets": {"idd": {"frames": 3, "arms": {
        "A": {"f1": 0.7, "delta": 0.0, "lo": 0.0, "hi": 0.0, "real": False},
        "off": {"f1": 0.6, "against": "A", "delta": -0.1, "lo": -0.12, "hi": -0.08, "real": True}}}},
    "arms": {"A": {"label": "full pipeline", "how": "run", "stage": None},
             "off": {"label": "no verification", "how": "replay", "stage": "fusion and VLM verification",
                     "replay": {"conflict_check.no_stored_reply": 2, "conflict_check.replayed": 8,
                                "masks.no_stored_mask": 5}}},
    "timing": {"idd": {"fusion and VLM verification": 0.25}},
}


def test_docs_section_is_written_and_replaced(tmp_path):
    results, doc = tmp_path / "r.json", tmp_path / "results.md"
    results.write_text(json.dumps(RESULTS))
    doc.write_text("# Results\n\ntext\n")
    sa.main(["docs", "--results", str(results), "--docs", str(doc), "--gpu-runs", "off"])
    first = doc.read_text()
    row = "| no verification | approximate (replay); GPU run below | 0.6000, -0.1000 [-0.1200, -0.0800] vs A (real)"
    assert first.count(sa.START) == 1 and row in first and "| 25.0% | 2 of 10 (20.0%) |" in first
    sa.main(["docs", "--results", str(results), "--docs", str(doc), "--gpu-runs", "off"])
    assert doc.read_text() == first and first.startswith("# Results\n\ntext\n")


def test_holm():
    adjusted = sa.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == {"a": 0.03, "c": 0.06, "b": 0.06}


def test_earlier_sentence():
    text = sa.earlier_sentence(RESULTS, "First 3 frames")
    assert text == "First 3 frames: idd (3 frames): off -0.1000."
