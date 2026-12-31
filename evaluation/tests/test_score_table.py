"""The table of boxes against human labels from stored scoring results."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import score_table as st  # noqa: E402


def result(scores: dict) -> dict:
    def files(side):
        return {k: {"P": p, "R": r, "F1": 2 * p * r / (p + r)} for k, (p, r) in scores.items()}
    pairs = {"labels:detector_alone": {"all": [0.01, -0.002, 0.02]}}
    return {"sides": {side: {"sets": {"all frames": {"frames": 3, "variants": {"all groups": {
        "files": files(side), "pairs": pairs}}}}} for side in ("0", "24")}}


def test_best_in_bold_pending_rows_and_intervals(tmp_path):
    scores = {"labels": (0.8, 0.7), "detector_alone": (0.7, 0.75), "labels_precise": (0.95, 0.5)}
    text = st.render({"vistas": result(scores), "idd": result(scores)}, precise_pending=True)
    row = "| TraffCOCO, trained detector | Vistas training labels (its detector) | **0.747** | **80.0** / 70.0 /"
    assert row in text
    assert "waiting for the refitted gate" in text and "95.0" not in text
    assert "| Vistas | images | trained detector | trained detector alone | F1 | +0.010 [-0.002, +0.020] |" in text
    assert "| precision |" not in text
    assert "| YOLOE-26x | open vocabulary | not scored | not scored |" in text
    doc = tmp_path / "r.md"
    doc.write_text("# R\n")
    st.write_docs(text, doc)
    st.write_docs(text, doc)
    assert doc.read_text().count(f"<!-- {st.NAME}: start -->") == 1


def test_precision_recall_rows_and_drive_wording():
    scores = {"labels": (0.8, 0.7), "detector_alone": (0.7, 0.75)}
    res, extra = result(scores), result(scores)
    res["sides"]["24"]["sets"]["all frames"]["resampled"] = "whole clusters (102) by __(.+)__"
    for side in ("0", "24"):
        extra["sides"][side]["sets"]["all frames"]["variants"]["all groups"]["pairs"]["labels:detector_alone"].update(
            {"P": [0.014, 0.008, 0.02], "R": [-0.035, -0.04, -0.03]})
    st.merge_pairs(res, extra)
    text = st.render({"vistas": result(scores), "idd": res})
    head = "| IDD | 102 whole drives | trained detector | trained detector alone |"
    assert f"{head} precision | +1.4 [+0.8, +2.0] |" in text
    assert f"{head} recall | -3.5 [-4.0, -3.0] |" in text
    bad = result(scores)
    bad["sides"]["24"]["sets"]["all frames"]["variants"]["all groups"]["pairs"]["labels:detector_alone"] = {
        "all": [0.5, 0, 1], "P": [0, 0, 0], "R": [0, 0, 0]}
    try:
        st.merge_pairs(result(scores), bad)
        raise AssertionError("a different F1 interval must stop the merge")
    except SystemExit:
        pass


def test_further_results_are_merged_under_new_names():
    scores = {"labels": (0.8, 0.7), "detector_alone": (0.7, 0.75)}
    res = result(scores)
    extra = result({"labels": (0.8, 0.7), "new_gate": (0.9, 0.6), "detector_at_0.40": (0.88, 0.62)})
    for side in ("0", "24"):
        extra["sides"][side]["sets"]["all frames"]["variants"]["all groups"]["pairs"] = {
            "new_gate:detector_at_0.40": {"all": [-0.03, -0.04, -0.02], "P": [0.008, 0.004, 0.012],
                                          "R": [-0.056, -0.06, -0.05]}}
    res["sides"]["24"]["sets"]["all frames"]["variants"]["all groups"]["files"]["labels_precise"] = {
        "P": 0.5, "R": 0.5, "F1": 0.5}
    st.drop(res, {"labels_precise"})
    st.merge_more(res, extra, {"new_gate": "labels_precise"})
    st.merge_more(res, extra, {"new_gate": "labels_precise"})
    text = st.render({"vistas": res, "idd": result(scores)})
    assert "| TraffCOCO, trained detector, high precision | Vistas training labels (its detector) | 0.720 | " \
        "**90.0** / 60.0 / 0.720 |" in text
    assert "| Vistas | images | trained detector, high precision | trained detector alone, score >= 0.40 | " \
        "precision | +0.8 [+0.4, +1.2] |" in text
    assert "| IDD | images | trained detector, high precision |" not in text
    bad = result({"labels": (0.5, 0.5)})
    try:
        st.merge_more(result(scores), bad)
        raise AssertionError("different numbers for the same file must stop the merge")
    except SystemExit:
        pass
