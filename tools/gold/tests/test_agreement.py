import pytest

from agreement import added_agreement, catch_rate, cohen_kappa, report, verdict_agreement


def it(i, va, vb, planted=False, kind="car-like vehicle"):
    return {"id": i, "frame": "f", "bbox": [0, 0, 10, 10], "proposed_kind": kind, "proposed_by": ["teacher"],
            "planted": planted, "verdicts": {"a1": va, "a2": vb}, "final": None, "added_by": None}


def test_kappa_known_value():
    # 2x2 table: both yes 20, a yes b no 5, a no b yes 10, both no 15 -> po 0.7, pe 0.5, kappa 0.4
    pairs = [(1, 1)] * 20 + [(1, 0)] * 5 + [(0, 1)] * 10 + [(0, 0)] * 15
    assert cohen_kappa(pairs) == pytest.approx(0.4)
    assert cohen_kappa([(1, 1)] * 5) is None
    assert cohen_kappa([]) is None


def test_verdicts():
    items = [it(1, "right", "right"), it(2, "right", "group"), it(3, "wrong", "wrong"), it(4, "unsure", "wrong"),
             it(5, "group", "wrong"), it(6, "wrong", "right", planted=True)]
    r = verdict_agreement(items, "a1", "a2")
    assert r["items"] == 5  # the planted item is left out
    assert r["identical"] == pytest.approx(2 / 5)
    # binary (right-or-group = 1), unsure dropped: (1,1) (1,1) (0,0) (1,0)
    assert r["kappa_items"] == 4
    po, pe = 3 / 4, (3 / 4) * (2 / 4) + (1 / 4) * (2 / 4)
    assert r["kappa"] == pytest.approx((po - pe) / (1 - pe))


def added(i, who, box, kind="pedestrian", frame="f"):
    return {"id": i, "frame": frame, "bbox": box, "bbox_final": None, "kind": kind, "proposed_kind": None,
            "proposed_by": [], "planted": False, "verdicts": {}, "added_by": who}


def test_added():
    gold = {
        "frames": [{"frame": "f", "annotators": ["a1", "a2"]}, {"frame": "g", "annotators": ["a1"]}],
        "items": [
            added(1, "a1", [0, 0, 10, 20]), added(2, "a2", [1, 0, 11, 20]),  # same object
            added(3, "a1", [50, 0, 60, 20]), added(4, "a2", [50, 0, 60, 20], kind="rider"),  # kinds differ
            added(5, "a1", [100, 0, 110, 20]),  # only a1
            added(6, "a1", [0, 0, 10, 20], frame="g"),  # frame a2 did not label
        ],
    }
    r = added_agreement(gold, "a1", "a2")
    assert r["frames"] == 1 and r["added_a1"] == 3 and r["added_a2"] == 2 and r["matched"] == 1
    assert r["share_of_a1_also_by_a2"] == pytest.approx(1 / 3)
    assert r["share_of_a2_also_by_a1"] == pytest.approx(1 / 2)
    assert r["both"] == pytest.approx(2 / 5)


def test_catch_rate():
    items = [it(1, "wrong", "wrong", planted=True), it(2, "right", "wrong", planted=True),
             it(3, "unsure", "right", planted=True), it(4, "right", "right")]
    items[0]["final"] = "wrong"
    r = catch_rate(items)
    assert r["planted"] == 3
    assert r["a1"] == {"judged": 3, "caught": 1, "rate": pytest.approx(1 / 3)}
    assert r["a2"]["rate"] == pytest.approx(2 / 3)
    assert r["final"]["judged"] == 1 and r["final"]["rate"] == 1


def test_report_pairs():
    gold = {"frames": [{"frame": "f", "annotators": ["a1", "a2"]}], "items": [it(1, "right", "right")]}
    r = report(gold, by_kind=True)
    assert r["annotators"] == ["a1", "a2"] and list(r["pairs"]) == ["a1-a2"]
    assert r["pairs"]["a1-a2"]["verdicts"]["identical"] == 1
    assert "car-like vehicle" in r["pairs"]["a1-a2"]["verdicts_by_kind"]


def test_skipped_frames_are_left_out():
    gold = {
        "frames": [{"frame": "f", "annotators": ["a1", "a2"]},
                   {"frame": "s", "annotators": ["a1", "a2"], "skipped": {"a2": "disturbing"}}],
        "items": [it(1, "right", "right"), dict(it(2, "right", "wrong"), frame="s"),
                  dict(it(3, "right", "wrong", planted=True), frame="s")],
    }
    r = report(gold)
    assert r["frames_skipped"] == 1 and r["catch_rate"]["planted"] == 0
    assert r["pairs"]["a1-a2"]["verdicts"]["items"] == 1
