"""
Tests of tools/replay_export.py on a small synthetic run folder (two frames, eight boxes).

  uv run --offline --no-project --with pytest --with pillow --with numpy pytest tools/tests

They need only Pillow and NumPy: the steps under test are the pipeline modules that import without torch (fusion,
de-duplication, verification, rider rule, occupant check, mask rules); the classifiers are stand-ins. Without
pytest (the pipeline environment on the Spark has none) run the file itself:
``python tools/tests/test_replay_export.py``.
"""

from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import replay_export as rx  # noqa: E402

FRAME = "aaaaaaaaaaa_10.png"
STEM = "aaaaaaaaaaa_10"
CAR, PERSON_ON_BIKE, BIKE = [102, 402, 298, 518], [600, 300, 640, 420], [596, 360, 648, 440]
SIGN = [900, 100, 960, 160]
OCCUPANT, WALL, LAMP, LIGHT = [150, 420, 180, 470], [1000, 300, 1040, 400], [1100, 50, 1130, 400], [700, 50, 720, 110]
# What the scene VLM "said" in the synthetic run, by box.
REPLIES = {
    tuple(CAR): ["car", "car"],
    tuple(PERSON_ON_BIKE): ["pedestrian", "pedestrian"],
    tuple(BIKE): ["motorcycle", "motorcycle"],
    tuple(SIGN): ["unreadable_traffic_sign"],
    tuple(OCCUPANT): ["pedestrian", "pedestrian"],
    tuple(WALL): ["not_a_vehicle_or_person", "not_a_vehicle_or_person"],
    tuple(LAMP): ["streetlight"],
    tuple(LIGHT): ["traffic_light_3_phase", "traffic_light_3_phase"],
    (10, 10, 110, 80): ["car", "car"],
}
LOG = (
    "2026-12-05 10:00:00,000 - INFO     - annotation_pipeline.pipeline.conflict_check - Sign type | "
    "unreadable_traffic_sign box [900, 100, 960, 160] | 'A red octagon with the word 'STOP'\nin white.' | "
    "options ['stop_sign', 'no_entry_sign'] | replies ['stop_sign', 'stop_sign'] -> stop_sign\n"
    "2026-12-05 10:00:01,000 - INFO     - annotation_pipeline.pipeline.occupants - Occupant check | "
    f"{FRAME} box (150.0, 420.0, 180.0, 470.0) | answers ['occupant', 'occupant'] -> dropped\n"
    "2026-12-05 10:00:02,000 - INFO     - __main__ - Occupant check: {'asked': 1, 'dropped': 1}\n"
)


class Fixed:
    """A classifier that gives every box the same probabilities."""

    def __init__(self, probs: dict[str, float], threshold: float = 0.9):
        self.probs, self.threshold = probs, threshold

    def predict(self, image, boxes):
        return [dict(self.probs) for _ in boxes]


CLASSIFIERS = {
    "signal_type": Fixed({"vehicle": 0.95, "pedestrian": 0.03, "bicycle": 0.02}),
    "light_state": Fixed({"red": 0.95, "yellow": 0.02, "green": 0.02, "off": 0.01}),
    "two_wheeler": Fixed({"motorcycle": 0.99, "scooter": 0.01}),
}


def _grounded(object_id: int, name: str, bbox: list[int]) -> dict:
    return {"object_id": object_id, "bbox": [float(v) for v in bbox], "final_label": name.replace("_", " "),
            "class_name": name, "scene_confidence": 0.9, "ontology_score": 0.8, "grounding_confidence": None}


def _proposal(name: str, bbox: list[int], confidence: float, detector: str, label: str) -> dict:
    return {"class_name": name, "bbox": [float(v) for v in bbox], "detector": detector, "detector_label": label,
            "detector_confidence": confidence}


def _mask(folder: Path, name: str, size: tuple[int, int], bbox: list[int]) -> dict:
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    mask[bbox[1] + 2:bbox[3] - 2, bbox[0] + 2:bbox[2] - 2] = 255
    Image.fromarray(mask).save(folder / name)
    return {"bbox": [float(v) for v in bbox], "mask": f"/somewhere/else/{name}", "score": 0.9,
            "mask_area_pixels": int((mask > 0).sum()), "status": "segmented"}


def make_run(root: Path) -> Path:
    """A run folder as the pipeline leaves it, without the verification replies and without an export."""

    run, out = root / "run", root / "run" / "outputs"
    for folder in ("random_frames", "outputs/semantic_verification/inputs", "outputs/detector_proposals",
                   "outputs/segmentation/masks", "outputs/logs", "outputs/conflict_check"):
        (run / folder).mkdir(parents=True)
    Image.new("RGB", (1280, 720), (90, 90, 90)).save(run / "random_frames" / FRAME)
    Image.new("RGB", (640, 360), (60, 60, 60)).save(run / "random_frames" / "plain.png")
    (run / "config").write_text(json.dumps({
        "detector_proposals": {"enabled": True, "mode": "replace"}, "run_segmentation": True,
        "run_surface_segmentation": False, "num_images": 0,
    }))
    grounded = [
        _grounded(1, "car", [100, 400, 300, 520]), _grounded(2, "pedestrian", PERSON_ON_BIKE),
        _grounded(3, "motorcycle", BIKE), _grounded(4, "unreadable_traffic_sign", SIGN),
        _grounded(7, "streetlight", LAMP),
    ]
    (out / "semantic_verification" / "inputs" / f"{STEM}.json").write_text(
        json.dumps({"image_name": FRAME, "detections": grounded}))
    labels = {"yolo": ["car", "motorcycle", "person", "traffic light"], "panoptic": ["Traffic Sign (Front)"],
              "yolo_weights": "yolo26x.pt"}
    proposals = [
        _proposal("car", CAR, 0.9, "yolo26x", "car"),
        _proposal("pedestrian", PERSON_ON_BIKE, 0.8, "yolo26x", "person"),
        _proposal("motorcycle", BIKE, 0.7, "yolo26x", "motorcycle"),
        _proposal("unreadable_traffic_sign", SIGN, 0.95, "mask2former_vistas_panoptic", "Traffic Sign (Front)"),
        _proposal("pedestrian", OCCUPANT, 0.5, "yolo26x", "person"),
        _proposal("pedestrian", WALL, 0.9, "yolo26x", "person"),
        _proposal("traffic_light_3_phase", LIGHT, 0.9, "yolo26x", "traffic light"),
    ]
    (out / "detector_proposals" / f"{STEM}.json").write_text(
        json.dumps({"image": FRAME, "labels": labels, "proposals": proposals}))
    (out / "detector_proposals" / "plain.json").write_text(json.dumps({
        "image": "plain.png", "labels": labels,
        "proposals": [_proposal("car", [10, 10, 110, 80], 0.9, "yolo26x", "car")],
    }))
    masks = out / "segmentation" / "masks"
    boxes = [CAR, PERSON_ON_BIKE, BIKE, SIGN, WALL, LAMP, LIGHT]  # the occupant was dropped before SAM 2
    (out / "segmentation" / f"{STEM}.json").write_text(json.dumps({"detections": [
        _mask(masks, f"{STEM}_object_{i}.png", (1280, 720), box) for i, box in enumerate(boxes)
    ]}))
    (out / "segmentation" / "plain.json").write_text(json.dumps({"detections": [
        _mask(masks, "plain_object_0.png", (640, 360), [10, 10, 110, 80]),
    ]}))
    (out / "logs" / "log_test.log").write_text(LOG)
    return run


def run_replay(run: Path, out: Path, **options):
    replay = rx.Replay(run, out, start="inputs", classifiers=CLASSIFIERS, **options)
    images = replay.images()
    export = replay.export(images, replay.replay())
    return replay, replay.write(export)[1]


def record_replies(run: Path, root: Path, replies: dict = REPLIES, skip: tuple = ()) -> None:
    """Write the run's conflict_check files: the questions a first replay asks, with the synthetic replies."""

    probe, _ = run_replay(run, root / "probe")
    assert probe.used["conflict_check"]["no_stored_reply"] == 9  # nothing stored yet: every box is reported
    for stem, records in probe.records.items():
        stored = []
        for record in records:
            box = tuple(int(v) for v in record["bbox"])
            if box in skip:
                continue
            given = replies[box]
            stored.append({**record, "label": record["label_before"], "replies": given,
                           "answer": given[0] if len(set(given)) == 1 else None})
        (run / "outputs" / "conflict_check" / f"{stem}.json").write_text(json.dumps(stored))


def names_by_box(coco: dict) -> dict:
    names = {c["id"]: c["name"] for c in coco["categories"]}
    files = {i["id"]: i["file_name"] for i in coco["images"]}
    return {
        (files[a["image_id"]], tuple(int(v) for v in a["bbox"])): names[a["category_id"]]
        for a in coco["annotations"]
    }


def xywh(box: list[int]) -> tuple:
    return (box[0], box[1], box[2] - box[0], box[3] - box[1])


def baseline(root: Path):
    run = make_run(root)
    record_replies(run, root)
    replay, coco = run_replay(run, root / "base")
    stored = run / "outputs" / "COCO_FORMAT" / "annotations"
    stored.mkdir(parents=True)
    (stored / "instances_final.json").write_text(json.dumps(coco))
    return run, replay, coco


# ---------------------------------------------------------------------- small parts

def test_rle_equals_the_pipeline_loop():
    def loop(mask):  # main._coco_uncompressed_rle
        counts, current, run_length = [], 0, 0
        for value in (np.asarray(mask) > 0).astype(np.uint8).T.reshape(-1):
            if int(value) == current:
                run_length += 1
            else:
                counts.append(run_length)
                run_length, current = 1, int(value)
        return counts + [run_length]

    rng = np.random.default_rng(0)
    masks = [rng.random((7, 5)) > 0.5 for _ in range(20)] + [np.zeros((3, 4), bool), np.ones((3, 4), bool)]
    first_set = np.zeros((4, 4), bool)
    first_set[0, 0] = True
    for mask in masks + [first_set]:
        assert rx.rle_counts(mask) == loop(mask)
        assert sum(rx.rle_counts(mask)) == mask.size


def test_stored_question_gives_replies_by_order():
    question = rx.StoredQuestion(["a", "b"])
    assert question.reply(["a", "b", "none"]) == "a"
    assert question.reply(["none", "b", "a"]) == "b"
    assert question.reply(["a", "b", "none"]) == "a"
    for asked_once, options in ((rx.StoredQuestion(["a"]), ["none", "b", "a"]), (question, ["b", "a", "none"])):
        asked_once.reply(["a", "b", "none"])
        try:
            asked_once.reply(options)
        except rx.MissingReply:
            continue
        raise AssertionError("a reply the run did not store was made up")


def test_run_log_is_parsed(tmp_path):
    path = tmp_path / "run.log"
    path.write_text(LOG + (
        "2026-12-05 10:00:03,000 - INFO     - annotation_pipeline.pipeline.conflict_check - Conflict check | "
        "mover_verify | car box [102, 402, 298, 518] | options ['car', 'suv'] | answer None -> unchanged\n"
    ))
    log = rx.RunLog(path)
    (line,) = log.sign[("unreadable_traffic_sign", (900, 100, 960, 160))]
    assert line["description"] == "A red octagon with the word 'STOP'\nin white."
    assert line["candidates"] == ["stop_sign", "no_entry_sign"] and line["answer"] == "stop_sign"
    assert log.occupant[(STEM, (150.0, 420.0, 180.0, 470.0))] == [["occupant", "occupant"]]
    assert log.conflict[("mover_verify", "car", (102, 402, 298, 518), ("car", "suv"))] == [None]
    assert log.summary["Occupant check"] == [{"asked": 1, "dropped": 1}]


def test_boxes_as_the_export_and_sam_see_them():
    box, area = rx.coco_box([10.26, 5, 30.5, 2000], 100, 50)  # clamped to the frame, rounded to 3 places
    assert box == [10.26, 5.0, 20.24, 45.0] and abs(area - 20.24 * 45.0) < 1e-9
    assert rx.coco_box([5, 5, 5, 9], 100, 50) is None
    assert rx.sam_box([-3, 2, 120, 40], 100, 50) == [0.0, 2.0, 100.0, 40.0]
    assert rx.split_of("aaaaaaaaaaa_10.png") == rx.split_of("aaaaaaaaaaa_990_2.png")  # one video, one split


def test_comparison_counts_every_kind():
    def coco(boxes):
        return {"images": [{"id": 1, "file_name": "f.png", "width": 9, "height": 9}],
                "categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "truck"}],
                "annotations": [{"id": n, "image_id": 1, "category_id": c, "bbox": b, "area": a}
                                for n, (c, b, a) in enumerate(boxes)]}

    stored = coco([(1, [0, 0, 2, 2], 4), (1, [3, 3, 2, 2], 4), (2, [6, 6, 2, 2], 4), (1, [1, 6, 2, 2], 4)])
    replay = coco([(1, [0, 0, 2, 2], 4), (2, [3, 3, 2, 2], 4), (2, [6, 0, 2, 2], 4), (1, [1, 6, 2, 2], 3)])
    summary, differences = rx.compare_exports(stored, replay)
    assert (summary["identical"], summary["class_change"], summary["missing"], summary["extra"]) == (2, 1, 1, 1)
    assert summary["identical_in_every_field"] == 1 and summary["fields_that_differ_on_identical_boxes"] == {"area": 1}
    assert {d["type"] for d in differences} == {"class_change", "missing", "extra"}


# ---------------------------------------------------------------------- the whole replay

def test_replay_applies_every_step_to_the_stored_replies(tmp_path):
    run, replay, coco = baseline(tmp_path)
    assert names_by_box(coco) == {
        (FRAME, xywh(CAR)): "car",                      # grounding box moved onto the detector's box
        (FRAME, xywh(PERSON_ON_BIKE)): "motorcyclist",  # rider rule
        (FRAME, xywh(BIKE)): "motorcycle",
        (FRAME, xywh(SIGN)): "stop sign",               # sign type from the run log
        (FRAME, xywh(WALL)): "pedestrian",              # rejected twice, kept: a confident detector box
        (FRAME, xywh(LAMP)): "streetlight",
        (FRAME, xywh(LIGHT)): "traffic light red",      # lamp-state classifier
        ("plain.png", (10, 10, 100, 70)): "car",        # a frame with detector boxes only
    }  # the occupant is gone
    assert replay.used["conflict_check"] == {"replayed": 9} and replay.used["sign_type"] == {"replayed": 1}
    assert replay.used["occupants"] == {"replayed": 1} and not replay.notes
    by_box = {tuple(int(v) for v in a["bbox"]): a for a in coco["annotations"]}
    car = by_box[xywh(CAR)]
    assert car["area"] == (196 - 4) * (116 - 4) and car["segmentation"]["size"] == [720, 1280]
    assert sum(car["segmentation"]["counts"][1::2]) == car["area"] and car["sam_score"] == 0.9
    assert car["object_id"] == 1 and car["detector_confidence"] == 0.9 and "source" not in car
    assert by_box[xywh(WALL)]["source"] == "yolo26x"
    assert by_box[xywh(SIGN)]["alternative_labels"] == ["unreadable_traffic_sign"]
    assert [i["file_name"] for i in coco["images"]] == [FRAME, "plain.png"] and coco["info"]["replay"]["off"] == []
    v3 = json.loads((tmp_path / "base" / "COCO_FORMAT" / "annotations" / "instances_final_v3.json").read_text())
    assert len(v3["annotations"]) == 8
    steps = {step: dict(counts) for step, counts in replay.trace.counts.items()}
    assert steps["1.rider"] == {"relabelled": 1} and steps["1.occupants"] == {"dropped": 1}
    assert steps["1.fusion"] == {"moved": 1, "added": 4} and "2.conflict_check" not in steps


def test_a_second_replay_is_identical_and_leaves_the_run_alone(tmp_path):
    run, _, coco = baseline(tmp_path)
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in run.rglob("*")}
    _, again = run_replay(run, tmp_path / "again")
    summary, differences = rx.compare_exports(coco, again)
    assert summary["identical_in_every_field"] == summary["stored_boxes"] == 8 and not differences
    assert summary["same_image_records"] and summary["same_categories"]
    assert before == {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in run.rglob("*")}
    try:
        rx.Replay(run, run / "outputs" / "replay", start="inputs")
    except SystemExit:
        return
    raise AssertionError("a replay inside the run folder was accepted")


def test_switching_one_rule_off_changes_only_its_boxes(tmp_path):
    run, base, coco = baseline(tmp_path)
    sizes = {Path(i["file_name"]).stem: (i["width"], i["height"]) for i in coco["images"]}
    expected = {
        "rider": ("class_change", PERSON_ON_BIKE, "rider"),
        "occupants": ("extra", OCCUPANT, "occupants"),
        "detector_keep": ("missing", WALL, "conflict_check"),
    }
    for off, (kind, box, step) in expected.items():
        replay, changed = run_replay(run, tmp_path / off, off=[off])
        summary, differences = rx.compare_exports(coco, changed)
        assert [(d["type"], tuple(d["bbox"])) for d in differences] == [(kind, xywh(box))], off
        assert summary["identical_in_every_field"] == (8 if kind == "extra" else 7)  # every other box is untouched
        rx.explain(differences, replay.trace.events, replay.notes, replay.sizes, replay.off)
        if off == "rider":  # the step that made the difference is found in the baseline's events
            assert (STEM, xywh(box)) in rx.touched(base.trace.events, step, sizes)
            assert differences[0]["stored"] == "motorcyclist" and differences[0]["replay"] == "pedestrian"
        if off == "occupants":  # the run never segmented the box it had dropped
            assert differences[0]["why"] == "masks:no_stored_mask"
            kept = [a for a in changed["annotations"] if tuple(a["bbox"]) == xywh(box)][0]
            assert "segmentation" not in kept and kept["area"] == 30 * 50
        if off == "detector_keep":
            assert differences[0]["why"] == "1.conflict_check:dropped"


def test_a_number_can_be_changed_and_is_put_back(tmp_path):
    run, _, coco = baseline(tmp_path)
    replay, changed = run_replay(run, tmp_path / "strict", numbers={"conflict_check.DETECTOR_KEEP_CONFIDENCE": 0.95})
    assert (FRAME, xywh(WALL)) not in names_by_box(changed) and len(changed["annotations"]) == 7
    assert replay.pipe.get("conflict_check").DETECTOR_KEEP_CONFIDENCE == 0.7
    assert replay.pipe.get("conflict_check")._ask is not rx._stored_ask
    try:  # a default bound when the module is loaded: the change would do nothing
        run_replay(run, tmp_path / "useless", numbers={"deduplication.SAME_OBJECT_IOU": 0.5})
    except SystemExit as stop:
        assert "would do nothing" in str(stop)
    else:
        raise AssertionError("a change without effect was accepted")


def test_missing_replies_are_reported_and_the_stored_decision_is_kept(tmp_path):
    run = make_run(tmp_path)
    record_replies(run, tmp_path, skip=(tuple(CAR),))  # the car was never asked about
    stored = run / "outputs" / "conflict_check" / f"{STEM}.json"
    records = json.loads(stored.read_text())
    wall = [r for r in records if r["bbox"] == [float(v) for v in WALL]][0]
    del wall["replies"]  # the run kept its decision for this box, not the replies
    stored.write_text(json.dumps(records))
    (run / "outputs" / "logs" / "log_test.log").write_text(LOG.split("2026-12-05 10:00:01")[0])  # no occupant reply
    replay, coco = run_replay(run, tmp_path / "gaps")
    names = names_by_box(coco)
    assert names[(FRAME, xywh(CAR))] == "car" and names[(FRAME, xywh(WALL))] == "pedestrian"
    assert names[(FRAME, xywh(OCCUPANT))] == "pedestrian"  # never asked: kept and reported
    notes = {(n["step"], n["what"], tuple(int(v) for v in n["bbox"])) for n in replay.notes}
    assert notes == {
        ("conflict_check", "no_stored_reply", tuple(CAR)),
        ("conflict_check", "stored_decision_kept", tuple(WALL)),
        ("occupants", "no_stored_reply", tuple(OCCUPANT)),
        ("masks", "no_stored_mask", tuple(OCCUPANT)),
    }
    actions = {tuple(int(v) for v in r["bbox"]): r["action"] for r in replay.records[STEM]}
    assert actions[tuple(WALL)] == "kept_detector_box" and actions[tuple(CAR)] == "unchanged"


def test_command_line_writes_the_report(tmp_path):
    run, _, _ = baseline(tmp_path)
    argv = sys.argv
    sys.argv = ["replay_export.py", "--run", str(run), "--out", str(tmp_path / "cli"), "--start", "inputs",
                "--off", "signal_type,light_state,two_wheeler,rider"]
    try:
        rx.main()
    finally:
        sys.argv = argv
    report = json.loads((tmp_path / "cli" / "replay_report.json").read_text())
    comparison = report["comparison"]
    assert [comparison[k] for k in ("identical", "class_change", "missing", "extra")] == [6, 2, 0, 0]
    assert comparison["kinds_of_difference"] == {
        "class_change | relabelled by the run only": 2,  # the rider, and the lamp the classifier read
    }
    assert report["decision_lines"]["Occupant check"] == {"run": 1, "replay": 1, "same": 1}
    assert report["decision_lines"]["Sign type"] == {"run": 1, "replay": 1, "same": 1}
    for name in ("events.jsonl", "notes.json", "differences.json", "replay.log", f"conflict_check/{STEM}.json",
                 "COCO_FORMAT/annotations/instances_final.json", "COCO_FORMAT/annotations/instances_train.json"):
        assert (tmp_path / "cli" / name).exists(), name


def test_grounding_retry_boxes_can_be_left_out(tmp_path):
    run, _, coco = baseline(tmp_path)
    retry = run / "outputs" / "locate_anything" / "retry"
    retry.mkdir(parents=True)
    # The retry found the car (object 1) and the streetlight (object 7); one reply matched no scene object.
    (retry / f"{STEM}_missing_classes_parsed.json").write_text(json.dumps([
        {"object_id": 1, "bbox": [100, 400, 300, 520]}, {"object_id": "7", "bbox": LAMP}, {"object_id": None}]))
    same, again = run_replay(run, tmp_path / "with_retry")
    assert rx.compare_exports(coco, again)[0]["identical_in_every_field"] == 8  # without the option: unchanged
    replay, without = run_replay(run, tmp_path / "without_retry", drop_grounding_retry=True)
    assert replay.counts["annotation"]["grounding_retry_dropped"] == 2
    assert without["info"]["replay"]["drop_grounding_retry"] is True and "drop_grounding_retry" not in \
        again["info"]["replay"]
    names = names_by_box(without)
    assert (FRAME, xywh(LAMP)) not in names  # only the retry had found it, and no detector
    car = [a for a in without["annotations"] if tuple(a["bbox"]) == xywh(CAR)]
    assert len(car) == 1 and car[0]["source"] == "yolo26x"  # the detector's box comes back in the fusion
    assert {k: v for k, v in names.items() if k[1] not in (xywh(LAMP), xywh(CAR))} == {
        k: v for k, v in names_by_box(coco).items() if k[1] not in (xywh(LAMP), xywh(CAR))}


def test_scene_follow_up_boxes_can_be_left_out(tmp_path):
    run, _, coco = baseline(tmp_path)
    cache = run / "outputs" / "scene_cache"
    (cache / "raw").mkdir(parents=True)
    (cache / "parsed").mkdir(parents=True)
    first = [{"object_id": 2, "observed_object": "pedestrian", "description": "man on a bike"},
             {"object_id": 3, "observed_object": "motorcycle", "description": "red motorcycle"},
             {"object_id": 3, "observed_object": "motorcycle", "description": "red motorcycle"}]
    # The first answer was stopped inside its fourth entry; the follow-up added the car and the streetlight.
    (cache / "raw" / f"{STEM}.txt").write_text("```json\n" + json.dumps(first)[:-1] + ', {"observed_object": "ca')
    (cache / "raw" / f"{STEM}_follow_up.txt").write_text(json.dumps([
        {"observed_object": "Car", "description": "white car "}, {"observed_object": "streetlight", "description": ""},
        {"observed_object": "pedestrian", "description": "man on a bike"}]))
    (cache / "parsed" / f"{STEM}.json").write_text(json.dumps(first[:2] + [
        {"object_id": 1, "observed_object": "car", "description": "white car"},
        {"object_id": 7, "observed_object": "streetlight", "description": ""},
        {"object_id": 9, "observed_object": "car", "description": "car, parked", "sweep": True}]))
    replay, without = run_replay(run, tmp_path / "without_follow_up", drop_scene_follow_up=True)
    assert replay.follow_up_objects(run / "random_frames" / FRAME) == {1, 7}
    assert replay.follow_up_objects(run / "random_frames" / "plain.png") == set()  # no follow-up was asked
    assert replay.counts["annotation"]["scene_follow_up_dropped"] == 2
    assert without["info"]["replay"]["drop_scene_follow_up"] is True
    names = names_by_box(without)
    assert (FRAME, xywh(LAMP)) not in names  # only the follow-up's object had it, and no detector
    car = [a for a in without["annotations"] if tuple(a["bbox"]) == xywh(CAR)]
    assert len(car) == 1 and car[0]["source"] == "yolo26x"  # the detector's box comes back in the fusion
    assert {k: v for k, v in names.items() if k[1] not in (xywh(LAMP), xywh(CAR))} == {
        k: v for k, v in names_by_box(coco).items() if k[1] not in (xywh(LAMP), xywh(CAR))}
    _, again = run_replay(run, tmp_path / "with_follow_up")
    assert rx.compare_exports(coco, again)[0]["identical_in_every_field"] == 8  # without the option: unchanged


if __name__ == "__main__":
    failed = 0
    for name, test in sorted(globals().items()):
        if name.startswith("test_") and callable(test):
            with tempfile.TemporaryDirectory() as folder:
                try:
                    test(Path(folder)) if test.__code__.co_argcount else test()
                    print("ok  ", name)
                except Exception:
                    failed += 1
                    traceback.print_exc()
                    print("FAIL", name)
    sys.exit(1 if failed else 0)


def test_a_detector_can_be_left_out(tmp_path):
    run, _, coco = baseline(tmp_path)
    replay, without = run_replay(run, tmp_path / "without_yolo", drop_detectors=["yolo26x"])
    assert without["info"]["replay"]["drop_detectors"] == ["yolo26x"]
    assert not any(a.get("source") == "yolo26x" for a in without["annotations"])
    assert any(a.get("source") == "yolo26x" for a in coco["annotations"])
    _, again = run_replay(run, tmp_path / "with_yolo", drop_detectors=[])
    assert rx.compare_exports(coco, again)[0]["identical_in_every_field"] == 8  # empty list: unchanged


def test_masks_can_be_left_out(tmp_path):
    run, _, coco = baseline(tmp_path)
    replay, without = run_replay(run, tmp_path / "without_masks", off=["masks"])
    assert len(without["annotations"]) >= 1
    assert all(a.get("sam_score") is None for a in without["annotations"])
    assert any(a.get("sam_score") == 0.9 for a in coco["annotations"])
