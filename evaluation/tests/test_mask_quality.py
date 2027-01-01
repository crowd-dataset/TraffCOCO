"""Tests of evaluation/vistas/mask_quality.py: the mask format, the resize to frame size, and one scored image."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vistas"))
import mask_quality as mq  # noqa: E402
from groups import vistas_group  # noqa: E402


def export_rle(mask: np.ndarray) -> dict:
    """The run-length code as the pipeline's export writes it (the loop of _coco_uncompressed_rle in main.py)."""
    flat = (np.asarray(mask) > 0).astype(np.uint8).T.reshape(-1)
    counts, current, run = [], 0, 0
    for value in flat:
        if int(value) == current:
            run += 1
        else:
            counts.append(run)
            run, current = 1, int(value)
    counts.append(run)
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def by_area(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The frame-size mask, pixel by pixel: set when at least half of the area the pixel covers is set."""
    (sh, sw), (dh, dw) = mask.shape, size
    out = np.zeros(size, dtype=bool)
    for y in range(dh):
        for x in range(dw):
            covered = 0
            for r in range(y * sh // dh, -(-(y + 1) * sh // dh)):
                for c in range(x * sw // dw, -(-(x + 1) * sw // dw)):
                    rows = min((y + 1) * sh, (r + 1) * dh) - max(y * sh, r * dh)
                    cols = min((x + 1) * sw, (c + 1) * dw) - max(x * sw, c * dw)
                    covered += rows * cols * int(mask[r, c])
            out[y, x] = 2 * covered >= sh * sw
    return out


def test_masks_are_read_as_the_export_writes_them():
    rng = np.random.default_rng(0)
    masks = [rng.random((7, 5)) < share for share in (0.0, 0.3, 0.7, 1.0)]
    masks.append(np.array([[0, 1, 1], [1, 0, 1]], dtype=bool))
    for mask in masks:
        rle = export_rle(mask)
        assert mq.encode_rle(mask) == rle
        assert np.array_equal(mq.decode_rle(rle), mask)
    assert export_rle(masks[-1])["counts"] == [1, 2, 1, 2]  # down the columns: 0 | 1 1 | 0 | 1 1
    with pytest.raises(ValueError):
        mq.decode_rle({"size": [2, 3], "counts": [1, 2, 1]})


def test_shrink_sets_a_pixel_when_half_of_its_area_is_set():
    rng = np.random.default_rng(1)
    for src, dst in (((37, 53), (17, 31)), ((40, 64), (20, 32)), ((45, 40), (26, 23)), ((21, 34), (10, 16))):
        mask = rng.random(src) < 0.5
        got, top, left = mq.shrink(mask, dst)
        assert (top, left) == (0, 0)
        assert np.array_equal(got, by_area(mask, dst))
    assert np.array_equal(mq.shrink(mask, mask.shape)[0], mask)  # at the same size nothing changes
    halves = np.array([[1, 1, 0, 0], [0, 0, 1, 0]], dtype=bool)  # 2 of 4 pixels set, then 1 of 4
    assert mq.shrink(halves, (1, 2))[0].tolist() == [[True, False]]


def test_shrink_of_a_part_is_that_part_of_the_whole():
    rng = np.random.default_rng(2)
    for src, dst in (((204, 272), (120, 160)), ((63, 84), (30, 40)), ((50, 70), (50, 70))):
        for _ in range(20):
            top, left = (int(rng.integers(0, n - 1)) for n in src)
            bottom, right = (int(rng.integers(lo + 1, n + 1)) for lo, n in zip((top, left), src))
            mask = np.zeros(src, dtype=bool)
            mask[top:bottom, left:right] = rng.random((bottom - top, right - left)) < 0.7
            mask[top, left] = mask[bottom - 1, right - 1] = True
            part, y, x = mq.shrink(mask, dst, (top, bottom, left, right))
            whole = mq.shrink(mask, dst)[0]
            assert np.array_equal(whole[y:y + part.shape[0], x:x + part.shape[1]], part)
            assert whole.sum() == part.sum()  # nothing is set outside the part


def test_overlap_counts_mask_and_box():
    human = np.ones((4, 10), dtype=bool)  # frame rows 2..5, columns 20..29
    exported = np.zeros((10, 40), dtype=bool)
    exported[2:6, 25:35] = True
    iou, area_pred, area_human, inside = mq.overlap(mq.encode_rle(exported), human, 2, 20, [22, 0, 40, 10])
    assert (area_pred, area_human) == (40, 40)
    assert iou == pytest.approx(20 / 60)
    assert inside == pytest.approx(0.8)  # columns 22..29 of 20..29 lie in the box
    assert mq.overlap(None, human, 2, 20, [22, 0, 40, 10])[:2] == (0.0, 0)


@pytest.fixture
def case(tmp_path):
    """One Vistas image of 3,840 x 20 px (resized to 1,920 x 10) with a car, a person and a lamp head."""
    labels = ["nature--sky", "object--vehicle--car", "human--person--individual", "object--street-light"]
    ins = np.zeros((20, 3840), dtype=np.uint16)
    ins[4:12, 1000:1400] = 1 * 256 + 1
    ins[0:16, 2000:2100] = 2 * 256 + 3
    ins[0:4, 3000:3040] = 3 * 256
    root = tmp_path / "vistas"
    (root / "validation" / "v2.0" / "instances").mkdir(parents=True)
    Image.fromarray(ins).save(root / "validation" / "v2.0" / "instances" / "img.png")
    (root / "config_v2.0.json").write_text(json.dumps({"labels": [{"name": n} for n in labels]}))

    s, boxes = min(1.0, 1920 / ins.shape[1]), []  # the lines of evaluation/vistas/prepare.py
    for v in np.unique(ins):
        name = labels[v // 256]
        if vistas_group(name) is None:
            continue
        ys, xs = np.nonzero(ins == v)
        boxes.append(dict(group=vistas_group(name), name=name,
                          bbox=[xs.min() * s, ys.min() * s, (xs.max() + 1) * s, (ys.max() + 1) * s]))
    gt = {"img": dict(width=1920, height=10, boxes=boxes)}
    (tmp_path / "gt.json").write_text(json.dumps(gt, default=float))

    def mask(top, bottom, left, right):
        m = np.zeros((10, 1920), dtype=bool)
        m[top:bottom, left:right] = True
        return export_rle(m)

    classes = ["car", "pedestrian", "streetlight"]
    annotations = [
        # the car's box, but only the left half of the car in the mask; added by a detector
        dict(category_id=1, bbox=[500, 2, 200, 4], segmentation=mask(2, 6, 500, 600), object_id="det_img_0",
             source="yolo26x", detector_confidence=0.9),
        # the person exactly, in a box that is 10 px too wide; grounding alone
        dict(category_id=2, bbox=[1000, 0, 60, 8], segmentation=mask(0, 8, 1000, 1050), object_id="obj_1"),
        # a whole lamp post around the labelled lamp head
        dict(category_id=3, bbox=[1495, 0, 30, 10], segmentation=mask(0, 10, 1505, 1515), object_id="obj_2"),
        # a car that is not there, without a mask
        dict(category_id=1, bbox=[100, 0, 80, 8], object_id="obj_3", detector_confidence=0.5),
    ]
    export = {"images": [{"id": 1, "file_name": "img.png", "width": 1920, "height": 10}],
              "categories": [{"id": k + 1, "name": c} for k, c in enumerate(classes)],
              "annotations": [dict(a, id=k + 1, image_id=1) for k, a in enumerate(annotations)]}
    run = tmp_path / "run" / "outputs" / "COCO_FORMAT" / "annotations"
    run.mkdir(parents=True)
    (run / "instances_final.json").write_text(json.dumps(export))
    (tmp_path / "ontology.json").write_text(json.dumps({"classes": [{"class_name": c} for c in classes]}))
    return tmp_path, [str(tmp_path / "gt.json"), str(root), str(tmp_path / "ontology.json")]


def test_one_image_is_scored(case):
    tmp, inputs = case
    out, pairs = tmp / "out.json", tmp / "pairs.csv"
    code = mq.main(inputs + [str(tmp / "run"), "--min-side", "0", "6", "--workers", "1", "--n", "50",
                             "--json", str(out), "--pairs", str(pairs)])
    assert code == 0
    sizes = json.loads(out.read_text())["sizes"]
    assert sizes["0"]["scorer"] == {"tp": 3, "fp": 1, "fn": 0} and sizes["0"]["pairs"] == 3
    everything = sizes["0"]["all"]  # the car and the person; the streetlight has its own line
    assert everything["pairs"] == 2
    assert everything["mask_iou_mean"] == pytest.approx(0.75)
    assert everything["share_mask_iou_ge_0.5"] == 1.0 and everything["share_mask_iou_ge_0.75"] == 0.5
    assert everything["box_iou_mean"] == pytest.approx((1 + 400 / 480) / 2)
    assert sizes["0"]["groups"]["car"]["mask_iou_mean"] == pytest.approx(0.5)
    assert sizes["0"]["groups"]["person"]["mask_iou_mean"] == pytest.approx(1.0)
    assert sizes["0"]["streetlight"]["mask_iou_mean"] == pytest.approx(20 / 120)
    assert set(sizes["0"]["sources"]) == {"detector: yolo26x", "grounding"}
    assert sizes["6"]["scorer"] == {"tp": 1, "fp": 1, "fn": 0}  # only the person is 6 px or more
    assert list(sizes["6"]["groups"]) == ["person"]
    with open(pairs, newline="") as file:
        rows = list(csv.DictReader(file))
    assert [(r["group"], r["value"], r["gt_index"]) for r in rows] == [
        ("car", "257", "0"), ("person", "515", "1"), ("streetlight", "768", "2")]


def test_a_human_mask_against_itself_scores_one(case):
    tmp, inputs = case
    assert mq.main(inputs + [str(tmp / "run"), "--workers", "1", "--self-check"]) == 0


def test_group_files_and_the_same_objects(case):
    tmp, inputs = case
    human = np.zeros((10, 1920), dtype=bool)
    human[0:8, 1000:1050] = True
    boxes = {"img": [
        {"group": "car", "bbox": [500, 2, 700, 6], "segmentation": None, "score": 0.9},
        {"group": "person", "bbox": [1000, 0, 1050, 8], "segmentation": export_rle(human), "score": 0.4},
        {"group": "person", "bbox": [1200, 0, 1250, 8], "segmentation": export_rle(human), "score": 0.1},
    ]}
    (tmp / "boxes.json").write_text(json.dumps(boxes))
    (tmp / "objects.csv").write_text("frame,gt_index\nimg,1\n")
    out = tmp / "out.json"
    args = ["--min-side", "0", "--workers", "1", "--n", "20", "--json", str(out)]
    assert mq.main(inputs + [f"{tmp / 'boxes.json'}@0.3"] + args) == 0
    size = json.loads(out.read_text())["sizes"]["0"]
    assert size["scorer"] == {"tp": 2, "fp": 0, "fn": 1}  # the low-scored box is dropped, the lamp head is missed
    assert size["pairs_without_exported_mask"] == 1 and size["all"]["mask_iou_mean"] == pytest.approx(0.5)
    assert mq.main(inputs + [f"{tmp / 'boxes.json'}@0.3", "--objects", str(tmp / "objects.csv")] + args) == 0
    size = json.loads(out.read_text())["sizes"]["0"]
    assert size["pairs"] == 1 and size["all"]["mask_iou_mean"] == pytest.approx(1.0)


def test_a_box_that_is_not_its_instance_stops_the_run(case):
    tmp, inputs = case
    gt = json.loads(Path(inputs[0]).read_text())
    gt["img"]["boxes"][0]["bbox"][0] += 1
    Path(inputs[0]).write_text(json.dumps(gt))
    with pytest.raises(ValueError):
        mq.main(inputs + [str(tmp / "run"), "--min-side", "0", "--workers", "1"])
