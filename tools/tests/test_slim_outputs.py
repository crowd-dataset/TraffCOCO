"""Slim run folders: every picture under outputs goes except the masks; every other file stays."""

import json

from tools import slim_outputs


def test_pictures_go_masks_and_records_stay(tmp_path):
    run = tmp_path / "run"
    files = {
        "outputs/FINAL/a.png": b"x" * 10,
        "outputs/conflict_check/crops/a_box1.png": b"x" * 10,
        "outputs/conflict_check/a.json": b"{}",
        "outputs/COCO_FORMAT/images/train/a.jpg": b"x" * 10,
        "outputs/COCO_FORMAT/annotations/instances_final.json": b"{}",
        "outputs/segmentation/masks/a_0.png": b"m",
        "outputs/segmentation/a.json": b"{}",
        "outputs/segmentation/a_segmented.png": b"x" * 10,
        "outputs/surface_segmentation/masks/a.png": b"m",
        "outputs/YOLO_FORMAT/labels/train/a.txt": b"0 0.5 0.5 0.1 0.1",
        "random_frames/a.png": b"frame",
    }
    for name, data in files.items():
        (run / name).parent.mkdir(parents=True, exist_ok=True)
        (run / name).write_bytes(data)
    dry = slim_outputs.prune(run, dry_run=True)
    assert dry["files_dropped"] == 4 and (run / "outputs/FINAL/a.png").exists()
    report = slim_outputs.prune(run)
    assert report["files_dropped"] == 4 and report["bytes_dropped"] == 40
    left = sorted(str(p.relative_to(run)) for p in run.rglob("*") if p.is_file())
    assert left == sorted([k for k in files if not k.endswith(("FINAL/a.png", "crops/a_box1.png", "train/a.jpg",
                                                               "a_segmented.png"))] + ["outputs/slim.json"])
    assert not (run / "outputs/FINAL").exists()
    assert json.loads((run / "outputs/slim.json").read_text())["files_dropped"] == 4
