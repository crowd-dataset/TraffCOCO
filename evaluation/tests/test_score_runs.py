"""Scoring of finished runs: the completeness checks stop before scoring, and the scores and intervals are those
of compare_group_files.py on the same boxes."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_group_files  # noqa: E402
import score_runs  # noqa: E402


def make_run(root: Path, name: str, frames: list[str], cfg: dict, exit_line: str = "EXIT 0") -> Path:
    run = root / name
    ann = run / "outputs" / "COCO_FORMAT" / "annotations"
    ann.mkdir(parents=True)
    (run / "outputs" / "detector_proposals").mkdir()
    (run / "config").write_text(json.dumps(cfg))
    (run / "run.log").write_text("starting\n" + exit_line + "\n")
    images, anns = [], []
    for i, fr in enumerate(frames):
        images.append({"id": i, "file_name": fr + ".jpg"})
        anns.append({"id": i, "image_id": i, "category_id": 1, "bbox": [0, 0, 50, 50]})
        anns.append({"id": 100 + i, "image_id": i, "category_id": 1, "bbox": [300, 0, 40, 40]})
        (run / "outputs" / "detector_proposals" / f"{fr}.json").write_text(json.dumps(
            {"proposals": [{"group": "car", "bbox": [0, 0, 50, 50], "detector_confidence": 0.9}]}))
    coco = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "car"}]}
    (ann / "instances_final.json").write_text(json.dumps(coco))
    return run


def setup(tmp_path):
    frames = [f"f{i}" for i in range(6)]
    gt = {fr: {"boxes": [{"group": "car", "bbox": [0, 0, 50, 50]}, {"group": "person", "bbox": [100, 0, 140, 80]}]}
          for fr in frames}
    (tmp_path / "gt.json").write_text(json.dumps(gt))
    (tmp_path / "frames.txt").write_text("\n".join(frames))
    ont = tmp_path / "ont.json"
    ont.write_text(json.dumps({"classes": [{"class_name": "car", "super_category": "vehicle"}]}))
    other = {fr: [{"group": "car", "bbox": [0, 0, 50, 50], "score": 0.8},
                  {"group": "person", "bbox": [400, 0, 440, 80] if i % 2 else [100, 0, 140, 80],
                   "score": 0.2 if i % 2 else 0.7}]
             for i, fr in enumerate(frames)}
    (tmp_path / "other.json").write_text(json.dumps(other))
    return frames, ont


def test_incomplete_runs_stop_before_scoring(tmp_path):
    frames, ont = setup(tmp_path)
    cfg = {"grounding_backend": "grounding_dino", "detector_proposals": {"detectors": ["trained"]}}
    make_run(tmp_path, "a", frames[:3], cfg)
    make_run(tmp_path, "b", frames[2:5], dict(cfg, grounding_backend="locate_anything"), exit_line="EXIT 1")
    out = tmp_path / "out.json"
    rc = score_runs.main(["--gt", str(tmp_path / "gt.json"), "--frames", str(tmp_path / "frames.txt"),
                          "--runs", str(tmp_path / "a"), str(tmp_path / "b"), "--ontology", str(ont),
                          "--expect", 'grounding_backend="grounding_dino"', "--out", str(out)])
    text = Path(str(out) + ".incomplete.txt").read_text()
    assert rc == 3 and not out.exists()
    assert "EXIT 0" in text and "grounding_backend" in text


def test_scores_match_compare_group_files(tmp_path):
    frames, ont = setup(tmp_path)
    cfg = {"grounding_backend": "grounding_dino", "detector_proposals": {"detectors": ["trained"], "protect": None}}
    make_run(tmp_path, "a", frames[:3], cfg)
    make_run(tmp_path, "b", frames[3:], cfg)
    (tmp_path / "out2.txt").write_text("f0\nf1\n")
    out = tmp_path / "out.json"
    rc = score_runs.main(["--gt", str(tmp_path / "gt.json"), "--frames", str(tmp_path / "frames.txt"),
                          "--runs", str(tmp_path / "a"), str(tmp_path / "b"), "--ontology", str(ont),
                          "--expect", 'detector_proposals.detectors=["trained"]', "--expect-off",
                          "detector_proposals.protect", "--compare", f"other={tmp_path / 'other.json'}@best",
                          "--leave-out", str(tmp_path / "out2.txt"), "--without-group", "person",
                          "--min-side", "24", "--n", "200", "--out", str(out)])
    assert rc == 0
    res = json.loads(out.read_text())
    assert res["thresholds"]["other"]["24"] == 0.25
    side = res["sides"]["24"]["sets"]["all frames"]["variants"]
    labels = side["all groups"]["files"]["labels"]
    assert labels["TP_FP_FN"] == [6, 6, 6]
    assert side["without person"]["files"]["labels"]["TP_FP_FN"] == [6, 6, 0]
    assert side["all groups"]["files"]["detector_alone"]["TP_FP_FN"] == [6, 0, 6]
    # the same numbers from compare_group_files on the same boxes
    groups = tmp_path / "labels.json"
    groups.write_text(json.dumps({fr: [{"group": "car", "bbox": [0, 0, 50, 50]}, {"group": "car",
                                  "bbox": [300, 0, 340, 40]}] for fr in frames}))
    kept = {fr: [b for b in v if b["score"] >= 0.25] for fr, v in json.loads((tmp_path / "other.json").read_text())
            .items()}
    (tmp_path / "other07.json").write_text(json.dumps(kept))
    ref = tmp_path / "ref.json"
    compare_group_files.main(["--gt", str(tmp_path / "gt.json"), "--frames", str(tmp_path / "frames.txt"),
                              "--pred", f"labels={groups}", "--pred", f"other={tmp_path / 'other07.json'}",
                              "--pair", "labels:other", "--min-side", "24", "--n", "200", "--out", str(ref)])
    r = json.loads(ref.read_text())["sides"]["24"]
    assert r["pairs"]["labels:other"]["all"] == side["all groups"]["pairs"]["labels:other"]["all"]
    assert r["files"]["other"]["F1"] == side["all groups"]["files"]["other"]["F1"]
    assert r["pairs"]["labels:other"]["groups"] == side["all groups"]["pairs"]["labels:other"]["groups"]
    rest = res["sides"]["24"]["sets"]["without the 2 left-out frames"]
    assert rest["frames"] == 4 and rest["variants"]["all groups"]["files"]["labels"]["TP_FP_FN"] == [4, 4, 4]


def test_cluster_draws_are_those_of_bootstrap_ci():
    import random
    import bootstrap_ci
    frames = [f"img__d{k % 4}__{k}" for k in range(20)]
    rng = random.Random(3)
    ra = [(rng.randrange(5), rng.randrange(3), rng.randrange(3)) for _ in frames]
    rb = [(rng.randrange(5), rng.randrange(3), rng.randrange(3)) for _ in frames]
    units, draws = score_runs.cluster_draws(frames, "__(.+)__", 300, 0)
    got = score_runs.paired(ra, rb, draws, units)
    # the same interval the way bootstrap_ci.py computes it, from its own resamples of frame names
    row = dict(zip(frames, zip(ra, rb)))
    diffs = sorted(bootstrap_ci.f1([row[f][0] for f in s]) - bootstrap_ci.f1([row[f][1] for f in s])
                   for s in bootstrap_ci.resamples(frames, 300, 0, "__(.+)__"))
    assert len(units) == 4
    assert abs(got[1] - diffs[int(0.025 * 300)]) < 1e-12 and abs(got[2] - diffs[int(0.975 * 300) - 1]) < 1e-12
    assert got[0] == score_runs.paired(ra, rb, score_runs.resamples(20, 10, 0))[0]


def test_save_groups_writes_the_runs_files(tmp_path):
    frames, ont = setup(tmp_path)
    cfg = {"detector_proposals": {"detectors": ["trained"]}}
    make_run(tmp_path, "a", frames, cfg)
    out = tmp_path / "out.json"
    rc = score_runs.main(["--gt", str(tmp_path / "gt.json"), "--frames", str(tmp_path / "frames.txt"),
                          "--runs", str(tmp_path / "a"), "--ontology", str(ont), "--check-only",
                          "--save-groups", str(tmp_path / "g"), "--out", str(out)])
    labels = json.loads((tmp_path / "g" / "labels.json").read_text())
    det = json.loads((tmp_path / "g" / "detector_alone.json").read_text())
    assert rc == 0 and sorted(labels) == sorted(frames) and len(labels["f0"]) == 2
    assert det["f0"][0]["cls"] == "car" and det["f0"][0]["score"] == 0.9


def test_precision_and_recall_intervals_use_the_draws_of_f1():
    ra = [(3, 1, 1), (2, 2, 0), (1, 0, 3), (4, 1, 1)]
    rb = [(2, 1, 2), (2, 0, 0), (1, 1, 3), (3, 3, 2)]
    draws = score_runs.resamples(len(ra), 300, 0)
    f1 = score_runs.paired(ra, rb, draws)
    assert score_runs.paired(ra, rb, draws, which=2) == f1
    for which in (0, 1):
        point, lo, hi = score_runs.paired(ra, rb, draws, which=which)
        ta, tb = score_runs.summed(ra), score_runs.summed(rb)
        assert point == score_runs.f(*ta)[which] - score_runs.f(*tb)[which]
        ds = sorted(score_runs.f(*score_runs.summed([ra[i] for i in d]))[which]
                    - score_runs.f(*score_runs.summed([rb[i] for i in d]))[which] for d in draws)
        assert [lo, hi] == [ds[int(0.025 * 300)], ds[int(0.975 * 300) - 1]]
    units = [[0, 1], [2, 3]]
    _, cd = score_runs.cluster_draws(["a__x__1", "a__x__2", "a__y__1", "a__y__2"], "__(.+)__", 50, 0)
    assert score_runs.paired(ra, rb, cd, units, 0)[0] == score_runs.paired(ra, rb, draws, which=0)[0]
