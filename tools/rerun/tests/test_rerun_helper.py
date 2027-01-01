"""tools/rerun/rerun_helper.py: config patches, frame links, the completeness check, merged group files.

Run with ``python3 -m unittest discover -s tools/rerun/tests`` (no pytest needed) or with pytest.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rerun_fakes as fakes  # noqa: E402
import rerun_helper  # noqa: E402


def call(*args) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = rerun_helper.main([str(a) for a in args])
    return code, out.getvalue()


class Patch(unittest.TestCase):
    def test_merge_key_by_key(self):
        config = {"a": 1, "keep": [1, 2],
                  "detector_proposals": {"enabled": True, "yolo_weights": "/w.pt", "yolo_classes": {"car": 0.4}}}
        changes = rerun_helper.merge_patch(config, {"detector_proposals": {"enabled": False, "extra_groups": True},
                                                    "a": 1, "new": {"x": 1}})
        self.assertEqual(config, {"a": 1, "keep": [1, 2], "new": {"x": 1},
                                  "detector_proposals": {"enabled": False, "yolo_weights": "/w.pt",
                                                         "yolo_classes": {"car": 0.4}, "extra_groups": True}})
        self.assertEqual(changes, ["detector_proposals.enabled: true -> false",
                                   "detector_proposals.extra_groups: (absent) -> true", 'new: (absent) -> {"x": 1}'])

    def test_null_removes_and_other_values_replace(self):
        config = {"detector_proposals": {"yolo_classes": {"car": 0.4}}, "num_images": 100, "flag": 1}
        changes = rerun_helper.merge_patch(config, {"detector_proposals": {"yolo_classes": None}, "num_images": [1],
                                                    "flag": True, "gone": None})
        self.assertEqual(config, {"detector_proposals": {}, "num_images": [1], "flag": True})
        self.assertEqual(len(changes), 3)  # removing a key that is not there is no change

    def test_file_is_rewritten_only_on_a_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config"
            path.write_text('{"num_images":   100, "city": "München"}')
            self.assertEqual(call("patch", path, '{"num_images": 100}'), (0, "config: no change\n"))
            self.assertEqual(path.read_text(), '{"num_images":   100, "city": "München"}')
            patch_file = Path(tmp) / "p.json"
            patch_file.write_text('{"num_images": 0}')
            code, out = call("patch", path, f"@{patch_file}", '{"save_visualizations": false}')
            self.assertEqual(code, 0)
            self.assertEqual(out, "config: num_images: 100 -> 0\nconfig: save_visualizations: (absent) -> false\n")
            self.assertEqual(json.loads(path.read_text()), {"num_images": 0, "city": "München",
                                                            "save_visualizations": False})
            self.assertIn("München", path.read_text())

    def test_a_patch_that_is_not_an_object_stops(self):
        for bad in ("not json", "[1, 2]", '"text"'):
            with self.assertRaises(SystemExit):
                call("patch", "--try", bad)
        self.assertEqual(call("patch", "--try", '{"a": 1}', '{"b": {"c": null}}')[0], 0)


class Frames(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.first, self.second, self.dest = self.root / "first", self.root / "second", self.root / "run/random_frames"
        for name in ("--BJs76vloEa.png", "b.jpg", "notes.txt", ".hidden.png"):
            fakes.write(self.first / name, name)
        for name in ("b.png", "c.PNG"):
            fakes.write(self.second / name, "second " + name)
        os.symlink(self.first / "b.jpg", self.second / "linked.jpg")
        os.symlink(self.root / "nowhere.jpg", self.second / "broken.jpg")

    def tearDown(self):
        self.tmp.cleanup()

    def names(self) -> list[str]:
        return sorted(p.name for p in self.dest.iterdir())

    def test_links_images_of_all_folders_first_folder_wins(self):
        code, out = call("frames", self.dest, "--from", self.first, "--from", self.second)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.names(), ["--BJs76vloEa.png", "b.jpg", "c.PNG", "linked.jpg"])
        self.assertIn("1 broken links", out)
        self.assertEqual((self.dest / "b.jpg").read_text(), "b.jpg")
        self.assertEqual((self.dest / "b.jpg").stat().st_ino, (self.first / "b.jpg").stat().st_ino)  # a hard link
        self.assertTrue((self.dest / "linked.jpg").exists())
        self.assertIn("frames: 4 in", out)

    def test_list_saved_work_and_limit(self):
        listed = fakes.write(self.root / "list.txt", "b.jpg\n--BJs76vloEa\n\nnot_there\nc\n")
        cache = self.root / "pipeline_cache"
        for stem in ("--BJs76vloEa", "c", "lost"):
            fakes.write(cache / f"{stem}.json", "{}")
        code, out = call("frames", self.dest, "--from", self.first, "--from", self.second, "--list", listed)
        self.assertEqual((code, self.names()), (0, ["--BJs76vloEa.png", "b.jpg", "c.PNG"]))
        for name in self.names():
            (self.dest / name).unlink()
        code, out = call("frames", self.dest, "--from", self.first, "--from", self.second, "--cached", cache)
        self.assertEqual((code, self.names()), (0, ["--BJs76vloEa.png", "c.PNG"]))
        self.assertIn("no image for 1 frames with saved work, for example lost", out)
        for name in self.names():
            (self.dest / name).unlink()
        code, out = call("frames", self.dest, "--from", self.first, "--from", self.second, "--limit", 1)
        self.assertEqual((code, self.names()), (0, ["--BJs76vloEa.png"]))

    def test_nothing_selected_is_an_error_and_existing_files_are_kept(self):
        empty_list = fakes.write(self.root / "list.txt", "zzz\n")
        code, out = call("frames", self.dest, "--from", self.first, "--list", empty_list)
        self.assertEqual(code, 1)
        fakes.write(self.dest / "b.jpg", "already here")
        code, out = call("frames", self.dest, "--from", self.first)
        self.assertEqual(code, 0)
        self.assertEqual((self.dest / "b.jpg").read_text(), "already here")
        self.assertEqual((self.first / "b.jpg").read_text(), "b.jpg")
        self.assertIn("1 kept", out)


class Check(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.env = fakes.make_env(self.root)
        self.run = fakes.make_template(self.root, self.env)

    def tearDown(self):
        self.tmp.cleanup()

    def problems(self) -> list[str]:
        return rerun_helper.check_run(self.run)[1]

    def set_config(self, **changes):
        config = json.loads((self.run / "config").read_text())
        rerun_helper.merge_patch(config, changes)
        (self.run / "config").write_text(json.dumps(config))

    def test_a_finished_folder_is_complete(self):
        code, out = call("check", self.run)
        self.assertEqual(code, 0, out)
        for text in ("classifier checkpoints: light_state.pt, signal_type.pt", "3 frames", "  complete",
                     "scene VLM backend vllm at http://127.0.0.1:8011/v1", "starts from the beginning",
                     "last run ended with EXIT 0", "not made by setup.sh"):
            self.assertIn(text, out)

    def test_missing_checkpoint_is_a_problem_unless_its_step_is_off(self):
        (self.run / fakes.MODELS / "signal_type/signal_type.pt").unlink()
        self.assertEqual(len(self.problems()), 1)
        self.assertIn("signal_type step would be skipped silently", self.problems()[0])
        self.assertEqual(call("check", self.run)[0], 1)
        self.set_config(run_signal_type=False)
        self.assertEqual(self.problems(), [])

    def test_a_newer_code_version_asks_for_its_own_checkpoints(self):
        fakes.write(self.run / fakes.MODELS / "two_wheeler/two_wheeler_classifier.py", "")
        self.assertIn("two_wheeler/two_wheeler.pt is missing", self.problems()[0])

    def test_sam2_files_and_detector_weights(self):
        (self.run / fakes.MODELS / "segmentation/sam2_repo").unlink()
        (self.run / fakes.MODELS / "segmentation/sam2.1_hiera_large.pt").unlink()
        found = self.problems()
        self.assertEqual(len(found), 2)
        self.assertIn("sam2_repo is missing", found[0])
        self.set_config(run_segmentation=False, detector_proposals={"yolo_weights": "yolo26x.pt"})
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("bare name makes Ultralytics download", found[0])
        self.set_config(detector_proposals={"enabled": False})
        self.assertEqual(self.problems(), [])

    def test_trained_detector_weights_inside_the_run(self):
        self.set_config(run_segmentation=False, detector_proposals={
            "enabled": True, "detectors": ["trained"], "yolo_weights": "yolo26x.pt",
            "trained_weights": "annotation_pipeline/models/detector/w.pt"})
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("trained_weights", found[0])
        fakes.write(self.run / "annotation_pipeline/models/detector/w.pt", "weights")
        self.assertEqual(self.problems(), [])

    def test_environment_links(self):
        (self.run / ".venv").unlink()
        os.symlink(self.root / "gone", self.run / ".venv")
        self.assertEqual(self.problems(), [".venv/bin/python is missing (.venv is a broken link)"])

    def test_frames_and_num_images(self):
        self.set_config(num_images=2)
        self.assertIn("num_images is 2 but there are 3 frames", self.problems()[0])
        self.set_config(num_images=0)
        self.assertEqual(self.problems(), [])
        for frame in (self.run / "random_frames").iterdir():
            frame.unlink()
        self.assertIn("nothing to label", self.problems()[0])
        self.set_config(download_random_frames=True)
        self.assertEqual(self.problems(), [])

    def test_a_run_from_the_annotation_stage_needs_saved_work(self):
        marker = "made_by=tools/rerun/setup.sh\nstart_stage=\nstart_stage=annotation\n"
        (self.run / rerun_helper.MARKER).write_text(marker)
        facts, problems = rerun_helper.check_run(self.run)
        self.assertEqual(problems, [])
        self.assertIn("saved work for 2 of 3 frames", facts)
        # a frame whose saved grounding is empty fails in the annotation stage: expected, but said beforehand
        (self.run / "outputs/locate_anything/parsed/a.json").write_text("[]")
        facts, problems = rerun_helper.check_run(self.run)
        self.assertEqual(problems, [])
        self.assertIn("saved work for 2 of 3 frames; the saved grounding of 1 is empty: they will log "
                      "'Annotation failed'", facts)
        for stem in ("a", "b"):
            (self.run / "outputs/pipeline_cache" / f"{stem}.json").unlink()
        self.assertEqual(self.problems(), ["none of the frames has saved work in outputs/pipeline_cache"])
        (self.run / "outputs/pipeline_cache").rmdir()
        self.assertIn("outputs/pipeline_cache is missing", self.problems()[0])


class Merge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        car, signal = {"group": "car", "bbox": [0, 0, 50, 50]}, {"group": "ped_bike_signal", "bbox": [60, 0, 80, 40]}
        fakes.write(self.root / "gt.json", json.dumps({f: {"boxes": []} for f in ("f1", "f2", "f3", "f4")}))
        fakes.write(self.root / "one.json", json.dumps({"f1": [car, signal], "f2": [car]}))
        fakes.write(self.root / "two.json", json.dumps({"f3": [], "f9": [car]}))
        fakes.write(self.root / "ref.json", json.dumps({"f1": [signal], "f3": [car], "f4": [car], "f9": []}))

    def tearDown(self):
        self.tmp.cleanup()

    def load(self, name: str):
        return json.loads((self.root / name).read_text())

    def test_same_frames_for_run_and_reference(self):
        args = ["merge", "--gt", self.root / "gt.json", "--prefix", self.root / "idd", self.root / "one.json",
                self.root / "two.json"]
        code, out = call(*args, "--ref", self.root / "ref.json", "--signals-as-lights")
        self.assertEqual(code, 0, out)
        self.assertEqual(out, "idd: 2 frames scored (this run has 4, the reference 4, the ground truth 4)\n")
        self.assertEqual((self.root / "idd_frames.txt").read_text(), "f1\nf3\n")
        self.assertEqual([b["group"] for b in self.load("idd_run.json")["f1"]], ["car", "traffic_light"])
        self.assertEqual(self.load("idd_ref.json"), {"f1": [{"group": "traffic_light", "bbox": [60, 0, 80, 40]}],
                                                     "f3": [{"group": "car", "bbox": [0, 0, 50, 50]}]})
        # alone, and cut to a list of frames
        fakes.write(self.root / "only.txt", "f2\nf3\nf7\n")
        code, out = call(*args[:3], "--prefix", self.root / "alone", *args[5:], "--frames", self.root / "only.txt")
        self.assertEqual(sorted(self.load("alone_run.json")), ["f2", "f3"])
        self.assertFalse((self.root / "alone_ref.json").exists())
        self.assertEqual(self.load("alone_run.json")["f2"], [{"group": "car", "bbox": [0, 0, 50, 50]}])

    def test_no_common_frame_is_an_error(self):
        fakes.write(self.root / "other.json", json.dumps({"x": []}))
        code, out = call("merge", "--gt", self.root / "gt.json", "--prefix", self.root / "p", self.root / "other.json")
        self.assertEqual(code, 1)


class Verdict(unittest.TestCase):
    TEXT = ("100 images, 2000 resamples, min side 24.0\ngroups/a_ref.json: F1 0.696 [0.681, 0.712]\n"
            "groups/a_run.json: F1 0.701 [0.686, 0.716]  first minus this {} [{}, {}], first ahead in 9.8%\n")

    def test_rule(self):
        cases = [(("-0.005", "-0.012", "+0.003"), True), (("+0.010", "-0.001", "+0.020"), True),
                 (("+0.011", "-0.001", "+0.020"), False), (("-0.005", "-0.012", "-0.001"), False),
                 (("+0.004", "+0.001", "+0.008"), False), (("+0.000", "+0.000", "+0.000"), True)]
        for numbers, same in cases:
            verdicts = rerun_helper.same_as_first(self.TEXT.format(*numbers), 0.01)
            self.assertEqual([v[0] for v in verdicts], [same], numbers)
        self.assertEqual(rerun_helper.same_as_first("groups/a_run.json: F1 0.701 [0.686, 0.716]\n", 0.01), [])


if __name__ == "__main__":
    unittest.main()


def test_fill_adds_missing_keys_from_the_default_and_keeps_the_rest(tmp_path, capsys):
    config, default = tmp_path / "config", tmp_path / "default.config"
    config.write_text(json.dumps({"a": 1, "run_light_state": False}))
    default.write_text(json.dumps({"a": 9, "run_light_state": True, "run_two_wheeler": True, "x": {"y": 2}}))
    assert rerun_helper.main(["fill", str(config), str(default)]) == 0
    got = json.loads(config.read_text())
    assert got == {"a": 1, "run_light_state": False, "run_two_wheeler": True, "x": {"y": 2}}
    assert "run_two_wheeler" in capsys.readouterr().out
    assert rerun_helper.main(["fill", str(config), str(default)]) == 0
    assert json.loads(config.read_text()) == got
