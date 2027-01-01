"""evaluation/bootstrap_ci.py --cluster-regex: frames of one drive or video are resampled together.

Run with ``python3 -m unittest discover -s tools/rerun/tests`` (no pytest needed) or with pytest.
"""

import contextlib
import io
import json
import random
import re
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "evaluation"))
import bootstrap_ci  # noqa: E402

DRIVE = "__(.+)__"  # IDD: camera__drive__frame
FRAMES = sorted(f"cam__drive{d}__{i:04d}" for d in "ABCD" for i in range(5))
LINE = re.compile(r"F1 (\d\.\d+) \[(\d\.\d+), (\d\.\d+)\]")


class Resampling(unittest.TestCase):
    def test_without_the_option_nothing_changes(self):
        rng = random.Random(7)
        before = [[rng.choice(FRAMES) for _ in FRAMES] for _ in range(50)]  # the lines the script had before
        self.assertEqual(bootstrap_ci.resamples(FRAMES, 50, 7), before)
        self.assertEqual(bootstrap_ci.resamples(FRAMES, 50, 7, None), before)

    def test_clusters_follow_the_first_captured_group(self):
        groups = bootstrap_ci.clusters(FRAMES, DRIVE)
        self.assertEqual(len(groups), 4)
        self.assertEqual(groups[0], [f"cam__driveA__{i:04d}" for i in range(5)])
        # real IDD and CROWD names
        idd = ["frontFar__BLR-2018-04-16_16-14-27_frontFar__0000120",
               "frontFar__BLR-2018-04-16_16-14-27_frontFar__000084_r",
               "highquality_16k__HYD-2018-08-24_13-12-50__0007844"]
        self.assertEqual([len(g) for g in bootstrap_ci.clusters(idd, DRIVE)], [2, 1])
        crowd = ["a-b_cDEF123_45", "a-b_cDEF123_377", "zzzzzzzzzzz_9"]
        self.assertEqual([len(g) for g in bootstrap_ci.clusters(crowd, r"^(.+)_[0-9]+$")], [2, 1])

    def test_whole_clusters_are_drawn(self):
        samples = bootstrap_ci.resamples(FRAMES, 200, 0, DRIVE)
        self.assertEqual(len(samples), 200)
        seen = set()
        for sample in samples:
            self.assertEqual(len(sample), len(FRAMES))  # four draws of clusters of five
            by_drive = {}
            for frame, count in Counter(sample).items():
                by_drive.setdefault(frame.split("__")[1], {})[frame] = count
            for drive, counts in by_drive.items():
                self.assertEqual(len(counts), 5, drive)  # every frame of a drawn drive is there
                self.assertEqual(len(set(counts.values())), 1, drive)  # and as often as the others
            seen.add(tuple(sorted(by_drive)))
        self.assertGreater(len(seen), 5)  # the draws differ
        self.assertNotEqual(samples, bootstrap_ci.resamples(FRAMES, 200, 1, DRIVE))
        self.assertEqual(samples, bootstrap_ci.resamples(FRAMES, 200, 0, DRIVE))

    def test_a_wrong_regex_stops(self):
        for regex, message in (("__.+__", "captured group"), ("^(nothing)", "no cluster for 20 of 20"),
                               ("^(cam)", "one cluster")):
            with self.assertRaises(SystemExit) as stop:
                bootstrap_ci.resamples(FRAMES, 5, 0, regex)
            self.assertIn(message, str(stop.exception))


class CommandLine(unittest.TestCase):
    """Drives A and B are labelled perfectly, C and D not at all: frames of a drive fail together."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        folder = Path(self.tmp.name)
        box = [100, 100, 200, 200]
        gt = {f: {"width": 1920, "height": 1080, "boxes": [{"group": "car", "name": "car", "bbox": box}]}
              for f in FRAMES}
        good = {f: [{"group": "car", "bbox": box if "driveA" in f or "driveB" in f else [900, 100, 1000, 200]}]
                for f in FRAMES}
        perfect = {f: [{"group": "car", "bbox": box}] for f in FRAMES}
        self.gt, self.pred, self.perfect = (folder / n for n in ("gt.json", "pred.json", "perfect.json"))
        self.gt.write_text(json.dumps(gt))
        self.pred.write_text(json.dumps(good))
        self.perfect.write_text(json.dumps(perfect))

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *args) -> str:
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["bootstrap_ci.py", *map(str, args)]), contextlib.redirect_stdout(out):
            bootstrap_ci.main()
        return out.getvalue()

    def test_interval_widens_when_drives_are_resampled(self):
        by_frame = self.run_cli(self.gt, self.pred, "--n", 400)
        by_drive = self.run_cli(self.gt, self.pred, "--n", 400, "--cluster-regex", DRIVE)
        self.assertTrue(by_frame.startswith("20 images, 400 resamples, min side 0\n"), by_frame)
        header = "20 images in 4 clusters (__(.+)__), 400 resamples of clusters, min side 0\n"
        self.assertTrue(by_drive.startswith(header), by_drive)
        f1_frame, low_frame, high_frame = map(float, LINE.search(by_frame).groups())
        f1_drive, low_drive, high_drive = map(float, LINE.search(by_drive).groups())
        self.assertEqual(f1_frame, 0.5)
        self.assertEqual(f1_drive, 0.5)  # the point value does not depend on the resampling
        self.assertGreater(high_drive - low_drive, high_frame - low_frame)
        self.assertEqual((low_drive, high_drive), (0.0, 1.0))  # with four drives all-bad and all-good both occur

    def test_paired_difference_with_clusters(self):
        text = self.run_cli(self.gt, self.perfect, self.pred, "--n", 400, "--cluster-regex", DRIVE, "--min-side", 24)
        lines = text.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("F1 1.000 [1.000, 1.000]", lines[1])
        self.assertIn("first minus this +0.500 [+0.000, +1.000]", lines[2])


if __name__ == "__main__":
    unittest.main()
