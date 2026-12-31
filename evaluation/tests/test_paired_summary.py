import json
import tempfile
import unittest
from pathlib import Path

from evaluation import paired_summary


class PairedSummaryTest(unittest.TestCase):
    def test_table_is_written_between_markers_and_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            res = {"frames": 3, "sides": {"24": {"files": {"X": {"F1": 0.8}, "Y": {"F1": 0.75}},
                                                 "pairs": {"X:Y": {"all": [0.05, 0.01, 0.09]}}}}}
            (tmp / "r.json").write_text(json.dumps(res))
            docs = tmp / "results.md"
            docs.write_text("# Results\n\nkept\n")
            args = ["--name", "n", "--title", "T", "--row", f"change|3 images|{tmp / 'r.json'}|X:Y",
                    "--docs", str(docs)]
            self.assertEqual(paired_summary.main(args), 0)
            self.assertEqual(paired_summary.main(args), 0)
            text = docs.read_text()
            self.assertEqual(text.count("<!-- n: start -->"), 1)
            self.assertIn("| change | 3 images | 0.8000 | 0.7500 | +0.0500 [+0.0100, +0.0900] |", text)
            self.assertTrue(text.startswith("# Results\n\nkept\n"))


if __name__ == "__main__":
    unittest.main()
