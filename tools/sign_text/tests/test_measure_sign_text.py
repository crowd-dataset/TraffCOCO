"""Summary and judging samples of the sign-text measurement."""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measure_sign_text as m  # noqa: E402


def write(out: Path) -> None:
    rows = [{"run": "r", "frame": f"f{k % 3}", "index": k, "label": "stop_sign", "short_side": side,
             "seconds": 1.0, "status": status, "text_present": k % 2 == 0, "text": "T", "language": "en",
             "meaning": "m"}
            for k, (side, status) in enumerate([(16, "ok"), (20, "cut_off"), (24, "ok"), (30, "unparsable"),
                                                (40, "ok"), (50, "ok")])]
    (out / "r.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (out / "r_frames.json").write_text(json.dumps({"f0.png": 1, "f1.png": 1, "f2.png": 1}))


def test_summary_by_minimum_side(tmp_path):
    write(tmp_path)
    m.main(["summary", "--out", str(tmp_path), "--sides", "16", "24", "32"])
    table = json.loads((tmp_path / "summary.json").read_text())
    assert table["16 all"]["boxes"] == 6 and table["16 all"]["seconds_per_frame"] == 2.0
    assert table["24 all"]["boxes"] == 4 and table["24 all"]["unparsable"] == 0.25
    assert table["32 all"]["boxes"] == 2 and table["16 all"]["cut_off"] == 1 / 6


def test_samples_are_fixed_and_nested(tmp_path):
    write(tmp_path)
    m.main(["sample", "--out", str(tmp_path), "--min-side", "24", "--reviewer", "3", "--person", "2"])
    reviewer = list(csv.DictReader(open(tmp_path / "sample_reviewer.csv")))
    person = list(csv.DictReader(open(tmp_path / "sample_person.csv")))
    assert len(reviewer) == 3 and person == reviewer[:2]
    assert all(float(r["short_side"]) >= 24 for r in reviewer)
    m.main(["sample", "--out", str(tmp_path), "--min-side", "24", "--reviewer", "3", "--person", "2"])
    assert list(csv.DictReader(open(tmp_path / "sample_reviewer.csv"))) == reviewer


def test_compare_two_outputs(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        write(d)
    rows = [json.loads(x) for x in (b / "r.jsonl").read_text().splitlines()]
    rows[0]["text"] = " " + rows[0]["text"].upper() + " / "  # same text up to case, separators and spaces
    rows[2]["text_present"] = False
    (b / "r.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    m.main(["compare", "--a", str(a), "--b", str(b), "--min-side", "16"])
    r = json.loads(capsys.readouterr().out)
    # 4 boxes parse in both; one differs on text_present; texts agree on the rest (case and spaces ignored).
    assert r["both_parsed"] == 4 and r["text_present_agree"] == 0.75 and r["text_agree"] == 1.0
