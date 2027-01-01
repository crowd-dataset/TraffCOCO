"""Balanced chunks: every frame once, equal sizes, the same mix in every chunk, the same result for the same seed."""

import collections
import csv
import json

from tools.sampling import chunks


def make_list(path, n=1000):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["frame", "video", "second", "continent", "night", "vehicle_type"])
        writer.writeheader()
        for i in range(n):
            writer.writerow({"frame": f"v{i % 300}_{i}", "video": f"v{i % 300}", "second": i,
                             "continent": ["Asia", "Europe", "Africa", "Oceania"][i % 7 % 4],
                             "night": int(i % 5 == 0), "vehicle_type": int(i % 11 == 0) * 3})


def test_chunks_are_balanced_and_repeatable(tmp_path):
    make_list(tmp_path / "list.csv")
    info = chunks.write(tmp_path / "list.csv", tmp_path / "a", chunks=10, seed=0)
    frames = [r["frame"] for r in csv.DictReader(open(tmp_path / "a" / "ordered.csv"))]
    assert len(frames) == len(set(frames)) == 1000
    sizes = [sum(c.values()) for c in info["groups_per_chunk"].values()]
    assert max(sizes) - min(sizes) <= 1
    # Every group is spread over the chunks up to one frame.
    for key in {k for c in info["groups_per_chunk"].values() for k in c}:
        per = [c.get(key, 0) for c in info["groups_per_chunk"].values()]
        assert max(per) - min(per) <= 1
    assert chunks.check(tmp_path / "a") < 0.02
    chunks.write(tmp_path / "list.csv", tmp_path / "b", chunks=10, seed=0)
    assert (tmp_path / "a" / "ordered.csv").read_bytes() == (tmp_path / "b" / "ordered.csv").read_bytes()
    one = list(csv.DictReader(open(tmp_path / "a" / "chunk_01.csv")))
    assert {r["chunk"] for r in one} == {"1"} and len(one) == 100
    assert json.loads((tmp_path / "a" / "chunks.json").read_text())["seed"] == 0
    counts = collections.Counter(r["chunk"] for r in csv.DictReader(open(tmp_path / "a" / "ordered.csv")))
    assert len(counts) == 10
