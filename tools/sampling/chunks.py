"""Order a frame list into balanced chunks, so that every chunk has the same mix and the first chunks are usable early.

  python tools/sampling/chunks.py LIST.csv OUT_DIR [--chunks 20] [--seed 0] [--by continent night vehicle]
  python tools/sampling/chunks.py --check OUT_DIR

Every frame of LIST.csv goes to exactly one chunk. The frames are grouped by the columns of ``--by`` (``vehicle`` means
whether ``vehicle_type`` is non-zero), each group is shuffled with the seed, and its frames are dealt to the chunks in
turn, the chunks with the fewest frames so far first. So every chunk holds the same share of
every group, up to one frame, and the chunk sizes differ by at most one.

Outputs in OUT_DIR: ``ordered.csv`` (LIST.csv's rows in chunk order, with a column ``chunk``), ``chunk_NN.csv`` (one
file per chunk, same columns) and ``chunks.json`` (the counts of every group per chunk, the seed and the SHA-1 of
LIST.csv). ``--check`` prints the largest difference between a chunk's share of a group and the list's share.

Properties that can only be known after a frame is read (resolution, black frames) are not in the list; they are
balanced afterwards from the reader's flags.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import random
from pathlib import Path


def group_key(row: dict, by: list[str]) -> str:
    parts = []
    for column in by:
        if column == "vehicle":
            parts.append("vehicle" if str(row.get("vehicle_type", "0")).strip() not in ("", "0") else "car")
        else:
            parts.append(str(row.get(column, "")))
    return "|".join(parts)


def assign(rows: list[dict], chunks: int, seed: int, by: list[str]) -> list[int]:
    """The chunk of every row, in the order of ``rows``."""
    groups = collections.defaultdict(list)
    for i, row in enumerate(rows):
        groups[group_key(row, by)].append(i)
    rng = random.Random(seed)
    sizes = [0] * chunks
    out = [-1] * len(rows)
    for key in sorted(groups):
        members = groups[key][:]
        rng.shuffle(members)
        turn = sorted(range(chunks), key=lambda c: (sizes[c], c))
        for k, i in enumerate(members):
            c = turn[k % chunks]
            out[i] = c
            sizes[c] += 1
    return out


def write(list_path, out_dir, chunks: int = 20, seed: int = 0, by: list[str] | None = None) -> dict:
    by = by or ["continent", "night", "vehicle"]
    list_path, out_dir = Path(list_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(list_path, newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    where = assign(rows, chunks, seed, by)
    order = sorted(range(len(rows)), key=lambda i: (where[i], i))
    fields = columns + ["chunk"]
    with open(out_dir / "ordered.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i in order:
            writer.writerow(dict(rows[i], chunk=where[i] + 1))
    counts = {}
    for c in range(chunks):
        mine = [rows[i] for i in order if where[i] == c]
        with open(out_dir / f"chunk_{c + 1:02d}.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in mine:
                writer.writerow(dict(row, chunk=c + 1))
        counts[f"{c + 1:02d}"] = dict(collections.Counter(group_key(r, by) for r in mine))
    info = {"list": str(list_path), "list_sha1": hashlib.sha1(list_path.read_bytes()).hexdigest(), "frames": len(rows),
            "chunks": chunks, "seed": seed, "by": by, "groups_per_chunk": counts}
    (out_dir / "chunks.json").write_text(json.dumps(info, indent=1))
    return info


def check(out_dir) -> float:
    info = json.loads((Path(out_dir) / "chunks.json").read_text())
    total = collections.Counter()
    for counts in info["groups_per_chunk"].values():
        total.update(counts)
    n = sum(total.values())
    worst = 0.0
    for counts in info["groups_per_chunk"].values():
        size = sum(counts.values())
        for key, count in total.items():
            worst = max(worst, abs(counts.get(key, 0) / size - count / n))
    sizes = [sum(c.values()) for c in info["groups_per_chunk"].values()]
    print(f"{info['frames']} frames in {info['chunks']} chunks of {min(sizes)} to {max(sizes)}; largest difference of "
          f"a group's share from the list's: {worst:.4f}")
    return worst


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("list", nargs="?")
    parser.add_argument("out", nargs="?")
    parser.add_argument("--chunks", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--by", nargs="+", default=["continent", "night", "vehicle"])
    parser.add_argument("--check", metavar="OUT_DIR")
    a = parser.parse_args(argv)
    if a.check:
        check(a.check)
        return 0
    if not a.list or not a.out:
        parser.error("LIST.csv and OUT_DIR are needed")
    write(a.list, a.out, a.chunks, a.seed, a.by)
    check(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
