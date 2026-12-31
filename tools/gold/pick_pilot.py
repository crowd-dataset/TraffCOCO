"""
Pick the frames of a gold pilot from the development pool of the gold candidates.

From the rows of the candidate list whose ``gold_pool`` is ``dev``, it takes PER frames per continent, at most one
frame per video and at most one per uploader channel (over all continents), and none whose frame was not read or
is flagged ``black`` in the frame manifest. Frames flagged ``low_res`` are left out unless ``--low-res N`` asks for
them: then one each is taken first in the first N continents (in name order) whose pool has them, inside that
continent's PER. Night frames come next, up to NIGHT per continent where the pool has them, then day frames.
With ``--spread countries`` (the default) a continent's countries are taken in turn, for night and for day
frames, one frame each per round, in a seeded order; ``--spread random`` takes frames in a seeded random order
(the rule of the first pilot list, ``pilot60_v1.csv``). One random generator with the given seed sets every
order, so the same inputs give the same list.

  python tools/gold/pick_pilot.py --candidates dataset/lists/gold_candidates_v2.csv \
      --manifest gold_v2/manifest.csv --out dataset/gold/pilot60_v2.csv [--per 10] [--night 2] [--seed 0] \
      [--low-res 3] [--spread countries|random]

The output has the candidate list's columns plus ``file`` (the frame's file name in the manifest) and ``low_res``
(1 for a frame flagged low resolution). A short summary (counts per continent, country and night) is printed.
"""

import argparse
import csv
import random
from collections import Counter, defaultdict

ALWAYS_OUT = ("black",)
LOW_RES = "low_res"


def read_manifest(path):
    """Frame name -> manifest row, for frames read without error (a later good row wins)."""
    good = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("ok") == "1":
                good[r["frame"]] = r
    return good


def flags_of(manifest_row):
    return set((manifest_row.get("flags") or "").replace(";", " ").replace("|", " ").split())


def usable(manifest_row):
    """Read without error and not black (low-resolution frames are handled by the quota)."""
    return manifest_row.get("ok", "1") == "1" and not flags_of(manifest_row) & set(ALWAYS_OUT)


def pick(candidates, manifest, per=10, night=2, seed=0, pool="dev", low_res=0, spread="countries"):
    """Return the picked rows (each a copy of the candidate row with ``file`` and ``low_res`` added) and a list
    of shortfalls.

    Per continent (continents in name order): with a low-resolution quota, one low-resolution frame first, in
    each of the first ``low_res`` continents whose pool has one; then night frames up to ``night``, one per
    country; then day frames, the countries taken in turn (one frame each per round, in a seeded order) until
    ``per`` frames are found. At most one frame per video and per channel over all continents.
    """
    rng = random.Random(seed)
    by_continent = defaultdict(list)
    for r in candidates:
        m = manifest.get(r["frame"])
        if r["gold_pool"] == pool and m is not None and usable(m):
            by_continent[r["continent"]].append(dict(r, file=m["file"], low_res=int(LOW_RES in flags_of(m))))
    with_low = [c for c in sorted(by_continent) if any(r["low_res"] for r in by_continent[c])]
    low_continents = set(with_low[:low_res])
    used_videos, used_channels, picked, short = set(), set(), [], []
    if len(low_continents) < low_res:
        short.append(f"low-resolution quota: {len(low_continents)} of {low_res} (pools with such frames: "
                     f"{', '.join(with_low) or 'none'})")
    for continent in sorted(by_continent):
        rows = sorted(by_continent[continent], key=lambda r: r["frame"])
        if spread == "random":  # low-resolution frames out before the shuffle, as in the first list
            rows = [r for r in rows if not r["low_res"]]
            rng.shuffle(rows)
            picked.extend(_random_order(rows, per, night, used_videos, used_channels, continent, short))
            continue
        rng.shuffle(rows)
        chosen, count = [], Counter()
        countries = sorted({r["country"] for r in rows})
        rng.shuffle(countries)

        def free(row):
            return row["video"] not in used_videos and row["channel"] not in used_channels

        def take(row):
            used_videos.add(row["video"])
            used_channels.add(row["channel"])
            count[row["country"]] += 1
            chosen.append(row)

        def first(country, want_night, want_low=0):
            for r in rows:
                if (r["country"] == country and (r["night"] == "1") == want_night and r["low_res"] == want_low
                        and free(r)):
                    return r
            return None

        if continent in low_continents:
            for r in rows:
                if r["low_res"] and free(r):
                    take(r)
                    break

        def in_turn(want_night, enough):
            """Take frames of one kind, the countries in turn (one each per round), until enough() holds."""
            rnd = 0
            while not enough():
                added = False
                for c in countries:
                    if enough():
                        break
                    if count[c] > rnd:
                        continue
                    r = first(c, want_night)
                    if r:
                        take(r)
                        added = True
                rnd += 1
                if not added and rnd > max(count.values(), default=0):
                    break

        in_turn(True, lambda: sum(r["night"] == "1" for r in chosen) >= night or len(chosen) >= per)
        n_night = sum(r["night"] == "1" for r in chosen)
        in_turn(False, lambda: len(chosen) >= per)
        if n_night < night:
            short.append(f"{continent}: {n_night} night frames of {night}")
        if len(chosen) < per:
            short.append(f"{continent}: {len(chosen)} frames of {per}")
        picked.extend(chosen)
    return picked, short


def _random_order(rows, per, night, used_videos, used_channels, continent, short):
    """The first pilot list's rule: night frames first, then day frames, in the shuffled order of the rows."""
    chosen = []

    def take(row):
        if row["video"] in used_videos or row["channel"] in used_channels:
            return False
        used_videos.add(row["video"])
        used_channels.add(row["channel"])
        chosen.append(row)
        return True

    n_night = 0
    for r in rows:
        if n_night >= night:
            break
        if r["night"] == "1" and take(r):
            n_night += 1
    for r in rows:
        if len(chosen) >= per:
            break
        if r["night"] != "1":
            take(r)
    if n_night < night:
        short.append(f"{continent}: {n_night} night frames of {night}")
    if len(chosen) < per:
        short.append(f"{continent}: {len(chosen)} frames of {per}")
    return chosen


def summary(rows):
    lines = []
    for continent, n in sorted(Counter(r["continent"] for r in rows).items()):
        nights = sum(r["night"] == "1" for r in rows if r["continent"] == continent)
        countries = Counter(r["country"] for r in rows if r["continent"] == continent)
        lines.append(f"{continent}: {n} frames, {nights} night; "
                     + ", ".join(f"{c} {k}" for c, k in sorted(countries.items())))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per", type=int, default=10)
    ap.add_argument("--night", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--low-res", type=int, default=0,
                    help="low-resolution frames to take on purpose, one each from the first continents (in name "
                         "order) whose pool has them; 0 keeps them out")
    ap.add_argument("--spread", choices=("countries", "random"), default="countries",
                    help="countries: a continent's countries in turn; random: the first pilot list's rule")
    a = ap.parse_args()
    with open(a.candidates, newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames) + ["file", "low_res"]
        candidates = list(reader)
    rows, short = pick(candidates, read_manifest(a.manifest), a.per, a.night, a.seed, low_res=a.low_res,
                       spread=a.spread)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} frames written to {a.out}")
    for line in summary(rows) + short:
        print(line)


if __name__ == "__main__":
    main()
