"""Sampling plan for TraffCOCO: Gold candidates and Silver frame lists.

Reads ``mapping.csv`` and writes lists into ``dataset/lists/``. Two versions:

**v2 (the default; decided by Shadab on 2026-12-05, Q12 and Q14).** Whole
uploader channels are held out per home continent (``tools/sampling/split.py``
gives the rule), so that no channel has videos on both sides.

* ``gold_channels_v2.txt``: the held-out channels, one per line. The rule
  (``split.py`` has it in full): per continent, uploader channels are held
  out in a fixed pseudo-random order until the held-out channels can supply
  the gold candidates (600 test and 100 development frames, at most 3 per
  video and 30 or 10 per channel) and hold at least 12% of the videos of the
  channels under the size limit. Never held out: a channel with more than 1%
  of the continent's videos, a channel with a video looked at during
  development, and a country's last training channel.
* ``gold_candidates_v2.csv``: frames of held-out channels only (so never
  from a video of the two reviewed CROWD sets). Per continent 600 test-pool
  and 100 development-pool candidates, at most 3 per video, 20% night where
  the frames allow. One channel gives at most 30 (test) or 10 (development)
  frames and one country at most 25 or 5 to start with; the per-channel cap
  is kept smallest first, then the per-country limit is raised to the
  smallest value that reaches the quota. The two pools never share a channel.
* ``silver_pilot_v2.csv`` (20,000) and ``silver_v2.csv`` (300,000): all other
  channels; train when the export's hash fraction is below 0.9, else
  validation; allocated per country as in v1; the pilot is a subset of the
  full list.
* ``country_counts_v2.csv`` and ``summary_v2.json``.
* Extra columns: ``channel``, and ``licence`` (empty until the licence check of the videos).

**v1 (``--lists-version 1``).** The first lists, kept reproducible:
``gold_candidates_v1.csv`` (test split of the export's video hash; 800 per
continent, at most 40 per country and 3 per video), ``silver_pilot_v1.csv``,
``silver_v1.csv`` (train and validation splits), ``country_counts_v1.csv``,
``summary_v1.json``.

Silver in both versions: per country in proportion to the square root of its
candidate frames, with a floor (300 in the full list, 25 in the pilot), a cap
of 3% of the list, at least 20% night where the country has night frames, and
at most 20 (full) or 5 (pilot) frames per video. The pilot list is drawn from
the frames of the full list, so the pilot's labels are reused later.

Candidates are one frame every 20 s inside each segment of ``mapping.csv``,
from 20 s after its start to 20 s before its end, named
``<video id>_<second>``. A frame that falls inside segments of two localities
(a video listed for several places) is kept once, for the first row.

Order of rules when they conflict: (1) the split, (2) the exclusions, (3) the
quota per continent or country, (4) the caps per country and per video, (5)
the night share. Caps are never exceeded; a quota that cannot be met within
them takes what there is and is reported.

Deterministic: seed 0, sorted inputs; running it twice gives identical files.

Usage (from the repository root)::

    python3 -m tools.sampling.make_lists [--lists-version 2] [--mapping mapping.csv]
        [--out dataset/lists] [--reviewed dataset/lists/reviewed_videos.txt]
"""

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.sampling.split import (  # noqa: E402
    GOLD_CHANNEL_CAP_PERCENT, GOLD_CHANNEL_PERCENT, GOLD_CHANNEL_SIZE_PERCENT, GOLD_QUOTA,
    GOLD_VIDEO_CAP as GOLD_VIDEO_CAP_V2, channel_cap, gold_pool_of_video, home_continents, is_unknown_channel,
    select_gold_channels, split_of_video, split_of_video_v2,
)

SEED = 0
STEP = 20          # seconds between candidates, and margin at both ends of a segment
NIGHT_SHARE = 0.2

GOLD_PER_CONTINENT = {"dev": 150, "test": 650}
GOLD_COUNTRY_CAP = 40
# 40 * 650 / 800, rounded down: the test pool may not use the whole country
# cap, so that the development pool still gets frames of large countries.
GOLD_TEST_POOL_COUNTRY_CAP = 32
GOLD_VIDEO_CAP = 3

SILVER = {
    # name: (list size, floor per country, frames per video)
    "silver_v1": (300_000, 300, 20),
    "silver_pilot_v1": (20_000, 25, 5),
    "silver_v2": (300_000, 300, 20),
    "silver_pilot_v2": (20_000, 25, 5),
}
SILVER_COUNTRY_CAP_SHARE = 0.03

# v2 Gold: candidates per continent and pool; the per-country limit and the
# per-channel cap (a share of the quota) each pool starts from, raised per
# continent only as far as the quota needs. The hold-out walk in split.py
# uses the same values.
GOLD_V2_QUOTA = dict(GOLD_QUOTA)
GOLD_V2_START_LIMIT = {"test": 25, "dev": 5}
GOLD_V2_CHANNEL_CAP_PERCENT = dict(GOLD_CHANNEL_CAP_PERCENT)
GOLD_V2_SIZE_PERCENT = GOLD_CHANNEL_SIZE_PERCENT
GOLD_V2_VIDEO_CAP = GOLD_VIDEO_CAP_V2

COLUMNS = ["frame", "video", "second", "locality", "country", "iso3", "continent", "night", "vehicle_type", "split"]
COLUMNS_V2 = COLUMNS + ["channel", "licence"]


# ---------------------------------------------------------------------------
# Reading the mapping
# ---------------------------------------------------------------------------

def parse_ids(text):
    """Parse a list of unquoted IDs such as ``[a,b]``."""
    text = (text or "").strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    return [t.strip().strip("'\"") for t in text.split(",") if t.strip()]


def parse_numbers(text):
    """Parse a (nested) list of numbers such as ``[[230],[16]]``."""
    text = (text or "").strip()
    return json.loads(text) if text else []


def build_candidates(mapping_path):
    """Return the candidate frames as a list of dicts, and counts for the report."""
    frames = []
    seen = set()
    stats = Counter()
    with open(mapping_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            videos = parse_ids(row["videos"])
            starts = parse_numbers(row["start_time"])
            ends = parse_numbers(row["end_time"])
            nights = parse_numbers(row["time_of_day"])
            vtypes = parse_numbers(row["vehicle_type"])
            if not (len(videos) == len(starts) == len(ends) == len(nights) == len(vtypes)):
                stats["rows_with_mismatched_lists"] += 1
                continue
            channels = parse_ids(row.get("channel"))
            if len(channels) != len(videos):
                stats["rows_without_channel_per_video"] += 1
                channels = [""] * len(videos)
            for video, s_list, e_list, n_list, vtype, channel in zip(videos, starts, ends, nights, vtypes, channels):
                split = split_of_video(video)
                for start, end, night in zip(s_list, e_list, n_list):
                    second = int(start) + STEP
                    while second <= int(end) - STEP:
                        name = f"{video}_{second}"
                        if name in seen:
                            stats["frames_in_two_localities"] += 1
                        else:
                            seen.add(name)
                            frames.append({
                                "frame": name, "video": video, "second": second,
                                "locality": row["locality"], "country": row["country"], "iso3": row["iso3"],
                                "continent": row["continent"], "night": int(night == 1),
                                "vehicle_type": vtype, "split": split, "channel": channel,
                            })
                        second += STEP
    return frames, stats


# ---------------------------------------------------------------------------
# Drawing frames
# ---------------------------------------------------------------------------

def interleaved_order(indices, frames, rng):
    """Order frame indices so that consecutive picks come from different videos.

    Videos are shuffled, the frames of each video are shuffled, and the
    result takes the first frame of every video, then the second, and so on.
    """
    by_video = defaultdict(list)
    for i in sorted(indices, key=lambda k: frames[k]["frame"]):
        by_video[frames[i]["video"]].append(i)
    videos = sorted(by_video)
    rng.shuffle(videos)
    for video in videos:
        rng.shuffle(by_video[video])
    order = []
    depth = 0
    while True:
        layer = [by_video[v][depth] for v in videos if depth < len(by_video[v])]
        if not layer:
            return order
        order.extend(layer)
        depth += 1


class Drawer:
    """Takes frames from per-group interleaved orders under the caps."""

    def __init__(self, frames, video_cap, country_cap=None, channel_cap=None):
        self.frames = frames
        self.video_cap = video_cap
        self.country_cap = country_cap
        self.channel_cap = channel_cap
        self.taken = set()
        self.per_video = Counter()
        self.per_country = Counter()
        self.per_channel = Counter()

    def ok(self, i, want_night):
        f = self.frames[i]
        if i in self.taken or self.per_video[f["video"]] >= self.video_cap:
            return False
        if self.country_cap is not None and self.per_country[f["country"]] >= self.country_cap:
            return False
        if self.channel_cap is not None and self.per_channel[f["channel"]] >= self.channel_cap:
            return False
        return want_night is None or f["night"] == want_night

    def take(self, i):
        f = self.frames[i]
        self.taken.add(i)
        self.per_video[f["video"]] += 1
        self.per_country[f["country"]] += 1
        self.per_channel[f.get("channel")] += 1

    def round_robin(self, orders, n, want_night):
        """Take up to ``n`` frames, one per group in turn (groups: a list of orders)."""
        pointers = [0] * len(orders)
        got = []
        progress = True
        while len(got) < n and progress:
            progress = False
            for g, order in enumerate(orders):
                if len(got) >= n:
                    break
                p = pointers[g]
                while p < len(order) and not self.ok(order[p], want_night):
                    p += 1
                pointers[g] = p + 1
                if p < len(order):
                    self.take(order[p])
                    got.append(order[p])
                    progress = True
        return got


def night_target(n):
    return math.ceil(NIGHT_SHARE * n)


# ---------------------------------------------------------------------------
# Gold candidates
# ---------------------------------------------------------------------------

def make_gold(frames, reviewed, rng, notes):
    pool_of = {}
    by_cont_pool_country = defaultdict(list)
    excluded = Counter()
    for i, f in enumerate(frames):
        if f["split"] != "test":
            continue
        if f["video"] in reviewed:
            excluded["frames"] += 1
            continue
        pool = pool_of.setdefault(f["video"], gold_pool_of_video(f["video"]))
        by_cont_pool_country[(f["continent"], pool, f["country"])].append(i)

    drawer = Drawer(frames, GOLD_VIDEO_CAP)
    rows = []
    for continent in sorted({k[0] for k in by_cont_pool_country}):
        # The test pool goes first, with up to GOLD_TEST_POOL_COUNTRY_CAP per
        # country; the development pool then gets the rest of the cap of 40.
        for pool in ("test", "dev"):
            n = GOLD_PER_CONTINENT[pool]
            drawer.country_cap = GOLD_TEST_POOL_COUNTRY_CAP if pool == "test" else GOLD_COUNTRY_CAP
            countries = sorted(c for (ct, pl, c) in by_cont_pool_country if ct == continent and pl == pool)
            rng.shuffle(countries)
            orders = [interleaved_order(by_cont_pool_country[(continent, pool, c)], frames, rng) for c in countries]
            n_night = night_target(n)
            got = drawer.round_robin(orders, n_night, 1)
            if len(got) < n_night:
                notes.append(f"Gold {continent}, {pool} pool: {len(got)} night frames of {n_night} wanted")
            got += drawer.round_robin(orders, n - len(got), 0)
            if len(got) < n:
                got += drawer.round_robin(orders, n - len(got), None)
            if len(got) < n:
                notes.append(f"Gold {continent}, {pool} pool: {len(got)} frames of {n} wanted "
                             f"({len(countries)} countries, caps {drawer.country_cap} per country, "
                             f"{GOLD_VIDEO_CAP} per video)")
            for i in got:
                rows.append(dict(frames[i], gold_pool=pool))
    return rows, excluded


# ---------------------------------------------------------------------------
# Gold candidates, v2: held-out channels
# ---------------------------------------------------------------------------

def interleave(sequences):
    """Round-robin merge: the first item of every sequence, then the second, and so on."""
    out = []
    active = [s for s in sequences if s]
    depth = 0
    while active:
        out.extend(s[depth] for s in active)
        depth += 1
        active = [s for s in active if depth < len(s)]
    return out


def channel_video_order(indices, frames, rng):
    """Order frame indices so that consecutive picks come from different channels, then videos.

    Channels are shuffled; inside a channel, videos are shuffled and
    interleaved; the channels' sequences are then interleaved. Gold frames
    thus spread over as many channels and videos as the caps allow.
    """
    tree = defaultdict(lambda: defaultdict(list))
    for i in sorted(indices, key=lambda k: frames[k]["frame"]):
        tree[frames[i]["channel"]][frames[i]["video"]].append(i)
    channels = sorted(tree)
    rng.shuffle(channels)
    sequences = []
    for channel in channels:
        videos = sorted(tree[channel])
        rng.shuffle(videos)
        for video in videos:
            rng.shuffle(tree[channel][video])
        sequences.append(interleave([tree[channel][v] for v in videos]))
    return interleave(sequences)


def gold_draw(frames, orders, quota, limit, cap=None):
    """One draw: night frames first (20% of the quota), then day, then any."""
    drawer = Drawer(frames, GOLD_V2_VIDEO_CAP, limit, cap)
    got = drawer.round_robin(orders, night_target(quota), 1)
    n_night = len(got)
    got += drawer.round_robin(orders, quota - len(got), 0)
    if len(got) < quota:
        got += drawer.round_robin(orders, quota - len(got), None)
    return got, n_night


def gold_for_group(frames, by_country, quota, start_limit, start_cap, seed):
    """Draw one continent's pool with the smallest caps that reach the quota.

    The per-channel cap is kept smallest first: it is raised from
    ``start_cap`` only if no per-country limit could reach the quota (the
    hold-out walk adds channels so that this happens only when a continent
    runs out of channels). Then the per-country limit is raised from
    ``start_limit`` to the smallest value at which the draw reaches the quota.

    Returns the frame indices, the night frames taken in the night phase, the
    per-country limit and per-channel cap used, and whether the quota was
    reached. When it cannot be reached, everything within the per-video cap
    is taken.
    """
    rng = random.Random(seed)
    countries = sorted(by_country)
    rng.shuffle(countries)
    orders = [channel_video_order(by_country[c], frames, rng) for c in countries]
    # Frames within the per-video cap: per channel (videos nest in channels) and per country.
    per_video = Counter(frames[i]["video"] for c in countries for i in by_country[c])
    channel_of = {frames[i]["video"]: frames[i]["channel"] for c in countries for i in by_country[c]}
    channel_avail = Counter()
    for video, n in per_video.items():
        channel_avail[channel_of[video]] += min(GOLD_V2_VIDEO_CAP, n)
    # Per country and channel; a video in two countries is counted in both (an upper bound).
    country_channel_avail = []
    for c in countries:
        in_country = Counter(frames[i]["video"] for i in by_country[c])
        per_channel = Counter()
        for video, n in in_country.items():
            per_channel[channel_of[video]] += min(GOLD_V2_VIDEO_CAP, n)
        country_channel_avail.append(per_channel)
    top_channel = max(channel_avail.values(), default=0)
    top_country = max((sum(a.values()) for a in country_channel_avail), default=0)
    cap = start_cap
    while cap < top_channel and sum(min(cap, a) for a in channel_avail.values()) < quota:
        cap += 1
    limit = start_limit
    # No draw can reach the quota while the caps allow fewer frames than it.
    country_avail = [sum(min(cap, a) for a in per_channel.values()) for per_channel in country_channel_avail]
    while limit < top_country and sum(min(limit, a) for a in country_avail) < quota:
        limit += 1
    while True:
        got, n_night = gold_draw(frames, orders, quota, limit, cap)
        if len(got) >= quota or limit >= top_country:
            return got, n_night, limit, cap, len(got) >= quota
        limit += 1


def make_gold_v2(frames, eligible, pool_of_channel, notes):
    """Gold candidates per continent and pool from the eligible frame indices."""
    groups = defaultdict(lambda: defaultdict(list))
    for i in eligible:
        f = frames[i]
        groups[(f["continent"], pool_of_channel[f["channel"]])][f["country"]].append(i)
    rows = []
    info = {}
    for continent in sorted({k[0] for k in groups}):
        for pool in ("test", "dev"):
            quota = GOLD_V2_QUOTA[pool]
            by_country = groups.get((continent, pool), {})
            start_cap = channel_cap(quota, GOLD_V2_CHANNEL_CAP_PERCENT[pool])
            got, n_night, limit, cap, reached = gold_for_group(
                frames, by_country, quota, GOLD_V2_START_LIMIT[pool], start_cap,
                f"{SEED}-gold-v2-{continent}-{pool}")
            picked = [frames[i] for i in got]
            per_country = Counter(f["country"] for f in picked)
            per_channel = Counter(f["channel"] for f in picked)
            largest_channel = per_channel.most_common(1)[0][1] if per_channel else 0
            info[f"{continent}|{pool}"] = {
                "frames": len(picked),
                "quota": quota,
                "reached": reached,
                "per_country_limit": limit,
                "per_country_limit_start": GOLD_V2_START_LIMIT[pool],
                "per_channel_cap": cap,
                "per_channel_cap_start": start_cap,
                "night": sum(f["night"] for f in picked),
                "night_share": round(sum(f["night"] for f in picked) / max(1, len(picked)), 4),
                "countries_available": len(by_country),
                "countries": len(per_country),
                "channels": len(per_channel),
                "videos": len({f["video"] for f in picked}),
                "largest_country": per_country.most_common(1)[0] if per_country else None,
                "largest_channel_frames": largest_channel,
                "largest_channel_share": round(largest_channel / max(1, len(picked)), 4),
                "max_frames_per_channel_ok": largest_channel <= cap,
            }
            if not reached:
                notes.append(f"Gold v2 {continent}, {pool} pool: {len(picked)} frames of {quota} wanted, "
                             f"all there is within {GOLD_V2_VIDEO_CAP} per video ({len(by_country)} countries)")
            if n_night < night_target(quota):
                notes.append(f"Gold v2 {continent}, {pool} pool: {n_night} night frames of "
                             f"{night_target(quota)} wanted")
            rows.extend(dict(f, gold_pool=pool) for f in picked)
    return rows, info


# ---------------------------------------------------------------------------
# Silver lists
# ---------------------------------------------------------------------------

def allocate(n_cand, avail, total, floor, cap):
    """Per-country sizes: k * sqrt(candidates), bounded by floor, cap and availability, summing to ``total``."""
    countries = sorted(n_cand)
    lo_b = {c: min(floor, avail[c], cap) for c in countries}
    hi_b = {c: min(avail[c], cap) for c in countries}

    def size(c, k):
        return min(hi_b[c], max(lo_b[c], k * math.sqrt(n_cand[c])))

    if sum(hi_b.values()) <= total:
        return dict(hi_b)
    lo, hi = 0.0, float(total)
    for _ in range(200):
        mid = (lo + hi) / 2
        if sum(size(c, mid) for c in countries) < total:
            lo = mid
        else:
            hi = mid
    exact = {c: size(c, hi) for c in countries}
    alloc = {c: int(math.floor(exact[c])) for c in countries}
    rest = total - sum(alloc.values())
    order = sorted(countries, key=lambda c: (-(exact[c] - alloc[c]), c))
    for c in order:
        if rest <= 0:
            break
        if alloc[c] < hi_b[c]:
            alloc[c] += 1
            rest -= 1
    return alloc


def draw_silver(frames, pools, alloc, video_cap, seed):
    """Draw every country's allocation; return the rows, the frames got and the night shortfalls."""
    rng = random.Random(seed)
    drawer = Drawer(frames, video_cap)
    rows, got_n, night_short = [], {}, []
    for c in sorted(pools):
        a = alloc[c]
        order = interleaved_order(pools[c], frames, rng)
        got = drawer.round_robin([order], night_target(a), 1)
        if len(got) < night_target(a) and any(frames[i]["night"] for i in pools[c]):
            night_short.append((c, len(got), night_target(a)))
        got += drawer.round_robin([order], a - len(got), None)
        got_n[c] = len(got)
        rows.extend(frames[i] for i in got)
    return rows, got_n, night_short


def make_silver(frames, name, n_cand, by_country, notes, restrict=None):
    total, floor, video_cap = SILVER[name]
    cap = int(SILVER_COUNTRY_CAP_SHARE * total)
    pools = {}
    avail = {}
    for c, idx in by_country.items():
        if restrict is not None:
            idx = [i for i in idx if i in restrict]
        pools[c] = idx
        per_video = Counter(frames[i]["video"] for i in idx)
        avail[c] = sum(min(video_cap, k) for k in per_video.values())

    # A video listed for two countries shares its per-video cap between them,
    # so a country can get less than its availability promised. Then lower
    # its availability to what it got and allocate again, until all fit.
    for _ in range(20):
        alloc = allocate(n_cand, avail, total, floor, cap)
        rows, got_n, night_short = draw_silver(frames, pools, alloc, video_cap, f"{SEED}-{name}")
        short = {c: got_n[c] for c in pools if got_n[c] < alloc[c]}
        if not short:
            break
        avail.update(short)
    for c, a in short.items():
        notes.append(f"{name}: {c} got {a} of {alloc[c]} allocated")
    for c in sorted(pools):
        if avail[c] < floor:
            where = "drawn from the full list" if restrict is not None else "all candidates"
            notes.append(f"{name}: {c} has {got_n[c]} frames, under the floor of {floor} "
                         f"(all it has within {video_cap} per video, {where})")
    for c, k, want in night_short:
        notes.append(f"{name}: {c} night {k} of {want} wanted (all it has)")
    return rows, alloc


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_csv(path, rows, columns):
    rows = sorted(rows, key=lambda r: (r["continent"], r["country"], r["video"], r["second"]))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def describe(rows):
    per_cont = Counter(r["continent"] for r in rows)
    night_cont = Counter(r["continent"] for r in rows if r["night"])
    per_country = Counter(r["country"] for r in rows)
    return {
        "frames": len(rows),
        "videos": len({r["video"] for r in rows}),
        "countries": len(per_country),
        "night_share": round(sum(r["night"] for r in rows) / max(1, len(rows)), 4),
        "per_continent": {c: per_cont[c] for c in sorted(per_cont)},
        "night_share_per_continent": {c: round(night_cont[c] / per_cont[c], 4) for c in sorted(per_cont)},
        "split": dict(sorted(Counter(r["split"] for r in rows).items())),
        "vehicle_type": {str(k): v for k, v in sorted(Counter(r["vehicle_type"] for r in rows).items())},
        "countries_at_least_100": sum(1 for v in per_country.values() if v >= 100),
        "countries_at_least_300": sum(1 for v in per_country.values() if v >= 300),
        "max_per_country": max(per_country.values()) if per_country else 0,
        "max_per_video": max(Counter(r["video"] for r in rows).values()) if rows else 0,
    }


def run_v1(args, out, reviewed):
    """The lists of 2026-12-05, v1: split by the export's video hash."""
    rng = random.Random(f"{SEED}-gold")
    notes = []

    frames, stats = build_candidates(args.mapping)

    # Checks: one split per video, by construction.
    split_of = {}
    for f in frames:
        assert split_of.setdefault(f["video"], f["split"]) == f["split"]

    gold, excluded = make_gold(frames, reviewed, rng, notes)
    assert not any(r["video"] in reviewed for r in gold)
    assert len({r["video"] for r in gold if r["gold_pool"] == "dev"}
               & {r["video"] for r in gold if r["gold_pool"] == "test"}) == 0

    silver_idx = [i for i, f in enumerate(frames) if f["split"] in ("train", "val")]
    by_country = defaultdict(list)
    for i in silver_idx:
        by_country[frames[i]["country"]].append(i)
    n_cand = {c: len(v) for c, v in by_country.items()}

    silver, alloc_full = make_silver(frames, "silver_v1", n_cand, by_country, notes)
    index_of = {f["frame"]: i for i, f in enumerate(frames)}
    full_set = {index_of[r["frame"]] for r in silver}
    pilot, alloc_pilot = make_silver(frames, "silver_pilot_v1", n_cand, by_country, notes, restrict=full_set)

    write_csv(out / "gold_candidates_v1.csv", gold, COLUMNS + ["gold_pool"])
    write_csv(out / "silver_pilot_v1.csv", pilot, COLUMNS)
    write_csv(out / "silver_v1.csv", silver, COLUMNS)

    # Per-country table.
    cand_country = Counter(f["country"] for f in frames)
    meta = {}
    for f in frames:
        meta.setdefault(f["country"], (f["iso3"], f["continent"]))
    counts = {name: Counter(r["country"] for r in rows)
              for name, rows in (("gold", gold), ("silver_pilot", pilot), ("silver", silver))}
    nights = {name: Counter(r["country"] for r in rows if r["night"])
              for name, rows in (("gold", gold), ("silver_pilot", pilot), ("silver", silver))}
    with open(out / "country_counts_v1.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["country", "iso3", "continent", "candidates", "candidates_train_val",
                         "gold", "silver_pilot", "silver", "night_gold", "night_silver_pilot", "night_silver"])
        for c in sorted(cand_country, key=lambda c: (meta[c][1], c)):
            writer.writerow([c, meta[c][0], meta[c][1], cand_country[c], n_cand.get(c, 0),
                             counts["gold"][c], counts["silver_pilot"][c], counts["silver"][c],
                             nights["gold"][c], nights["silver_pilot"][c], nights["silver"][c]])

    summary = {
        "mapping_sha256": hashlib.sha256(Path(args.mapping).read_bytes()).hexdigest(),
        "seed": SEED,
        "candidates": {
            "frames": len(frames),
            "videos": len(split_of),
            "countries": len(cand_country),
            "night_share": round(sum(f["night"] for f in frames) / len(frames), 4),
            "per_split_frames": dict(sorted(Counter(f["split"] for f in frames).items())),
            "per_split_videos": dict(sorted(Counter(split_of.values()).items())),
            **stats,
        },
        "reviewed_videos": len(reviewed),
        "reviewed_videos_in_test_split": sum(1 for v in reviewed if split_of_video(v) == "test"),
        "gold_frames_excluded_as_reviewed": excluded["frames"],
        "gold_candidates": describe(gold),
        "gold_pool": {p: describe([r for r in gold if r["gold_pool"] == p]) for p in ("dev", "test")},
        "silver_pilot_v1": describe(pilot),
        "silver_v1": describe(silver),
        "pilot_inside_full": sum(1 for r in pilot if index_of[r["frame"]] in full_set),
        "notes": notes,
    }
    with open(out / "summary_v1.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
        handle.write("\n")
    print(json.dumps({k: summary[k] for k in ("candidates", "gold_frames_excluded_as_reviewed")}, indent=1))
    for name in ("gold_candidates", "silver_pilot_v1", "silver_v1"):
        d = summary[name]
        print(name, d["frames"], "night", d["night_share"], d["per_continent"])
    print(len(notes), "notes")


def describe_v2(rows):
    return dict(describe(rows), channels=len({r["channel"] for r in rows}))


def run_v2(args, out, reviewed):
    """Lists v2: held-out uploader channels for Gold, all other channels for Silver."""
    notes = []
    frames, stats = build_candidates(args.mapping)

    # One entry per video: channel, continent and candidate frames; and the countries it was filmed in.
    videos = {}
    continents_of = defaultdict(set)
    video_countries = defaultdict(set)
    for f in frames:
        channel, continent, n = videos.get(f["video"], (f["channel"], f["continent"], 0))
        videos[f["video"]] = (channel, continent, n + 1)
        continents_of[f["video"]].add(f["continent"])
        video_countries[f["video"]].add(f["country"])
    stats["videos_in_two_continents"] = sum(1 for s in continents_of.values() if len(s) > 1)
    stats["videos_in_two_countries"] = sum(1 for s in video_countries.values() if len(s) > 1)
    unknown = {v for v, (channel, _, _) in videos.items() if is_unknown_channel(channel)}
    reviewed_channels = {videos[v][0] for v in reviewed if v in videos and v not in unknown}

    pool_of_channel, hold_info = select_gold_channels(
        videos, reviewed_channels, video_countries, percent=GOLD_CHANNEL_PERCENT,
        size_percent=GOLD_V2_SIZE_PERCENT, quotas=GOLD_V2_QUOTA, cap_percent=GOLD_V2_CHANNEL_CAP_PERCENT,
        video_cap=GOLD_V2_VIDEO_CAP)
    held = set(pool_of_channel)

    # The v2 split of every frame; videos without a known channel are left out ("").
    split_v = {}
    for f in frames:
        video = f["video"]
        if video not in split_v:
            split_v[video] = "" if video in unknown else split_of_video_v2(video, f["channel"], held)
        f["split"] = split_v[video]

    eligible = [i for i, f in enumerate(frames) if f["split"] == "test" and f["video"] not in reviewed]
    gold, gold_info = make_gold_v2(frames, eligible, pool_of_channel, notes)

    by_country = defaultdict(list)
    for i, f in enumerate(frames):
        if f["split"] in ("train", "val"):
            by_country[f["country"]].append(i)
    n_cand = {c: len(v) for c, v in by_country.items()}
    silver, _ = make_silver(frames, "silver_v2", n_cand, by_country, notes)
    index_of = {f["frame"]: i for i, f in enumerate(frames)}
    full_set = {index_of[r["frame"]] for r in silver}
    pilot, _ = make_silver(frames, "silver_pilot_v2", n_cand, by_country, notes, restrict=full_set)

    # Checks of the lists (v2, and those of v1).
    silver_channels = {r["channel"] for r in silver} | {r["channel"] for r in pilot}
    gold_channels = {r["channel"] for r in gold}
    pools = {p: {r["channel"] for r in gold if r["gold_pool"] == p} for p in ("dev", "test")}
    splits_of_video = defaultdict(set)
    for r in (*gold, *silver, *pilot):
        splits_of_video[r["video"]].add(r["split"])
    for continent in sorted(hold_info):
        info = hold_info[continent]
        n_held = sum(1 for (channel, cont, _) in videos.values() if cont == continent and channel in held)
        info["held_out_videos"] = n_held
        info["held_out_share_of_all_videos"] = round(n_held / info["videos"], 4)
        info["held_out_channels_filming_here"] = len(
            {channel for (channel, cont, _) in videos.values() if cont == continent and channel in held})
        info["held_out_frames"] = sum(
            n for (channel, cont, n) in videos.values() if cont == continent and channel in held)
        info["too_large_share"] = round(info["too_large_videos"] / info["videos"], 4)
    # The size limit, the 12% and the last training channels, checked again from the videos.
    home = home_continents(videos)
    known = [(channel, cont) for (channel, cont, _) in videos.values() if not is_unknown_channel(channel)]
    own_all = Counter(channel for channel, cont in known if cont == home[channel])
    per_continent = Counter(cont for _, cont in known)
    too_large = {ch for ch in own_all if 100 * own_all[ch] > GOLD_V2_SIZE_PERCENT * per_continent[home[ch]]}
    under_limit = Counter(cont for channel, cont in known if channel not in too_large)
    own_held = Counter(cont for channel, cont in known if channel in held and cont == home[channel])
    training_channels = defaultdict(set)
    for video, (channel, _, _) in videos.items():
        if not is_unknown_channel(channel) and channel not in held:
            for country in video_countries[video]:
                training_channels[country].add(channel)
    per_gold_channel = Counter((r["continent"], r["gold_pool"], r["channel"]) for r in gold)
    checks = {
        "no_channel_on_both_sides": not (held & silver_channels),
        "gold_only_from_held_out_channels": gold_channels <= held,
        "dev_and_test_pools_share_no_channel": not (pools["dev"] & pools["test"]),
        "gold_pools_follow_the_channel_pools": all(r["gold_pool"] == pool_of_channel[r["channel"]] for r in gold),
        "no_held_out_channel_has_a_reviewed_video": not (held & reviewed_channels),
        "no_held_out_channel_over_the_size_limit": not (held & too_large),
        "every_country_keeps_a_training_channel": all(
            training_channels.get(country) for video, (channel, _, _) in videos.items()
            if not is_unknown_channel(channel) for country in video_countries[video]),
        "no_country_only_in_gold": {r["country"] for r in gold} <= {r["country"] for r in silver},
        "held_out_share_of_under_limit_videos_at_least_12_percent": all(
            100 * own_held[c] >= GOLD_CHANNEL_PERCENT * under_limit[c]
            for c, info in hold_info.items() if info["complete"]),
        "per_channel_cap_kept": all(
            n <= gold_info[f"{cont}|{pool}"]["per_channel_cap"] for (cont, pool, _), n in per_gold_channel.items()),
        "no_reviewed_video_in_gold": not any(r["video"] in reviewed for r in gold),
        "no_unknown_channel_in_lists": not any(r["video"] in unknown for r in (*gold, *silver, *pilot)),
        "no_video_in_two_splits": all(len(s) == 1 for s in splits_of_video.values()),
        "pilot_inside_full": all(index_of[r["frame"]] in full_set for r in pilot),
        "per_video_caps_kept": (describe(gold)["max_per_video"] <= GOLD_V2_VIDEO_CAP
                                and describe(silver)["max_per_video"] <= SILVER["silver_v2"][2]
                                and describe(pilot)["max_per_video"] <= SILVER["silver_pilot_v2"][2]),
    }
    if not all(checks.values()):
        raise SystemExit(f"checks failed: {checks}")

    with open(out / "gold_channels_v2.txt", "w", encoding="utf-8") as handle:
        handle.writelines(f"{channel}\n" for channel in sorted(held))
    # The same list where git tracks it, for the export's split (config key sampler.gold_channels).
    tracked = Path(__file__).resolve().parents[2] / "annotation_pipeline" / "configs" / "gold_channels_v2.txt"
    if out.resolve() == (Path(__file__).resolve().parents[2] / "dataset" / "lists").resolve():
        with open(tracked, "w", encoding="utf-8") as handle:
            handle.writelines(f"{channel}\n" for channel in sorted(held))
    write_csv(out / "gold_candidates_v2.csv", gold, COLUMNS_V2 + ["gold_pool"])
    write_csv(out / "silver_pilot_v2.csv", pilot, COLUMNS_V2)
    write_csv(out / "silver_v2.csv", silver, COLUMNS_V2)

    # Per-country table.
    meta = {}
    cand = Counter()
    cand_held = Counter()
    for f in frames:
        meta.setdefault(f["country"], (f["iso3"], f["continent"]))
        cand[f["country"]] += 1
        cand_held[f["country"]] += f["split"] == "test"
    lists = {"gold_test": [r for r in gold if r["gold_pool"] == "test"],
             "gold_dev": [r for r in gold if r["gold_pool"] == "dev"],
             "silver_pilot": pilot, "silver": silver}
    counts = {name: Counter(r["country"] for r in rows) for name, rows in lists.items()}
    nights = {name: Counter(r["country"] for r in rows if r["night"]) for name, rows in lists.items()}
    with open(out / "country_counts_v2.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["country", "iso3", "continent", "candidates", "candidates_held_out", "candidates_silver",
                         "gold_test", "gold_dev", "silver_pilot", "silver",
                         "night_gold_test", "night_gold_dev", "night_silver_pilot", "night_silver"])
        for c in sorted(cand, key=lambda c: (meta[c][1], c)):
            writer.writerow([c, meta[c][0], meta[c][1], cand[c], cand_held[c], n_cand.get(c, 0),
                             *(counts[name][c] for name in lists), *(nights[name][c] for name in lists)])

    in_gold = set(counts["gold_test"]) | set(counts["gold_dev"])
    summary = {
        "lists_version": 2,
        "mapping_sha256": hashlib.sha256(Path(args.mapping).read_bytes()).hexdigest(),
        "seed": SEED,
        "candidates": {
            "frames": len(frames),
            "videos": len(videos),
            "channels": len({channel for (channel, _, _) in videos.values() if not is_unknown_channel(channel)}),
            "countries": len(cand),
            "night_share": round(sum(f["night"] for f in frames) / len(frames), 4),
            "videos_without_channel": len(unknown),
            "frames_without_channel": sum(videos[v][2] for v in unknown),
            "per_split_frames": dict(sorted(Counter(f["split"] or "no channel" for f in frames).items())),
            "per_split_videos": dict(sorted(Counter(s or "no channel" for s in split_v.values()).items())),
            **stats,
        },
        "hold_out": {
            "percent": GOLD_CHANNEL_PERCENT,
            "size_limit_percent": GOLD_V2_SIZE_PERCENT,
            "quota": GOLD_V2_QUOTA,
            "per_country_limit_start": GOLD_V2_START_LIMIT,
            "per_channel_cap_start": {
                p: channel_cap(q, GOLD_V2_CHANNEL_CAP_PERCENT[p]) for p, q in GOLD_V2_QUOTA.items()},
            "channels": len(held),
            "channels_dev_pool": sum(1 for p in pool_of_channel.values() if p == "dev"),
            "channels_test_pool": sum(1 for p in pool_of_channel.values() if p == "test"),
            "videos": sum(1 for (channel, _, _) in videos.values() if channel in held),
            "reviewed_videos": len(reviewed),
            "reviewed_videos_not_in_mapping": sum(1 for v in reviewed if v not in videos),
            "channels_with_reviewed_videos": len(reviewed_channels),
            "per_continent": hold_info,
            "pool_of_channel": {channel: pool_of_channel[channel] for channel in sorted(pool_of_channel)},
        },
        "gold_candidates": describe_v2(gold),
        "gold_pool": {p: describe_v2(lists[f"gold_{p}"]) for p in ("test", "dev")},
        "gold_per_continent_and_pool": gold_info,
        "silver_pilot_v2": describe_v2(pilot),
        "silver_v2": describe_v2(silver),
        "silver_split_videos": dict(sorted(Counter(
            s for v, s in split_v.items() if s in ("train", "val")).items())),
        "countries_only_in_gold": sorted(c for c in in_gold if counts["silver"][c] == 0),
        "countries_only_in_silver": sorted(c for c in cand if c not in in_gold and counts["silver"][c] > 0),
        "countries_only_in_silver_because_of_the_last_channel_rule": sorted(
            {c for info in hold_info.values() for c in info["last_channel_countries"]} - in_gold),
        "countries_in_no_list": sorted(c for c in cand if c not in in_gold and counts["silver"][c] == 0),
        "walks_complete": {c: info["complete"] for c, info in hold_info.items()},
        "checks": checks,
        "notes": notes,
    }
    with open(out / "summary_v2.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
        handle.write("\n")
    print(json.dumps({k: summary[k] for k in ("candidates", "checks")}, indent=1))
    for continent, d in hold_info.items():
        print(continent, d)
    for key, d in gold_info.items():
        print(key, {k: d[k] for k in ("frames", "per_country_limit", "per_channel_cap", "largest_channel_share",
                                      "night", "countries", "channels")})
    for name in ("gold_candidates", "silver_pilot_v2", "silver_v2"):
        d = summary[name]
        print(name, d["frames"], "night", d["night_share"], d["per_continent"])
    print("only in gold:", summary["countries_only_in_gold"], "in no list:", summary["countries_in_no_list"])
    print("only in silver:", len(summary["countries_only_in_silver"]), "of which by the last-channel rule:",
          summary["countries_only_in_silver_because_of_the_last_channel_rule"])
    print(len(notes), "notes")


def read_reviewed(path):
    with open(path, encoding="utf-8") as handle:
        return {line.strip() for line in handle if line.strip()}


def main(argv=None):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lists-version", type=int, choices=(1, 2), default=2,
                        help="2: held-out channels (default); 1: the first lists, by video hash")
    parser.add_argument("--mapping", default=str(root / "mapping.csv"))
    parser.add_argument("--out", default=str(root / "dataset" / "lists"))
    parser.add_argument("--reviewed", default=str(root / "dataset" / "lists" / "reviewed_videos.txt"),
                        help="video IDs of the two reviewed CROWD sets, one per line")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reviewed = read_reviewed(args.reviewed)
    if args.lists_version == 1:
        run_v1(args, out, reviewed)
    else:
        run_v2(args, out, reviewed)


if __name__ == "__main__":
    main()
