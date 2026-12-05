"""Tests of tools/sampling/make_lists.py on a small synthetic mapping (task A2, lists v2)."""

import csv
import hashlib
import json
import random
from collections import Counter

import pytest

from tools.sampling import make_lists as M
from tools.sampling import split as S

CONTINENTS = {"Europe": ["Aland", "Belgia", "Cortia"], "Asia": ["Dorna", "Esha", "Fanor"],
              "Africa": ["Gabu", "Hirta", "Ilo"]}
QUOTA = {"test": 60, "dev": 20}  # per-channel caps 3 and 1


def write_mapping(path):
    """Write a mapping like CROWD's: per continent six large channels (two per country) that hold half
    of the videos, 150 small channels, and one country ("Solo") with one small channel.

    Solo's channel comes before every other channel in the hold-out order, so
    the walk meets it first; as Solo's last training channel it must stay in
    training, and Solo must end up only in Silver.
    """
    rng = random.Random(7)
    rows = []
    n_video = 0

    def new_video():
        nonlocal n_video
        n_video += 1
        return f"v{n_video:010d}"

    plan = []  # (continent, country, channel, n videos)
    for continent, countries in CONTINENTS.items():
        for k in range(156):
            n = rng.randint(30, 45) if k < 6 else rng.choice([1, 1, 2])
            plan.append((continent, countries[k % 3], f"UC{continent[:2]}{k:03d}", n))
    first_key = min(S.hold_out_key(channel) for _, _, channel, _ in plan)
    solo_channel = next(c for c in (f"UCsolo{k}" for k in range(10000)) if S.hold_out_key(c) < first_key)
    plan.append(("Europe", "Solo", solo_channel, 2))
    by_locality = {}
    for continent, country, channel, n in plan:
        for _ in range(n):
            where = (continent, country)
            if rng.random() < 0.05 and country != "Solo":  # a channel that also films on another continent
                other = rng.choice(sorted(CONTINENTS))
                where = (other, CONTINENTS[other][0])
            night = int(rng.random() < 0.25)
            length = rng.choice([200, 400, 900])
            by_locality.setdefault(where, []).append((new_video(), channel, night, length))
    by_locality.setdefault(("Asia", "Dorna"), []).append((new_video(), "None", 0, 400))
    for i, ((continent, country), videos) in enumerate(sorted(by_locality.items())):
        rows.append({
            "id": i + 1, "locality": f"{country} City", "country": country, "iso3": country[:3].upper(),
            "continent": continent,
            "videos": "[" + ",".join(v for v, _, _, _ in videos) + "]",
            "time_of_day": "[" + ",".join(f"[{n}]" for _, _, n, _ in videos) + "]",
            "start_time": "[" + ",".join("[0]" for _ in videos) + "]",
            "end_time": "[" + ",".join(f"[{length}]" for _, _, _, length in videos) + "]",
            "vehicle_type": "[" + ",".join("0" for _ in videos) + "]",
            "channel": "[" + ",".join(c for _, c, _, _ in videos) + "]",
        })
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return solo_channel


def read(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def videos_of(mapping):
    """``{video: (channel, continent, candidate frames)}`` and the frames of each video, from the mapping."""
    frames, _ = M.build_candidates(mapping)
    videos = {}
    for f in frames:
        channel, continent, n = videos.get(f["video"], (f["channel"], f["continent"], 0))
        videos[f["video"]] = (channel, continent, n + 1)
    return videos


@pytest.fixture
def small_lists(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "GOLD_V2_QUOTA", dict(QUOTA))
    monkeypatch.setattr(M, "GOLD_V2_START_LIMIT", {"test": 3, "dev": 1})
    monkeypatch.setitem(M.SILVER, "silver_v2", (600, 20, 6))
    monkeypatch.setitem(M.SILVER, "silver_pilot_v2", (120, 4, 2))
    mapping = tmp_path / "mapping.csv"
    solo = write_mapping(mapping)
    reviewed = tmp_path / "reviewed.txt"
    videos = [v for r in read(mapping) if r["country"] != "Solo" for v in M.parse_ids(r["videos"])]
    reviewed.write_text("\n".join(videos[::25]) + "\n", encoding="utf-8")

    def run(name):
        out = tmp_path / name
        M.main(["--mapping", str(mapping), "--out", str(out), "--reviewed", str(reviewed)])
        return out

    return run, mapping, reviewed, solo


def test_v2_lists_keep_channels_apart(small_lists):
    run, mapping, reviewed, solo = small_lists
    out = run("a")
    gold = read(out / "gold_candidates_v2.csv")
    silver = read(out / "silver_v2.csv")
    pilot = read(out / "silver_pilot_v2.csv")
    held = S.read_gold_channels(out / "gold_channels_v2.txt")
    summary = json.loads((out / "summary_v2.json").read_text(encoding="utf-8"))
    reviewed_videos = set(reviewed.read_text(encoding="utf-8").split())
    assert gold and silver and pilot

    silver_channels = {r["channel"] for r in silver + pilot}
    assert not held & silver_channels
    assert {r["channel"] for r in gold} <= held
    dev = {r["channel"] for r in gold if r["gold_pool"] == "dev"}
    test = {r["channel"] for r in gold if r["gold_pool"] == "test"}
    assert dev and test and not dev & test
    assert all(r["gold_pool"] == summary["hold_out"]["pool_of_channel"][r["channel"]] for r in gold)
    assert not any(r["video"] in reviewed_videos for r in gold)
    assert {r["frame"] for r in pilot} <= {r["frame"] for r in silver}
    assert all(r["split"] == "test" for r in gold)
    assert all(r["split"] == ("train" if S.video_bucket(r["video"]) < 0.9 else "val") for r in silver)
    assert all(r["licence"] == "" and r["channel"].startswith("UC") for r in gold + silver + pilot)
    assert max(Counter(r["video"] for r in gold).values()) <= 3
    assert all(summary["checks"].values())
    # Solo's one channel comes first in the hold-out order but is Solo's last training channel.
    assert solo not in held
    assert summary["hold_out"]["per_continent"]["Europe"]["last_channel_skipped"] == [solo]
    assert summary["countries_only_in_gold"] == [] and summary["countries_in_no_list"] == []
    assert "Solo" in summary["countries_only_in_silver_because_of_the_last_channel_rule"]
    assert "Solo" in {r["country"] for r in silver} - {r["country"] for r in gold}
    for info in summary["hold_out"]["per_continent"].values():
        assert info["held_out_share_of_under_limit_videos"] >= 0.12


def test_v2_size_limit_and_reviewed_channels(small_lists):
    run, mapping, reviewed, _ = small_lists
    out = run("a")
    held = S.read_gold_channels(out / "gold_channels_v2.txt")
    videos = videos_of(mapping)
    home = S.home_continents(videos)
    total = Counter(cont for ch, cont, _ in videos.values() if not S.is_unknown_channel(ch))
    own = Counter(ch for ch, cont, _ in videos.values() if not S.is_unknown_channel(ch) and cont == home[ch])
    too_large = {ch for ch in own if 100 * own[ch] > S.GOLD_CHANNEL_SIZE_PERCENT * total[home[ch]]}
    assert len(too_large) >= 18  # the six large channels of each continent
    assert not held & too_large
    reviewed_channels = {videos[v][0] for v in reviewed.read_text(encoding="utf-8").split()}
    assert reviewed_channels - too_large
    assert not held & reviewed_channels


def test_v2_per_channel_cap(small_lists):
    run, *_ = small_lists
    out = run("a")
    gold = read(out / "gold_candidates_v2.csv")
    summary = json.loads((out / "summary_v2.json").read_text(encoding="utf-8"))
    per_channel = Counter((r["continent"], r["gold_pool"], r["channel"]) for r in gold)
    for (continent, pool, _), n in per_channel.items():
        info = summary["gold_per_continent_and_pool"][f"{continent}|{pool}"]
        # The walk held out enough channels, so the cap never had to be raised: 3 (5% of 60), 2 (10% of 20).
        assert info["per_channel_cap"] == S.channel_cap(QUOTA[pool], S.GOLD_CHANNEL_CAP_PERCENT[pool])
        assert n <= info["per_channel_cap"]


def old_rule_dev_supply(videos, reviewed_videos):
    """Development candidates per continent under the first v2 rule: hash order until 12%, a fixed sixth."""
    home = S.home_continents(videos)
    total = Counter(cont for ch, cont, _ in videos.values() if not S.is_unknown_channel(ch))
    own = Counter(ch for ch, cont, _ in videos.values() if not S.is_unknown_channel(ch) and cont == home[ch])
    held = set()
    for continent in total:
        n_held = 0
        for ch in sorted((ch for ch, h in home.items() if h == continent), key=S.hold_out_key):
            if 100 * n_held >= 12 * total[continent]:
                break
            held.add(ch)
            n_held += own[ch]
    dev = {ch for ch in held if int(hashlib.sha256((ch + "|gold-dev").encode()).hexdigest(), 16) % 6 == 0}
    supply = Counter()
    for video, (ch, cont, n) in videos.items():
        if ch in dev and video not in reviewed_videos:
            supply[cont] += min(3, n)
    return {cont: min(QUOTA["dev"], supply[cont]) for cont in total}


def test_v2_development_quota_met_where_the_old_rule_fell_short(small_lists):
    run, mapping, reviewed, _ = small_lists
    old = old_rule_dev_supply(videos_of(mapping), set(reviewed.read_text(encoding="utf-8").split()))
    assert any(n < QUOTA["dev"] for n in old.values()), old
    summary = json.loads((run("a") / "summary_v2.json").read_text(encoding="utf-8"))
    for continent in CONTINENTS:
        for pool, quota in QUOTA.items():
            info = summary["gold_per_continent_and_pool"][f"{continent}|{pool}"]
            assert info["reached"] and info["frames"] == quota


def test_v2_lists_are_reproducible(small_lists):
    run, *_ = small_lists
    a, b = run("a"), run("b")
    names = sorted(p.name for p in a.iterdir())
    assert names == sorted(p.name for p in b.iterdir())
    for name in names:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_v1_still_runs(small_lists, tmp_path, monkeypatch):
    _, mapping, reviewed, _ = small_lists
    monkeypatch.setitem(M.SILVER, "silver_v1", (600, 20, 6))
    monkeypatch.setitem(M.SILVER, "silver_pilot_v1", (120, 4, 2))
    out = tmp_path / "v1"
    M.main(["--lists-version", "1", "--mapping", str(mapping), "--out", str(out), "--reviewed", str(reviewed)])
    gold = read(out / "gold_candidates_v1.csv")
    assert gold and all(r["split"] == "test" == S.split_of_video(r["video"]) for r in gold)
    assert "channel" not in gold[0]


def synthetic_frames():
    frames = []
    by_country = {"A": [], "B": [], "C": []}
    sizes = {"A": (50, 2), "B": (2, 3), "C": (1, 3)}  # videos, frames per video
    for country, (n_videos, per_video) in sizes.items():
        for v in range(n_videos):
            for s in range(per_video):
                by_country[country].append(len(frames))
                frames.append({"frame": f"{country}{v:010d}_{s}", "video": f"{country}{v:010d}",
                               "channel": f"UC{country}{v % 4}", "country": country, "night": int(s == 0)})
    return frames, by_country


def test_per_country_limit_is_raised_only_as_far_as_needed():
    frames, by_country = synthetic_frames()
    # A offers 100 frames, B 6 and C 3: a quota of 30 needs a limit of 21.
    got, _, limit, cap, reached = M.gold_for_group(frames, by_country, 30, 2, 1000, "t")
    assert (len(got), limit, cap, reached) == (30, 21, 1000, True)
    got, _, limit, cap, reached = M.gold_for_group(frames, by_country, 200, 2, 1000, "t")
    assert (len(got), reached) == (109, False)


def test_per_channel_cap_is_kept_smallest_first():
    frames, by_country = synthetic_frames()
    # Channels offer 26, 26, 24, 24 (A), 3, 3 (B) and 3 (C) frames. A cap of 5 allows 29 < 30,
    # so the cap goes to 6 (33); then the per-country limit goes to 21 (A 21, B 6, C 3).
    got, _, limit, cap, reached = M.gold_for_group(frames, by_country, 30, 2, 5, "t")
    assert (len(got), limit, cap, reached) == (30, 21, 6, True)
    assert max(Counter(frames[i]["channel"] for i in got).values()) <= 6
