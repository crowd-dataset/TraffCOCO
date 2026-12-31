"""Tests of the split rules in tools/sampling/split.py (lists v1 and v2)."""

import hashlib
import random
from collections import Counter
from pathlib import Path

import pytest

from tools.sampling import split as S

ROOT = Path(__file__).resolve().parents[3]


def video_ids(n, seed=0):
    rng = random.Random(seed)
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
    return ["".join(rng.choice(alphabet) for _ in range(11)) for _ in range(n)]


def reference_bucket(video_id):
    return int(hashlib.sha256(video_id.encode("utf-8")).hexdigest()[:8], 16) / 0x100000000


def test_v1_split_is_the_export_rule():
    for video in video_ids(3000):
        bucket = reference_bucket(video)
        want = "train" if bucket < 0.8 else "val" if bucket < 0.9 else "test"
        assert S.video_bucket(video) == bucket
        assert S.split_of_video(video) == want


def test_v1_split_shares():
    counts = Counter(S.split_of_video(v) for v in video_ids(20000, seed=1))
    assert 0.78 < counts["train"] / 20000 < 0.82
    assert 0.09 < counts["val"] / 20000 < 0.11
    assert 0.09 < counts["test"] / 20000 < 0.11


def test_export_in_main_still_uses_the_same_rule():
    # If this fails, the export's split changed: change split.py with it.
    source = (ROOT / "main.py").read_text(encoding="utf-8")
    body = source[source.index("def _split_for_image"):][:1200]
    for token in ("hashlib.sha256(", "int(digest[:8], 16) / 0x100000000", "bucket < 0.80", "bucket < 0.90"):
        assert token in body
    # rule v2, used when sampler.gold_channels is set: main.py calls split_by_channel
    assert "return split_by_channel(group, bucket, frame_locations, gold_channels)" in body
    assert S.VIDEO_FRAME_NAME_RE.pattern in source


def test_export_split_by_channel_equals_split_of_video_v2(tmp_path):
    from annotation_pipeline.pipeline.frame_location import FrameLocations, UNKNOWN_CHANNELS, split_by_channel

    assert UNKNOWN_CHANNELS == S.UNKNOWN_CHANNELS
    videos = video_ids(400, seed=5)
    channels = [("UCheld" if i % 7 == 0 else "UCother%d" % (i % 3)) if i % 11 else "None"
                for i in range(len(videos))]
    (tmp_path / "mapping.csv").write_text(
        "id,locality,country,continent,videos,time_of_day,start_time,end_time,channel\n"
        + "".join(f'{i},X,Y,Z,"[{v}]","[[0]]","[[0]]","[[9]]","[{c}]"\n'
                  for i, (v, c) in enumerate(zip(videos, channels))),
        encoding="utf-8")
    locations = FrameLocations(tmp_path / "mapping.csv")
    held = {"UCheld"}
    for video, channel in zip(videos, channels):
        want = S.split_of_video_v2(video, channel, held)
        assert split_by_channel(video, S.video_bucket(video), locations, held) == want


def test_load_split_channels_fails_early(tmp_path):
    from annotation_pipeline.pipeline.frame_location import load_split_channels

    mapping = tmp_path / "mapping.csv"
    mapping.write_text('id,videos,time_of_day,start_time,end_time\n1,"[abcdefghijk]","[[0]]","[[0]]","[[9]]"\n',
                       encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load_split_channels(tmp_path / "missing.txt", mapping)
    (tmp_path / "empty.txt").write_text("# none\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_split_channels(tmp_path / "empty.txt", mapping)
    (tmp_path / "held.txt").write_text("UCheld\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_split_channels(tmp_path / "held.txt", mapping)


@pytest.mark.parametrize("name, video", [
    ("abcdefghijk_120.png", "abcdefghijk"),
    ("abc-efg_ijk_5_2", "abc-efg_ijk"),
    ("frames/abcdefghi_1_377.jpg", "abcdefghi_1"),
    ("not_a_frame", "not_a_frame"),
])
def test_video_of_frame(name, video):
    assert S.video_of_frame(name) == video
    assert S.split_of_frame(name) == S.split_of_video(video)


def test_channel_caps_start_at_30_test_and_10_development():
    caps = {p: S.channel_cap(q, S.GOLD_CHANNEL_CAP_PERCENT[p]) for p, q in S.GOLD_QUOTA.items()}
    assert caps == {"test": 30, "dev": 10}
    assert S.channel_cap(10, 5) == 1


def test_assign_pools_fills_the_development_pool_first_in_dev_order():
    channels = [f"UC{k}" for k in range(60)]
    available = {ch: k % 4 for k, ch in enumerate(channels)}  # some channels offer nothing
    quotas = {"test": 60, "dev": 20}
    pools = S.assign_pools(channels, available, quotas)
    order = sorted(channels, key=S.dev_order_key)
    assert order == sorted(channels, key=lambda c: hashlib.sha256((c + "|gold-dev").encode()).hexdigest())
    dev = [ch for ch in order if pools[ch] == "dev"]
    assert dev == order[:len(dev)]
    cap = S.channel_cap(quotas["dev"], S.GOLD_CHANNEL_CAP_PERCENT["dev"])
    assert cap == 2
    assert sum(min(cap, available[c]) for c in dev) >= 20 > sum(min(cap, available[c]) for c in dev[:-1])
    assert S.pool_supply(pools, available, "dev", quotas) >= 20
    assert set(pools) == set(channels)


def test_split_of_video_v2():
    held = {"UCheld"}
    for video in video_ids(2000, seed=3):
        assert S.split_of_video_v2(video, "UCheld", held) == "test"
        assert S.split_of_video_v2(video, "UCother", held) == ("train" if reference_bucket(video) < 0.9 else "val")
        # A video without a known channel is never held out.
        assert S.split_of_video_v2(video, "None", {"None"}) != "test"


def synthetic_videos(seed=4):
    """``{video: (channel, continent, frames)}``: per continent six large channels and many small ones,
    some of which also film on another continent."""
    rng = random.Random(seed)
    videos = {}
    ids = iter(video_ids(20000, seed=seed))
    for continent in ("Africa", "Asia", "Europe"):
        for k in range(200):
            channel = f"UC-{continent}-{k}"
            for _ in range(rng.randint(20, 40) if k < 6 else rng.choice([1, 1, 1, 2, 2, 3])):
                where = continent if rng.random() < 0.95 else rng.choice(["Africa", "Asia", "Europe"])
                videos[next(ids)] = (channel, where, rng.randint(1, 50))
    videos[next(ids)] = ("None", "Asia", 10)
    return videos


def test_select_gold_channels_follows_the_walk():
    videos = synthetic_videos()
    quotas = {"test": 60, "dev": 20}
    reviewed = {"UC-Africa-7", "UC-Asia-8", "UC-Asia-9", "UC-Europe-10", "UC-Europe-0"}
    pool_of, info = S.select_gold_channels(videos, reviewed, quotas=quotas)
    held = set(pool_of)
    home = S.home_continents(videos)
    assert "None" not in held and "None" not in home
    known = [(ch, cont, n) for ch, cont, n in videos.values() if not S.is_unknown_channel(ch)]
    total = Counter(cont for _, cont, _ in known)
    own = Counter(ch for ch, cont, _ in known if cont == home[ch])
    too_large = {ch for ch in own if 100 * own[ch] > S.GOLD_CHANNEL_SIZE_PERCENT * total[home[ch]]}
    under_limit = Counter(cont for ch, cont, _ in known if ch not in too_large)
    available = Counter()
    for ch, cont, n in known:
        if cont == home[ch]:
            available[ch] += min(S.GOLD_VIDEO_CAP, n)

    def complete(channels, continent):
        pools = S.assign_pools(channels, available, quotas)
        return (100 * sum(own[c] for c in channels) >= S.GOLD_CHANNEL_PERCENT * under_limit[continent]
                and all(S.pool_supply(pools, available, p, quotas) >= q for p, q in quotas.items()))

    for continent in total:
        order = sorted((ch for ch, h in home.items() if h == continent), key=S.hold_out_key)
        eligible = [ch for ch in order if ch not in too_large and ch not in reviewed]
        taken = [ch for ch in order if ch in held]
        # The size limit and the reviewed channels keep the large channels out ...
        assert info[continent]["too_large_channels"] >= 5
        assert info[continent]["under_limit_videos"] == under_limit[continent] < total[continent]
        assert not set(taken) & too_large
        assert not set(taken) & reviewed
        # ... the others are taken in hash order, and the walk stops as soon as it is complete.
        assert taken == eligible[:len(taken)]
        assert complete(taken, continent) and not complete(taken[:-1], continent)
        assert {ch: pool_of[ch] for ch in taken} == S.assign_pools(taken, available, quotas)
        assert info[continent]["complete"] and info[continent]["held_out_home_channels"] == len(taken)
    # Whole channels: every video of a held-out channel is held out, wherever it was filmed.
    for ch, cont, _ in known:
        assert (S.split_of_video_v2("abcdefghijk", ch, held) == "test") == (ch in held)


def test_twelve_percent_counts_only_the_videos_of_channels_under_the_size_limit():
    # Two large channels (40 videos each) and 60 one-video channels, all in one country.
    videos, countries = {}, {}
    ids = iter(video_ids(200, seed=5))
    for channel, n in [("UCbig1", 40), ("UCbig2", 40)] + [(f"UCsmall{k}", 1) for k in range(60)]:
        for _ in range(n):
            video = next(ids)
            videos[video] = (channel, "Oceania", 10)
            countries[video] = {"S"}
    pool_of, info = S.select_gold_channels(videos, video_countries=countries, quotas={"test": 3, "dev": 1})
    # 12% of the 60 videos of small channels is 7.2, so 8 one-video channels; 12% of all 140 would be 17.
    assert info["Oceania"]["under_limit_videos"] == 60 and info["Oceania"]["too_large_channels"] == 2
    assert len(pool_of) == 8 and not {"UCbig1", "UCbig2"} & set(pool_of)
    assert info["Oceania"]["held_out_share_of_under_limit_videos"] >= 0.12


def named(prefix, other, before):
    """A channel name that comes before (or after) ``other`` in the hold-out order."""
    key = S.hold_out_key(other)
    return next(c for c in (f"{prefix}{k}" for k in range(1000)) if (S.hold_out_key(c) < key) == before)


def test_a_countrys_last_training_channel_is_never_held_out():
    # One continent; quotas no walk can reach, so every channel is considered, in hold-out order.
    a2 = named("UCa2-", "UCab", before=False)  # A has UCab and a2; B has only UCab
    c2 = named("UCc2-", "UCcd", before=True)   # UCcd films in C and D; c2 (C) goes before it
    d2 = named("UCd2-", "UCcd", before=False)  # d2 (D) goes after it
    plan = [("UCab", "A"), ("UCab", "B"), (a2, "A"), ("UCcd", "C"), ("UCcd", "D"), (c2, "C"), (d2, "D"),
            ("UCsolo", "Solo")]                # Solo has one channel
    videos = {f"v{k:010d}": (channel, "Europe", 10) for k, (channel, _) in enumerate(plan)}
    countries = {f"v{k:010d}": {country} for k, (_, country) in enumerate(plan)}
    pool_of, info = S.select_gold_channels(videos, video_countries=countries, size_percent=100,
                                           quotas={"test": 10 ** 6, "dev": 10 ** 6})
    held, info = set(pool_of), info["Europe"]
    # A one-channel country keeps its channel.
    assert "UCsolo" not in held
    # A channel filming in two countries stays when it is the last one for either: UCab is B's only channel.
    assert "UCab" not in held and a2 in held
    # c2 is held out first; UCcd is then the last channel left in C and stays; D keeps UCcd, so d2 can go.
    assert c2 in held and "UCcd" not in held and d2 in held
    assert info["last_channel_skipped"] == sorted(["UCab", "UCcd", "UCsolo"])
    assert info["last_channel_countries"] == ["B", "C", "Solo"]


def test_home_continent_ties_go_to_more_frames_then_name():
    videos = {"a" * 11: ("UCx", "Europe", 5), "b" * 11: ("UCx", "Asia", 9),
              "c" * 11: ("UCy", "Europe", 5), "d" * 11: ("UCy", "Asia", 5)}
    assert S.home_continents(videos) == {"UCx": "Asia", "UCy": "Asia"}


def test_read_gold_channels(tmp_path):
    path = tmp_path / "gold_channels.txt"
    path.write_text("UCa\n\nUCb\n", encoding="utf-8")
    assert S.read_gold_channels(path) == {"UCa", "UCb"}
