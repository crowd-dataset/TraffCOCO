"""Splits of CROWD frames: by video (v1) and by held-out uploader channel (v2).

**v1, the export's current rule.** Same as the dataset export in ``main.py``
(``export_final_datasets``, the nested ``_split_for_image``): the SHA-256 of
the video ID, its first eight hex digits read as a fraction of 2**32
(``video_bucket``); below 0.8 is train, below 0.9 validation, otherwise test.

**v2, decided by Shadab on 2026-12-05.** 96% of the
v1 test videos come from an uploader channel that also has training videos,
so whole channels are held out instead (``select_gold_channels``). The rule
in one paragraph:

    Per continent, uploader channels are held out in a fixed pseudo-random
    order until the held-out channels can supply the gold candidates (600
    test and 100 development frames, at most 3 per video and 30 or 10 per
    channel) and hold at least 12% of the videos of the channels under the
    size limit. Never held out: a channel with more than 1% of the
    continent's videos, a channel with a video looked at during development,
    and a country's last training channel.

In detail:

1. A channel's home continent is the one with most of its videos (ties: more
   candidate frames, then the continent's name). Its size is its share of
   the videos filmed in its home continent.
2. Three kinds of channel are never held out; they stay in training:
   - a channel with more than 1% of the videos filmed in its home continent
     (no single uploader should dominate the test set, and holding out a
     very large channel costs the most training data);
   - a channel with a video of the two reviewed CROWD sets
     (``dataset/lists/reviewed_videos.txt``), whose material was looked at
     while the pipeline was built;
   - a channel that is the last training channel of a country: before a
     channel is held out, every country where it has a candidate video must
     keep another channel with a candidate video there that is not held out
     (so far in the walk). Channels with an unknown name do not count.
3. The walk takes the channels of each home continent (continents in
   alphabetical order) in the order of the SHA-256 of the channel name
   followed by ``|gold-pool``, skipping the channels of point 2. It ends when
   (a) the held-out channels hold at least 12% of the videos filmed in that
   continent by channels under the size limit (videos of larger channels
   count in neither part of the share) and (b) both Gold pools can supply
   their quotas within the caps, or when no channel that may be held out is
   left.
4. Gold pools by quota: the held-out channels, in the order of the SHA-256 of
   the name followed by ``|gold-dev``, go to the development pool until it can
   supply its quota (100 candidates); all others are the test pool (quota
   600). "Within the caps" means at most 3 frames per video and one channel
   giving at most 30 test (5% of 600) or 10 development (10% of 100) frames;
   the per-country limit is raised as far as needed, since
   holding out more channels cannot add countries to a continent.
5. Videos of held-out channels are ``test``, wherever they were filmed; all
   other videos are ``train`` when ``video_bucket`` is below 0.9 and ``val``
   otherwise (``split_of_video_v2``).

The held-out channels are listed in ``dataset/lists/gold_channels_v2.txt``
(``read_gold_channels``); their pools are in ``summary_v2.json``. Videos
whose channel is unknown (``None`` in the mapping) cannot be held out; the
sampling lists leave them out altogether.

The export in ``main.py`` uses v2 when the config key ``sampler.gold_channels``
names the held-out channel list (``annotation_pipeline/configs/gold_channels_v2.txt``):
``split_by_channel`` in ``annotation_pipeline/pipeline/frame_location.py`` is the
same rule as ``split_of_video_v2``. Without the key it uses v1.
"""

import hashlib
import re
from collections import Counter, defaultdict

# Same pattern as ``_VIDEO_FRAME_NAME_RE`` in main.py: an 11-character
# YouTube ID, the second, and an optional collision suffix.
VIDEO_FRAME_NAME_RE = re.compile(r"^([A-Za-z0-9_-]{11})_\d+(?:_\d+)?$")

SPLITS = ("train", "val", "test")

# v2. Percentages are compared in integer arithmetic, so that the rules do
# not depend on rounding.
GOLD_CHANNEL_PERCENT = 12        # held-out share of the videos of channels under the size limit, at least
GOLD_CHANNEL_SIZE_PERCENT = 1    # a channel above this share of its home continent's videos stays in training
GOLD_QUOTA = {"test": 600, "dev": 100}   # Gold candidates per continent and pool
GOLD_CHANNEL_CAP_PERCENT = {"test": 5, "dev": 10}  # one channel gives at most this share of a pool's quota
GOLD_VIDEO_CAP = 3               # Gold candidates per video
TRAIN_FRACTION_V2 = 0.9
UNKNOWN_CHANNELS = frozenset({"", "None", "none", "nan", "NaN"})


def video_of_frame(frame_name: str) -> str:
    """Return the video ID of a frame name such as ``<video id>_<second>``.

    A file extension is removed first. Names that do not match the pattern
    are returned unchanged, as the export does.
    """
    stem = frame_name.rsplit("/", 1)[-1]
    if "." in stem:
        stem = stem.rsplit(".", 1)[0]
    match = VIDEO_FRAME_NAME_RE.match(stem)
    return match.group(1) if match else stem


def video_bucket(video_id: str) -> float:
    """The export's hash fraction of a video ID, in [0, 1)."""
    digest = hashlib.sha256(video_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0x100000000


# ---------------------------------------------------------------------------
# v1
# ---------------------------------------------------------------------------

def split_of_video(video_id: str) -> str:
    """v1: return ``train``, ``val`` or ``test`` for a video ID (80/10/10)."""
    bucket = video_bucket(video_id)
    if bucket < 0.80:
        return "train"
    if bucket < 0.90:
        return "val"
    return "test"


def split_of_frame(frame_name: str) -> str:
    """v1: return the split of a frame, decided by its video."""
    return split_of_video(video_of_frame(frame_name))


def gold_pool_of_video(video_id: str) -> str:
    """v1: return ``dev`` or ``test``, the Gold pool of a test-split video.

    A video is in the development pool when the SHA-1 of its ID followed by
    the text ``gold`` is 0 modulo 6, and in the test pool otherwise, so that
    Gold-dev and Gold-test never share a video.
    """
    digest = hashlib.sha1((video_id + "gold").encode("utf-8")).hexdigest()
    return "dev" if int(digest, 16) % 6 == 0 else "test"


# ---------------------------------------------------------------------------
# v2
# ---------------------------------------------------------------------------

def is_unknown_channel(channel) -> bool:
    """True when the mapping gives no usable channel for a video."""
    return channel is None or str(channel).strip() in UNKNOWN_CHANNELS


def hold_out_key(channel: str) -> str:
    """Sort key of a channel in the hold-out order of its home continent."""
    return hashlib.sha256((channel + "|gold-pool").encode("utf-8")).hexdigest()


def dev_order_key(channel: str) -> str:
    """Sort key of a held-out channel in the order that fills the development pool."""
    return hashlib.sha256((channel + "|gold-dev").encode("utf-8")).hexdigest()


def channel_cap(quota: int, percent: int) -> int:
    """Starting per-channel cap of a pool: ``percent`` per cent of its quota, at least 1."""
    return max(1, quota * percent // 100)


def assign_pools(channels, available, quotas=GOLD_QUOTA, cap_percent=GOLD_CHANNEL_CAP_PERCENT):
    """Split held-out channels into the Gold pools; return ``{channel: "dev" or "test"}``.

    In ``dev_order_key`` order, channels go to the development pool until it
    can supply its quota with at most ``channel_cap`` frames from each
    channel; all other channels form the test pool. ``available`` gives each
    channel's candidate frames within the per-video cap; ``cap_percent`` the
    cap of each pool as a share of its quota.
    """
    cap = channel_cap(quotas["dev"], cap_percent["dev"])
    pools = {}
    supply = 0
    for channel in sorted(channels, key=dev_order_key):
        if supply < quotas["dev"]:
            pools[channel] = "dev"
            supply += min(cap, available.get(channel, 0))
        else:
            pools[channel] = "test"
    return pools


def pool_supply(pools, available, pool, quotas=GOLD_QUOTA, cap_percent=GOLD_CHANNEL_CAP_PERCENT):
    """Frames a pool can supply with at most ``channel_cap`` frames from each channel."""
    cap = channel_cap(quotas[pool], cap_percent[pool])
    return sum(min(cap, available.get(channel, 0)) for channel, p in pools.items() if p == pool)


def split_of_video_v2(video_id: str, channel, gold_channels) -> str:
    """v2: ``test`` for a video of a held-out channel, else ``train`` or ``val``."""
    if not is_unknown_channel(channel) and channel in gold_channels:
        return "test"
    return "train" if video_bucket(video_id) < TRAIN_FRACTION_V2 else "val"


def home_continents(videos):
    """Return ``{channel: home continent}``.

    ``videos`` maps a video ID to ``(channel, continent, candidate frames)``.
    The home continent has most of the channel's videos; ties go to the
    continent with more candidate frames, then to the first name.
    """
    n_videos = defaultdict(Counter)
    n_frames = defaultdict(Counter)
    for channel, continent, frames in videos.values():
        if is_unknown_channel(channel):
            continue
        n_videos[channel][continent] += 1
        n_frames[channel][continent] += frames
    return {
        channel: min(counts, key=lambda c: (-counts[c], -n_frames[channel][c], c))
        for channel, counts in n_videos.items()
    }


def select_gold_channels(videos, reviewed_channels=frozenset(), video_countries=None, percent=GOLD_CHANNEL_PERCENT,
                         size_percent=GOLD_CHANNEL_SIZE_PERCENT, quotas=GOLD_QUOTA,
                         cap_percent=GOLD_CHANNEL_CAP_PERCENT, video_cap=GOLD_VIDEO_CAP):
    """Return ``{held-out channel: pool}`` and, per home continent, how the walk went.

    ``videos`` maps a video ID to ``(channel, continent, candidate frames)``;
    ``reviewed_channels`` holds the channels with a reviewed video;
    ``video_countries`` maps a video ID to the countries where it has
    candidate frames (without it, no channel counts as a country's last
    training channel). The rule is in the module docstring. Only a channel's
    videos filmed in its home continent count for that continent's share and
    pools. The continents are walked in alphabetical order, and the check for
    a country's last training channel uses the state of the walk so far.
    """
    home = home_continents(videos)
    total = Counter()      # videos with a known channel, per continent where filmed
    own = Counter()        # a channel's videos filmed in its home continent
    available = Counter()  # its candidate frames there, at most video_cap per video
    for channel, continent, frames in videos.values():
        if is_unknown_channel(channel):
            continue
        total[continent] += 1
        if home[channel] == continent:
            own[channel] += 1
            available[channel] += min(video_cap, frames)
    too_large = {ch for ch in own if 100 * own[ch] > size_percent * total[home[ch]]}
    under_limit = Counter(continent for channel, continent, _ in videos.values()
                          if not is_unknown_channel(channel) and channel not in too_large)
    # Per country, the channels with a candidate video there that are still in training.
    countries_of = defaultdict(set)
    for video, (channel, _, _) in videos.items():
        if not is_unknown_channel(channel):
            countries_of[channel].update((video_countries or {}).get(video, ()))
    in_training = Counter(country for countries in countries_of.values() for country in countries)

    def complete(held, n_held, continent):
        if 100 * n_held < percent * under_limit[continent]:
            return False
        pools = assign_pools(held, available, quotas, cap_percent)
        return all(pool_supply(pools, available, p, quotas, cap_percent) >= q for p, q in quotas.items())

    pool_of = {}
    info = {}
    for continent in sorted(total):
        order = sorted((ch for ch, h in home.items() if h == continent), key=hold_out_key)
        reviewed = {ch for ch in order if ch in reviewed_channels}
        held, n_held = [], 0
        skipped = {"size": [], "reviewed": [], "last_channel": []}
        last_countries = set()
        for channel in order:
            if complete(held, n_held, continent):
                break
            if channel in too_large:
                skipped["size"].append(channel)
                continue
            if channel in reviewed:
                skipped["reviewed"].append(channel)
                continue
            last = [country for country in countries_of[channel] if in_training[country] <= 1]
            if last:
                skipped["last_channel"].append(channel)
                last_countries.update(last)
                continue
            held.append(channel)
            n_held += own[channel]
            for country in countries_of[channel]:
                in_training[country] -= 1
        pools = assign_pools(held, available, quotas, cap_percent)
        pool_of.update(pools)
        large_here = [ch for ch in order if ch in too_large]
        info[continent] = {
            "videos": total[continent],
            "under_limit_videos": under_limit[continent],
            "home_channels": len(order),
            "too_large_channels": len(large_here),
            "too_large_videos": sum(own[ch] for ch in large_here),
            "reviewed_channels": len(reviewed),
            "reviewed_channels_skipped": sorted(skipped["reviewed"]),
            "too_large_channels_skipped": len(skipped["size"]),
            "last_channel_skipped": sorted(skipped["last_channel"]),
            "last_channel_countries": sorted(last_countries),
            "held_out_home_channels": len(held),
            "held_out_dev_channels": sum(1 for p in pools.values() if p == "dev"),
            "held_out_test_channels": sum(1 for p in pools.values() if p == "test"),
            "held_out_own_videos": n_held,
            "held_out_share_of_under_limit_videos": round(n_held / max(1, under_limit[continent]), 4),
            "supply_within_start_caps": {p: pool_supply(pools, available, p, quotas, cap_percent) for p in quotas},
            "complete": complete(held, n_held, continent),
        }
    return pool_of, info


def read_gold_channels(path) -> set:
    """Read a held-out channel list (one channel per line)."""
    with open(path, encoding="utf-8") as handle:
        return {line.strip() for line in handle if line.strip() and not line.startswith("#")}
