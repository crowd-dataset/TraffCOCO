"""
Where a CROWD frame was filmed, from ``mapping.csv``.

Frames are named ``<video_id>_<second>.png`` (frame-extractor.py). A row of
mapping.csv is one city; its ``videos`` list names the videos filmed there
and ``start_time`` / ``end_time`` give, per video, the ranges (in seconds)
that belong to that city. A video can pass through several cities, so the
second picks the row whose range holds it.

``FrameLocations(path).lookup("abc_75.png")`` returns the video id, the
second, city, state, country, ISO3 code, continent and day/night of the
frame, or ``None`` when the name or the video is not in the mapping
(e.g. Mapillary Vistas images).
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

_FRAME = re.compile(r"^(?P<video>.+)_(?P<second>\d+)$")
TIME_OF_DAY = {0: "day", 1: "night"}


def _list(value: str) -> list:
    """Parse a bracketed mapping.csv cell; unquoted ids become strings."""
    text = (value or "").strip()
    if not text or text == "[]":
        return []
    try:
        return json.loads(text)
    except ValueError:
        return [v.strip() for v in text.strip("[]").split(",") if v.strip()]


def _at(values: list, index: int) -> Any:
    return values[index] if index < len(values) else None


def _ranges(starts: Any, ends: Any) -> list[tuple[int, int]]:
    starts = starts if isinstance(starts, list) else [starts]
    ends = ends if isinstance(ends, list) else [ends]
    out = []
    for s, e in zip(starts, ends):
        try:
            out.append((int(s), int(e)))
        except (TypeError, ValueError):
            continue
    return out


def parse_frame_name(file_name: str) -> tuple[str, int] | None:
    """``"-3pa_-mGghI_75.png"`` -> ``("-3pa_-mGghI", 75)``."""
    match = _FRAME.match(Path(file_name).stem)
    if not match:
        return None
    return match["video"], int(match["second"])


class FrameLocations:
    """Video id -> the mapping.csv cities (with their time ranges) it was filmed in."""

    def __init__(self, mapping_csv: str | Path):
        self.by_video: dict[str, list[dict[str, Any]]] = {}
        # Uploader channel of each video (mapping.csv's ``channel`` list, parallel to ``videos``), for the export's
        # split by held-out channel (tools/sampling/split.py, rule v2).
        self.channel_of: dict[str, str] = {}
        with open(mapping_csv, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                videos = _list(row.get("videos", ""))
                starts, ends = _list(row.get("start_time", "")), _list(row.get("end_time", ""))
                times = _list(row.get("time_of_day", ""))
                channels = _list(row.get("channel", ""))
                place = {
                    "city": row.get("locality") or None,
                    "state": row.get("state") or None,
                    "country": row.get("country") or None,
                    "iso3": row.get("iso3") or None,
                    "continent": row.get("continent") or None,
                }
                for i, video in enumerate(videos):
                    channel = _at(channels, i) if len(channels) == len(videos) else None
                    if channel is not None:
                        self.channel_of.setdefault(str(video), str(channel))
                    ranges = _ranges(_at(starts, i), _at(ends, i))
                    day_night = _at(times, i)
                    day_night = day_night if isinstance(day_night, list) else [day_night]
                    self.by_video.setdefault(str(video), []).append(
                        {"place": place, "ranges": ranges, "time_of_day": day_night}
                    )

    def lookup(self, file_name: str) -> dict[str, Any] | None:
        parsed = parse_frame_name(file_name)
        if not parsed or parsed[0] not in self.by_video:
            return None
        video, second = parsed
        entries = self.by_video[video]
        for entry in entries:
            for k, (start, end) in enumerate(entry["ranges"]):
                if start <= second <= end:
                    return self._record(video, second, entry, k)
        if len(entries) == 1:
            # One city only: the frame belongs to it even outside the listed ranges.
            return self._record(video, second, entries[0], None)
        record: dict[str, Any] = {"video_id": video, "second": second}
        for key in ("country", "iso3", "continent", "state"):
            # Several cities, none whose range holds the second: keep what they share.
            values = {e["place"][key] for e in entries}
            if len(values) == 1:
                record[key] = values.pop()
        return record

    @staticmethod
    def _record(video: str, second: int, entry: dict[str, Any], range_index: int | None) -> dict[str, Any]:
        record = {"video_id": video, "second": second, **entry["place"]}
        if range_index is not None:
            code = _at(entry["time_of_day"], range_index)
            if code in TIME_OF_DAY:
                record["time_of_day"] = TIME_OF_DAY[code]
        return record


UNKNOWN_CHANNELS = frozenset({"", "None", "none", "nan", "NaN"})


def load_split_channels(gold_channels_path: str | Path, mapping_csv: str | Path,
                        root: str | Path | None = None) -> tuple[set[str], "FrameLocations"]:
    """The held-out channel list and the mapping, for the export's split by channel (rule v2 of
    tools/sampling/split.py). Relative paths are tried as given, then under ``root``. Raises with a clear message
    when the list is missing or empty or the mapping has no channels, so a run can stop before its GPU work."""
    def resolve(path):
        path = Path(path)
        if not path.is_absolute() and not path.exists() and root is not None:
            path = Path(root) / path
        return path

    channels_path, mapping_path = resolve(gold_channels_path), resolve(mapping_csv)
    if not channels_path.is_file():
        raise FileNotFoundError(f"sampler.gold_channels: no file {channels_path}")
    channels = {line.strip() for line in channels_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")}
    if not channels:
        raise ValueError(f"sampler.gold_channels: {channels_path} lists no channel")
    locations = FrameLocations(mapping_path)
    if not locations.channel_of:
        raise ValueError(f"sampler.gold_channels is set, but {mapping_path} has no channel column")
    return channels, locations


def split_by_channel(video: str, bucket: float, locations: "FrameLocations", channels: set[str]) -> str:
    """The export's split of one video under rule v2: a video of a held-out channel is test, every other video
    train (``bucket`` below 0.9) or val. Unknown channels are never test."""
    channel = locations.channel_of.get(video)
    if channel is not None and channel not in UNKNOWN_CHANNELS and channel in channels:
        return "test"
    return "train" if bucket < 0.90 else "val"
