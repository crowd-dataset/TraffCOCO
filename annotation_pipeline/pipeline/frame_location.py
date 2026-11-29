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
        with open(mapping_csv, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                videos = _list(row.get("videos", ""))
                starts, ends = _list(row.get("start_time", "")), _list(row.get("end_time", ""))
                times = _list(row.get("time_of_day", ""))
                place = {
                    "city": row.get("locality") or None,
                    "state": row.get("state") or None,
                    "country": row.get("country") or None,
                    "iso3": row.get("iso3") or None,
                    "continent": row.get("continent") or None,
                }
                for i, video in enumerate(videos):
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
