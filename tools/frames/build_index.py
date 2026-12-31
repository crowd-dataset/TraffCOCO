"""Which folder of the lab's video server holds each CROWD video.

  python tools/frames/build_index.py INDEX.csv [--secret secret]

The server lists a whole folder in one answer, so three requests replace one
search per video. Writes INDEX.csv with the columns video, alias and size (as
the server prints it). ``fetch_frames.py`` reads it.

The login is read from the JSON file ``--secret`` (keys ``ftp_username`` and
``ftp_password``, as the pipeline's ``secret`` file) inside this process. It
is never printed, logged or written, and it is not part of any URL.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

BASE = "https://files.mobility-squad.com/"
# The folders that hold videos. Videos move between them (the videos of tue3
# went to "tuecoco" in December 2026), so build the index again before a large
# read: a frame of a moved video fails with "no frame".
ALIASES = ("tue5", "tue4", "tue3", "others", "tuecoco")


def load_login(path) -> tuple[str, str] | None:
    """Return (user, password) from the secret file, or None when it has none."""
    data = json.loads(Path(path).expanduser().read_text())
    user, password = data.get("ftp_username"), data.get("ftp_password")
    return (user, password) if user and password else None


def parse_listing(html: str, alias: str) -> list[tuple[str, str]]:
    """Return (video ID, size text) for every MP4 link of one folder listing."""
    pattern = r"href='/v/" + re.escape(alias) + r"/files/([^'/]+)\.mp4'>[^<]*</a></td><td>([^<]*)</td>"
    return re.findall(pattern, html)


def build(rows_by_alias: dict[str, list[tuple[str, str]]]) -> list[tuple[str, str, str]]:
    """Merge the listings; a video listed in two folders keeps the first one."""
    seen = set()
    rows = []
    for alias, found in rows_by_alias.items():
        for video, size in found:
            if video not in seen:
                seen.add(video)
                rows.append((video, alias, size))
    return rows


def main(argv=None) -> None:
    import requests

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out")
    parser.add_argument("--secret", default="secret")
    args = parser.parse_args(argv)
    login = load_login(args.secret)
    if login is None:
        raise SystemExit(f"{args.secret} has no ftp_username and ftp_password")
    session = requests.Session()
    session.auth = login
    listings = {}
    for alias in ALIASES:
        start = time.time()
        response = None
        for _ in range(3):
            try:
                response = session.get(f"{BASE}v/{alias}/browse", timeout=180)
                if response.status_code == 200:
                    break
            except requests.RequestException as error:
                print(f"{alias}: {type(error).__name__}, trying again", flush=True)
            time.sleep(10)
        if response is None or response.status_code != 200:
            raise SystemExit(f"{alias}: no listing (HTTP {getattr(response, 'status_code', None)})")
        listings[alias] = parse_listing(response.text, alias)
        print(f"{alias}: {len(listings[alias])} videos, {time.time() - start:.1f} s", flush=True)
    rows = build(listings)
    with open(args.out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["video", "alias", "size"])
        writer.writerows(rows)
    print(f"{len(rows)} videos -> {args.out}")


if __name__ == "__main__":
    main()
