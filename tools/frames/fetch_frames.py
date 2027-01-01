"""Read single frames of CROWD videos from the lab's video server, without downloading the videos.

  python tools/frames/build_index.py INDEX.csv                  (once: which folder holds each video)
  python tools/frames/fetch_frames.py LIST.csv OUT_DIR --index INDEX.csv [--workers 4] [--format png]
                                      [--secret secret] [--limit N] [--decoder opencv|ffmpeg]

LIST.csv needs the columns frame, video and second (the lists of
tools/sampling/make_lists.py); its other columns are ignored. A video is
opened once over HTTP and every wanted second is read with a byte-range seek,
so a few megabytes travel per frame instead of the whole video.

Outputs in OUT_DIR:
  frames/<frame>.png   (or .jpg at quality 95 with --format jpg)
  manifest.csv         one row per frame, appended as frames finish
  summary.json         counts, frames per hour, tool versions

A rerun reads manifest.csv and skips the frames that are done, so a job that
was interrupted continues where it stopped.

**Decoders.** ``opencv`` reads with OpenCV's own FFmpeg. The pip package of
OpenCV has no software AV1 decoder, and some CROWD videos are AV1. ``ffmpeg``
calls the system's ``ffmpeg`` program, which decodes them. The program cannot
be given the server's login without showing it in the process list, so it
reads through a relay inside this process (class ``Relay``) that listens on
127.0.0.1 only, adds the login, and serves only this user's own processes.
The default, ``auto``, tries ``opencv`` and falls back to ``ffmpeg``. The
manifest records the decoder of every frame.

**Rules.** At most 8 readers: 64 overloaded the file server once. The login
is read from the JSON file ``--secret`` (keys ``ftp_username`` and
``ftp_password``) inside this process; it is never printed, logged, written
or put on a command line.
"""

from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import csv
import hashlib
import http.server
import json
import os
import secrets
import shutil
import subprocess
import threading
import time
from pathlib import Path

BASE = "https://files.mobility-squad.com/"
MAX_WORKERS = 8
TIMEOUT_S = 120
MANIFEST_COLUMNS = ["frame", "video", "second", "ok", "why", "alias", "decoder", "codec", "width", "height", "file",
                    "bytes", "sha256", "dhash", "brightness", "sharpness", "contrast", "edges", "flags",
                    "seconds", "utc"]
# Codecs OpenCV's pip package cannot decode (it has no software AV1 decoder).
OPENCV_CANNOT_DECODE = {"av01"}


def load_login(path) -> tuple[str, str] | None:
    """Return (user, password) from the secret file, or None when it has none."""
    data = json.loads(Path(path).expanduser().read_text())
    user, password = data.get("ftp_username"), data.get("ftp_password")
    return (user, password) if user and password else None


def basic_header(login: tuple[str, str]) -> str:
    """The HTTP header line that carries the login."""
    token = base64.b64encode(f"{login[0]}:{login[1]}".encode()).decode()
    return f"Authorization: Basic {token}"


def capture_options(login: tuple[str, str] | None) -> str:
    """Options for OpenCV's FFmpeg reader (the environment variable OPENCV_FFMPEG_CAPTURE_OPTIONS)."""
    options = [f"rw_timeout;{TIMEOUT_S * 1000000}"]
    if login:
        options.insert(0, "headers;" + basic_header(login) + "\r\n")
    return "|".join(options)


def read_index(path) -> dict[str, str]:
    """Return {video: alias} from the file build_index.py wrote."""
    with open(path, newline="") as handle:
        return {row["video"]: row["alias"] for row in csv.DictReader(handle)}


def video_url(base: str, alias: str, video: str) -> str:
    return f"{base}v/{alias}/files/{video}.mp4"


def group_by_video(rows: list[dict]) -> dict[str, list[dict]]:
    """Group the wanted frames by video, each video's frames in the order of their second."""
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["video"]].append(row)
    return {video: sorted(items, key=lambda r: float(r["second"])) for video, items in groups.items()}


def done_frames(manifest_path, frames_dir) -> set[str]:
    """Frames a former run finished: an ``ok`` row in the manifest and the file still there."""
    done = set()
    if not Path(manifest_path).exists():
        return done
    with open(manifest_path, newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("ok") == "1" and (Path(frames_dir) / row.get("file", "")).is_file():
                done.add(row["frame"])
            else:
                done.discard(row["frame"])
    return done


def upgrade_manifest(manifest_path) -> bool:
    """Rewrite an existing manifest whose header is not MANIFEST_COLUMNS (written by an older version of this
    tool) with the current header, so that appended rows line up. Returns whether it was rewritten."""
    path = Path(manifest_path)
    if not path.exists():
        return False
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames == MANIFEST_COLUMNS:
            return False
        rows = list(reader)
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    return True


def reflag(out_dir) -> collections.Counter:
    """Fill contrast, edges and flags for every frame of an existing output folder from its saved frames."""
    import cv2

    out = Path(out_dir)
    manifest_path = out / "manifest.csv"
    upgrade_manifest(manifest_path)
    with open(manifest_path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_video = collections.defaultdict(list)
    for row in rows:
        if row["ok"] != "1" or not (out / "frames" / row["file"]).is_file():
            continue
        grey = cv2.imread(str(out / "frames" / row["file"]), cv2.IMREAD_GRAYSCALE)
        row["contrast"] = round(float(grey.std()), 1)
        row["edges"] = round(float((cv2.Canny(grey, 50, 150) > 0).mean()), 5)
        record = {"contrast": row["contrast"], "edges": row["edges"], "width": int(row["width"]),
                  "height": int(row["height"])}
        row["flags"] = " ".join(quality_flags(record))
        by_video[row["video"]].append(row)
    for video_rows in by_video.values():
        video_rows.sort(key=lambda r: float(r["second"]))
        records = [{"ok": 1, "dhash": r["dhash"], "flags": r["flags"]} for r in video_rows]
        mark_duplicates(records)
        for row, record in zip(video_rows, records):
            row["flags"] = record["flags"]
    tmp = manifest_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(manifest_path)
    return collections.Counter(flag for row in rows for flag in str(row.get("flags", "")).split())


def latest_rows(manifest_path) -> dict[str, dict]:
    """The last manifest row of each frame (a rerun appends a new row for a frame that failed before)."""
    rows = {}
    with open(manifest_path, newline="") as handle:
        for row in csv.DictReader(handle):
            rows[row["frame"]] = row
    return rows


def dhash_bits(small) -> str:
    """Difference hash of an 8 x 9 grey image (rows of numbers): 64 bits as 16 hex digits."""
    bits = "".join("1" if row[x + 1] > row[x] else "0" for row in small for x in range(8))
    return f"{int(bits, 2):016x}"


def hamming(a: str, b: str) -> int:
    """Number of differing bits between two hashes of dhash_bits."""
    return bin(int(a, 16) ^ int(b, 16)).count("1")


# Bad-frame flags (2026-12-05). Chosen on 393 CROWD frames looked at by eye: only a frame with
# almost no contrast and almost no edges was unusable (a black screen); dark night roads, rain and blur keep
# enough edges and must stay. Frames are flagged in the manifest, never deleted; whoever builds a list
# decides what to leave out.
BLACK_CONTRAST = 12.0     # grey-level standard deviation
BLACK_EDGES = 0.002       # share of Canny edge pixels
LOW_RES_SIDE = 480        # shorter side in pixels
# Off (None): checked on 2026-12-05 against the 12 closest of 892 within-video frame pairs. The 64-bit difference
# hash follows the layout of a street, not the scene: the closest pair (2 bits) is two different streets 740 s
# apart, while the two real near-duplicates (a car waiting at the same junction, 20 and 40 s apart) are at 5 and
# 12 bits, among different scenes. No threshold separates them; a long-stop check needs another measure.
DUPLICATE_BITS = None


def quality_flags(record: dict) -> list[str]:
    """Flags of one frame from its own measures: ``black`` and ``low_res``."""
    flags = []
    if record["contrast"] < BLACK_CONTRAST and record["edges"] < BLACK_EDGES:
        flags.append("black")
    if min(record["width"], record["height"]) < LOW_RES_SIDE:
        flags.append("low_res")
    return flags


def mark_duplicates(records: list[dict]) -> None:
    """Add ``duplicate`` to a frame whose hash is within DUPLICATE_BITS of an earlier frame of the same video.

    Does nothing while DUPLICATE_BITS is None (the default, see its comment)."""
    if DUPLICATE_BITS is None:
        return
    seen = []
    for record in records:
        if not record.get("ok"):
            continue
        if any(hamming(record["dhash"], earlier) <= DUPLICATE_BITS for earlier in seen):
            record["flags"] = " ".join(filter(None, [record.get("flags", ""), "duplicate"]))
        seen.append(record["dhash"])


def fourcc_name(value: int) -> str:
    """The four characters of a codec tag as OpenCV returns it (a number)."""
    return "".join(chr((value >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ")


def frame_record(image, path, fmt: str) -> dict:
    """Save one decoded frame and return its manifest fields."""
    import cv2

    if fmt == "jpg":
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        cv2.imwrite(str(path), image)
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(grey, (9, 8), interpolation=cv2.INTER_AREA).tolist()
    record = {
        "ok": 1, "width": image.shape[1], "height": image.shape[0], "file": Path(path).name,
        "bytes": os.path.getsize(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "dhash": dhash_bits(small), "brightness": round(float(grey.mean()), 1),
        "sharpness": round(float(cv2.Laplacian(grey, cv2.CV_64F).var()), 1),
        "contrast": round(float(grey.std()), 1), "edges": round(float((cv2.Canny(grey, 50, 150) > 0).mean()), 5),
    }
    record["flags"] = " ".join(quality_flags(record))
    return record


class Relay:
    """A loop-back relay that adds the server's login to the byte-range requests of ``ffmpeg``.

    ``ffmpeg`` reads ``http://127.0.0.1:<port>/<key>/v/<alias>/files/<id>.mp4``;
    the relay forwards the request to the file server with the login and
    streams the answer back. It refuses a path without the key and a caller
    that is not a process of this user (checked in /proc/net/tcp), so no one
    else on the machine can read videos through it.
    """

    def __init__(self, base: str, login: tuple[str, str] | None):
        import requests

        self.base = base
        self.key = secrets.token_hex(16)
        self.login = login
        relay = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # no request log: paths hold the key
                return

            def do_GET(self):
                prefix = f"/{relay.key}/"
                if not self.path.startswith(prefix) or not relay.same_user(self.client_address[1]):
                    self.send_error(403)
                    return
                headers = {"Range": self.headers["Range"]} if self.headers.get("Range") else {}
                try:
                    upstream = requests.get(relay.base + self.path[len(prefix):], headers=headers, stream=True,
                                            auth=relay.login, timeout=TIMEOUT_S)
                except requests.RequestException:
                    self.send_error(502)
                    return
                self.send_response(upstream.status_code)
                for name in ("Content-Type", "Content-Length", "Content-Range", "Accept-Ranges"):
                    if upstream.headers.get(name):
                        self.send_header(name, upstream.headers[name])
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for chunk in upstream.raw.stream(256 * 1024, decode_content=False):
                        self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass  # ffmpeg closes the connection when it seeks
                finally:
                    upstream.close()
                self.close_connection = True

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def same_user(self, peer_port: int) -> bool:
        """Whether the loop-back connection from ``peer_port`` belongs to a process of this user."""
        try:
            with open("/proc/net/tcp") as handle:
                lines = handle.read().splitlines()[1:]
        except OSError:
            return False  # not Linux: refuse, the relay is only for the Spark
        for line in lines:
            fields = line.split()
            local_address, _, local_port = fields[1].partition(":")
            if local_address == "0100007F" and int(local_port, 16) == peer_port:
                return int(fields[7]) == os.getuid()
        return False

    def url(self, alias: str, video: str) -> str:
        return f"http://127.0.0.1:{self.port}/{self.key}/v/{alias}/files/{video}.mp4"

    def close(self) -> None:
        self.server.shutdown()


def read_with_opencv(url: str, items: list[dict], frames_dir, fmt: str) -> list[dict]:
    """Open the video once with OpenCV and read each wanted second."""
    import cv2

    start = time.time()
    capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, TIMEOUT_S * 1000,
                                                     cv2.CAP_PROP_READ_TIMEOUT_MSEC, TIMEOUT_S * 1000])
    if not capture.isOpened():
        return [{"ok": 0, "why": "cannot open", "seconds": round(time.time() - start, 2)} for _ in items]
    codec = fourcc_name(int(capture.get(cv2.CAP_PROP_FOURCC)))
    if codec.lower() in OPENCV_CANNOT_DECODE:
        capture.release()
        return [{"ok": 0, "why": f"opencv cannot decode {codec}", "codec": codec,
                 "seconds": round(time.time() - start, 2) if n == 0 else 0} for n in range(len(items))]
    records = []
    for item in items:
        capture.set(cv2.CAP_PROP_POS_MSEC, float(item["second"]) * 1000.0)
        ok, image = capture.read()
        if ok and image is not None:
            record = frame_record(image, Path(frames_dir) / f"{item['frame']}.{fmt}", fmt)
        else:
            record = {"ok": 0, "why": "no frame"}
        record["codec"] = codec
        record["seconds"] = round(time.time() - start, 2)
        records.append(record)
        start = time.time()
    capture.release()
    return records


def read_with_ffmpeg(url: str, items: list[dict], frames_dir, fmt: str) -> list[dict]:
    """Read each wanted second with the system's ffmpeg (one call per frame; ``url`` is the relay's)."""
    import cv2

    records = []
    for item in items:
        start = time.time()
        path = Path(frames_dir) / f"{item['frame']}.{fmt}"
        raw = path.with_suffix(".tmp.png")
        command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-rw_timeout", str(TIMEOUT_S * 1000000),
                   "-ss", str(float(item["second"])), "-i", url, "-frames:v", "1", "-an", "-y", str(raw)]
        try:
            done = subprocess.run(command, capture_output=True, timeout=4 * TIMEOUT_S)
            image = cv2.imread(str(raw)) if done.returncode == 0 and raw.is_file() else None
        except subprocess.TimeoutExpired:
            image = None
        if image is not None:
            record = frame_record(image, path, fmt)
        else:
            record = {"ok": 0, "why": "no frame"}
        raw.unlink(missing_ok=True)
        record["seconds"] = round(time.time() - start, 2)
        records.append(record)
    return records


def read_video(video: str, items: list[dict], index: dict[str, str], frames_dir, fmt: str, decoder: str,
               base: str, relay: Relay | None) -> list[dict]:
    """Read one video's wanted frames; returns one manifest row per frame."""
    alias = index.get(video)
    if alias is None:
        records = [{"ok": 0, "why": "not on server"} for _ in items]
        used = [""] * len(items)
    else:
        records, used = [None] * len(items), [""] * len(items)
        todo = list(range(len(items)))
        for name in (["opencv", "ffmpeg"] if decoder == "auto" else [decoder]):
            if not todo or (name == "ffmpeg" and relay is None):
                continue
            part = [items[i] for i in todo]
            if name == "opencv":
                got = read_with_opencv(video_url(base, alias, video), part, frames_dir, fmt)
            else:
                got = read_with_ffmpeg(relay.url(alias, video), part, frames_dir, fmt)
            for i, record in zip(todo, got):
                if records[i] is not None:  # keep what the decoder that failed found out and the time it took
                    record["seconds"] = round(record.get("seconds", 0) + records[i].get("seconds", 0), 2)
                    record.setdefault("codec", records[i].get("codec", ""))
                records[i], used[i] = record, name
            todo = [i for i in todo if not records[i]["ok"]]
        # No decoder could be tried (for example --decoder ffmpeg without the ffmpeg program).
        records = [record if record is not None else {"ok": 0, "why": "no decoder"} for record in records]
    mark_duplicates(records)
    rows = []
    for item, record, name in zip(items, records, used):
        rows.append({"frame": item["frame"], "video": video, "second": item["second"], "alias": alias or "",
                     "decoder": name, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **record})
    return rows


def versions() -> dict:
    """Versions of the tools that decode, for the summary."""
    import cv2

    out = {"opencv": cv2.__version__,
           "opencv_ffmpeg": [line.strip() for line in cv2.getBuildInformation().splitlines()
                             if "avcodec" in line or "avformat" in line]}
    if shutil.which("ffmpeg"):
        first = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[:1]
        out["ffmpeg"] = first[0] if first else ""
    return out


def summarise(manifest_path, wall_seconds: float, read_now: int, workers: int) -> dict:
    rows = list(latest_rows(manifest_path).values())
    good = [row for row in rows if row["ok"] == "1"]
    return {
        "frames": len(rows), "ok": len(good), "failed": len(rows) - len(good),
        "why_failed": dict(collections.Counter(row["why"] for row in rows if row["ok"] != "1")),
        "decoders": dict(collections.Counter(row["decoder"] for row in good)),
        "flags": dict(collections.Counter(flag for row in good for flag in row.get("flags", "").split())),
        "sizes": dict(collections.Counter(f"{row['width']}x{row['height']}" for row in good)),
        "mean_file_kb": round(sum(int(row["bytes"]) for row in good) / max(1, len(good)) / 1024, 1),
        "read_in_this_run": read_now, "workers": workers, "wall_seconds": round(wall_seconds, 1),
        "frames_per_hour": round(read_now / wall_seconds * 3600) if wall_seconds > 0 else 0,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("list", nargs="?")
    parser.add_argument("out", nargs="?")
    parser.add_argument("--index")
    parser.add_argument("--reflag", metavar="OUT_DIR", help="only fill the bad-frame flags of an existing folder")
    parser.add_argument("--secret", default="secret")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--format", choices=["png", "jpg"], default="png")
    parser.add_argument("--decoder", choices=["auto", "opencv", "ffmpeg"], default="auto")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--base", default=BASE)
    args = parser.parse_args(argv)
    if args.reflag:
        print(json.dumps(dict(reflag(args.reflag))))
        return
    if not (args.list and args.out and args.index):
        parser.error("LIST, OUT and --index are needed unless --reflag is given")
    if not 1 <= args.workers <= MAX_WORKERS:
        raise SystemExit(f"--workers must be 1 to {MAX_WORKERS}: more readers overloaded the file server once")

    out = Path(args.out).expanduser()
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.csv"
    if upgrade_manifest(manifest_path):
        print("manifest.csv was written by an older version of this tool: rewritten with the current columns",
              flush=True)
    with open(args.list, newline="") as handle:
        wanted = list(csv.DictReader(handle))
    if args.limit:
        wanted = wanted[:args.limit]
    done = done_frames(manifest_path, frames_dir)
    todo = [row for row in wanted if row["frame"] not in done]
    groups = group_by_video(todo)
    index = read_index(args.index)
    login = load_login(args.secret)
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = capture_options(login)
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    relay = Relay(args.base, login) if args.decoder != "opencv" and shutil.which("ffmpeg") else None
    print(f"{len(wanted)} frames wanted, {len(done)} done before, {len(todo)} to read from {len(groups)} videos, "
          f"{args.workers} readers", flush=True)

    new_file = not manifest_path.exists()
    start = time.time()
    read_now = 0
    with open(manifest_path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, restval="")
        if new_file:
            writer.writeheader()
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(read_video, video, items, index, frames_dir, args.format, args.decoder, args.base,
                                relay) for video, items in groups.items()]
            for n, job in enumerate(concurrent.futures.as_completed(jobs), 1):
                rows = job.result()
                writer.writerows(rows)
                handle.flush()
                read_now += sum(1 for row in rows if row["ok"])
                if n % 50 == 0 or n == len(jobs):
                    print(f"{time.strftime('%F %T')} {n}/{len(jobs)} videos, {read_now} frames read", flush=True)
    if relay:
        relay.close()
    summary = summarise(manifest_path, time.time() - start, read_now, args.workers)
    summary["versions"] = versions()
    summary["format"] = args.format
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    print("DONE")


if __name__ == "__main__":
    main()
