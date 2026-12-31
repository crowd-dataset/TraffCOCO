"""Tests of tools/frames: the folder index and the parts of the frame reader that need no video."""

import base64
import csv
import http.server
import json
import threading

import pytest

from tools.frames import build_index as B
from tools.frames import fetch_frames as F

LISTING = (
    "<tbody><tr><td>d</td><td><a href='/v/tue5/browse/.ftp_tmp'>.ftp_tmp/</a></td><td></td></tr>"
    "<tr><td>f</td><td><a href='/v/tue5/files/--4zG9jc-nc.mp4'>--4zG9jc-nc.mp4</a></td><td>1.8 GB</td></tr>"
    "<tr><td>f</td><td><a href='/v/tue5/files/AvV2hHCAtPQ.mp4'>AvV2hHCAtPQ.mp4</a></td><td>393.0 MB</td></tr>"
    "<tr><td>f</td><td><a href='/v/tue5/files/notes.txt'>notes.txt</a></td><td>1 KB</td></tr></tbody>"
)


def test_listing_gives_videos_and_sizes_only():
    assert B.parse_listing(LISTING, "tue5") == [("--4zG9jc-nc", "1.8 GB"), ("AvV2hHCAtPQ", "393.0 MB")]
    assert B.parse_listing(LISTING, "tue4") == []


def test_a_video_in_two_folders_keeps_the_first():
    rows = B.build({"tue5": [("a", "1 MB"), ("b", "2 MB")], "tue4": [("b", "9 MB"), ("c", "3 MB")]})
    assert rows == [("a", "tue5", "1 MB"), ("b", "tue5", "2 MB"), ("c", "tue4", "3 MB")]


def test_login_is_read_and_missing_login_is_none(tmp_path):
    full = tmp_path / "secret"
    full.write_text(json.dumps({"ftp_username": "u", "ftp_password": "p"}))
    empty = tmp_path / "empty"
    empty.write_text(json.dumps({"ftp_username": "", "ftp_password": ""}))
    assert B.load_login(full) == ("u", "p") == F.load_login(full)
    assert B.load_login(empty) is None and F.load_login(empty) is None


def test_capture_options_carry_the_login_only_as_a_header():
    without = F.capture_options(None)
    assert without == f"rw_timeout;{F.TIMEOUT_S * 1000000}"
    with_login = F.capture_options(("u", "p"))
    token = base64.b64encode(b"u:p").decode()
    assert with_login == f"headers;Authorization: Basic {token}\r\n|" + without


def test_frames_are_grouped_by_video_in_time_order():
    rows = [{"frame": "v1_30", "video": "v1", "second": "30"}, {"frame": "v2_5", "video": "v2", "second": "5"},
            {"frame": "v1_4", "video": "v1", "second": "4"}]
    groups = F.group_by_video(rows)
    assert [r["frame"] for r in groups["v1"]] == ["v1_4", "v1_30"]
    assert [r["frame"] for r in groups["v2"]] == ["v2_5"]


def write_manifest(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=F.MANIFEST_COLUMNS, restval="")
        writer.writeheader()
        writer.writerows(rows)


def test_a_rerun_skips_only_frames_that_are_done_and_still_there(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "a.png").write_bytes(b"x")
    (frames / "c.png").write_bytes(b"x")
    manifest = tmp_path / "manifest.csv"
    write_manifest(manifest, [
        {"frame": "a", "ok": 1, "file": "a.png"},      # done
        {"frame": "b", "ok": 1, "file": "b.png"},      # file gone: read again
        {"frame": "c", "ok": 1, "file": "c.png"},
        {"frame": "c", "ok": 0, "why": "no frame"},    # a later row says it failed: read again
        {"frame": "d", "ok": 0, "why": "no frame"},
    ])
    assert F.done_frames(manifest, frames) == {"a"}
    assert F.done_frames(tmp_path / "none.csv", frames) == set()
    latest = F.latest_rows(manifest)
    assert latest["c"]["ok"] == "0" and latest["a"]["ok"] == "1" and len(latest) == 4


def test_summary_counts_the_latest_row_of_each_frame(tmp_path):
    manifest = tmp_path / "manifest.csv"
    write_manifest(manifest, [
        {"frame": "a", "ok": 0, "why": "no frame"},
        {"frame": "a", "ok": 1, "decoder": "ffmpeg", "width": 1280, "height": 720, "bytes": 2048},
        {"frame": "b", "ok": 1, "decoder": "opencv", "width": 1280, "height": 720, "bytes": 4096},
        {"frame": "c", "ok": 0, "why": "not on server"},
    ])
    summary = F.summarise(manifest, 3600.0, 2, 4)
    assert (summary["frames"], summary["ok"], summary["failed"]) == (3, 2, 1)
    assert summary["why_failed"] == {"not on server": 1}
    assert summary["decoders"] == {"ffmpeg": 1, "opencv": 1}
    assert summary["sizes"] == {"1280x720": 2} and summary["mean_file_kb"] == 3.0
    assert summary["frames_per_hour"] == 2


def test_difference_hash():
    rising = [list(range(9)) for _ in range(8)]
    falling = [list(range(9, 0, -1)) for _ in range(8)]
    assert F.dhash_bits(rising) == "f" * 16 and F.dhash_bits(falling) == "0" * 16
    assert F.hamming(F.dhash_bits(rising), F.dhash_bits(falling)) == 64
    one_off = [row[:] for row in rising]
    one_off[0][1] = -1
    assert F.hamming(F.dhash_bits(rising), F.dhash_bits(one_off)) == 1


def test_codec_tag():
    assert F.fourcc_name(int.from_bytes(b"av01", "little")) == "av01"
    assert F.fourcc_name(int.from_bytes(b"avc1", "little")) == "avc1"
    assert F.fourcc_name(0) == ""


def test_more_than_eight_readers_are_refused(tmp_path):
    for workers in ("0", "9", "64"):
        with pytest.raises(SystemExit):
            F.main(["list.csv", str(tmp_path), "--index", "index.csv", "--workers", workers])


def test_video_missing_from_the_index_is_reported_not_requested(tmp_path):
    rows = F.read_video("gone", [{"frame": "gone_3", "video": "gone", "second": "3"}], {}, tmp_path, "png", "auto",
                        "http://127.0.0.1:9/", None)
    assert len(rows) == 1 and rows[0]["ok"] == 0 and rows[0]["why"] == "not on server" and rows[0]["frame"] == "gone_3"


class Upstream(http.server.BaseHTTPRequestHandler):
    """A stand-in for the file server: wants the login, honours a byte range."""

    body = bytes(range(256)) * 4
    seen = []

    def log_message(self, *args):
        return

    def do_GET(self):
        Upstream.seen.append((self.path, self.headers.get("Authorization"), self.headers.get("Range")))
        if self.headers.get("Authorization") != "Basic " + base64.b64encode(b"u:p").decode():
            self.send_error(401)
            return
        first, last = 0, len(self.body) - 1
        if self.headers.get("Range"):
            a, _, b = self.headers["Range"].split("=")[1].partition("-")
            first, last = int(a), int(b) if b else last
        part = self.body[first:last + 1]
        self.send_response(206 if self.headers.get("Range") else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(len(part)))
        self.send_header("Content-Range", f"bytes {first}-{last}/{len(self.body)}")
        self.end_headers()
        self.wfile.write(part)


def test_relay_adds_the_login_and_serves_only_with_the_key_and_to_this_user(monkeypatch):
    requests = pytest.importorskip("requests")
    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    relay = F.Relay(f"http://127.0.0.1:{upstream.server_address[1]}/", ("u", "p"))
    try:
        url = relay.url("tue5", "abc")
        assert relay.key in url and "u" not in url.split("/")[2]
        monkeypatch.setattr(relay, "same_user", lambda port: True)
        answer = requests.get(url, headers={"Range": "bytes=10-19"}, timeout=10)
        assert answer.status_code == 206 and answer.content == Upstream.body[10:20]
        assert answer.headers["Content-Range"] == f"bytes 10-19/{len(Upstream.body)}"
        assert Upstream.seen[-1][0] == "/v/tue5/files/abc.mp4" and Upstream.seen[-1][2] == "bytes=10-19"
        n = len(Upstream.seen)
        wrong_key = url.replace(relay.key, "0" * 32)
        assert requests.get(wrong_key, timeout=10).status_code == 403
        monkeypatch.setattr(relay, "same_user", lambda port: False)
        assert requests.get(url, timeout=10).status_code == 403
        assert len(Upstream.seen) == n  # neither refused request reached the file server
    finally:
        relay.close()
        upstream.shutdown()


def test_quality_flags_only_black_and_low_resolution():
    night = {"contrast": 30.0, "edges": 0.006, "width": 1280, "height": 720}
    black = {"contrast": 8.9, "edges": 0.0005, "width": 1280, "height": 720}
    small = {"contrast": 60.0, "edges": 0.07, "width": 640, "height": 352}
    dark_but_edged = {"contrast": 9.0, "edges": 0.01, "width": 1280, "height": 720}
    assert F.quality_flags(night) == [] and F.quality_flags(dark_but_edged) == []
    assert F.quality_flags(black) == ["black"] and F.quality_flags(small) == ["low_res"]


def test_duplicate_flag_is_off_by_default():
    records = [{"ok": 1, "dhash": "0" * 16, "flags": ""}, {"ok": 1, "dhash": "0" * 16, "flags": ""}]
    F.mark_duplicates(records)
    assert F.DUPLICATE_BITS is None and [r["flags"] for r in records] == ["", ""]


def test_duplicates_are_marked_within_a_video_and_failures_are_skipped(monkeypatch):
    monkeypatch.setattr(F, "DUPLICATE_BITS", 4)
    a, near, far = "0" * 16, "0" * 15 + "7", "f" * 16
    records = [{"ok": 1, "dhash": a, "flags": ""}, {"ok": 0}, {"ok": 1, "dhash": near, "flags": "low_res"},
               {"ok": 1, "dhash": far, "flags": ""}]
    F.mark_duplicates(records)
    assert records[0]["flags"] == "" and records[3]["flags"] == ""
    assert records[2]["flags"] == "low_res duplicate" and "flags" not in records[1]


def test_old_manifest_header_is_upgraded_before_rows_are_appended(tmp_path):
    old = [c for c in F.MANIFEST_COLUMNS if c not in ("contrast", "edges", "flags")]
    path = tmp_path / "manifest.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=old)
        writer.writeheader()
        writer.writerow({"frame": "a_1", "ok": 1, "file": "a_1.png", "dhash": "0" * 16})
    assert F.upgrade_manifest(path) is True and F.upgrade_manifest(path) is False
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == F.MANIFEST_COLUMNS
        rows = list(reader)
    assert rows[0]["frame"] == "a_1" and rows[0]["dhash"] == "0" * 16 and rows[0]["flags"] == ""
    assert F.upgrade_manifest(tmp_path / "missing.csv") is False


def test_no_decoder_gives_a_failed_row_not_a_crash(tmp_path):
    items = [{"frame": "abcdefghijk_3", "video": "abcdefghijk", "second": "3"}]
    rows = F.read_video("abcdefghijk", items, {"abcdefghijk": "tue5"}, tmp_path, "png", "ffmpeg",
                        "http://127.0.0.1:9/", None)
    assert rows[0]["ok"] == 0 and rows[0]["why"] == "no decoder"


def test_reflag_fills_flags_from_saved_frames(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    (tmp_path / "frames").mkdir()
    black = np.zeros((720, 1280, 3), np.uint8)
    busy = (np.indices((720, 1280)).sum(axis=0) % 32 < 16).astype(np.uint8)[..., None].repeat(3, 2) * 255
    cv2.imwrite(str(tmp_path / "frames" / "v_1.png"), black)
    cv2.imwrite(str(tmp_path / "frames" / "v_2.png"), busy)
    rows = [{"frame": "v_1", "video": "v", "second": 1, "ok": 1, "file": "v_1.png", "width": 1280, "height": 720,
             "dhash": "0" * 16}, {"frame": "v_2", "video": "v", "second": 2, "ok": 1, "file": "v_2.png",
                                  "width": 1280, "height": 720, "dhash": "f" * 16}]
    write_manifest(tmp_path / "manifest.csv", rows)
    counts = F.reflag(tmp_path)
    got = F.latest_rows(tmp_path / "manifest.csv")
    assert got["v_1"]["flags"] == "black" and got["v_2"]["flags"] == "" and counts == {"black": 1}
