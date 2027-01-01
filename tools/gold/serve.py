"""
Serve the gold annotation page (tools/gold/review.html) and save every answer at once. Standard library only.

Local mode, for one annotator on this computer (bound to 127.0.0.1, no token):

  python tools/gold/serve.py local PACK_DIR --annotator a1 [--port 8765] [--no-open]

Hosted mode, for annotators who open a personal link (no login; the link's token says who they are):

  python tools/gold/serve.py host --root DATA_DIR --tokens TOKENS.json [--bind 0.0.0.0] [--port 8797]
  python tools/gold/serve.py add-annotator --tokens TOKENS.json --id a2 --packs pilot practice \
      --base-url http://HOST:PORT [--label "who"]

DATA_DIR holds ``packs/<pack>/`` (made by make_pack.py) and ``answers/<pack>/``. TOKENS.json maps each token to an
annotator id and the packs it may open; it is read again when it changes, so a new annotator needs no restart.
``add-annotator`` writes the new link next to TOKENS.json in ``links.txt`` and never prints it. Both files are
created with mode 600.

Hosted mode, in short: a request without a valid token gets a plain 404, pictures and data included. The first
request carries the token in the link (``/?t=...``); the answer moves it into an HttpOnly, SameSite=Strict cookie
and sends the browser on to the address without it. Every answer has ``Referrer-Policy: no-referrer`` and
``X-Robots-Tag: noindex``. Only fixed routes exist (no listing, no file paths from the request); a picture must be
one of the pack's frames. Request bodies are limited in size. Requests are not logged; the log has starts and
errors only.

Answers: one file per annotator and pack, ``<annotator>.json``, written atomically (a temporary file, then a
rename). The file it replaces is kept as ``<annotator>.prev.json``, and a dated copy goes to ``history/`` at most
once a minute.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import secrets
import sys
import threading
import time
import traceback
import webbrowser
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
PAGE = HERE / "review.html"
MAX_BODY = 8 * 1024 * 1024
COOKIE = "gold_token"
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
FILE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,200}\.(png|jpe?g)$", re.I)
HISTORY_EVERY = 60.0
TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
SECURITY = {
    "Referrer-Policy": "no-referrer",
    "X-Robots-Tag": "noindex, nofollow",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
                               "script-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
}
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def write_private(path: Path, text: str) -> None:
    """Write a file only its owner can read (mode 600), atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_answers(folder: Path, annotator: str, data: dict) -> None:
    """Atomic write of one annotator's answers; the replaced file is kept (prev, and history once a minute)."""
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(str(folder / annotator), threading.Lock())
    with lock:
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{annotator}.json"
        if target.exists():
            prev = folder / f"{annotator}.prev.json"
            os.replace(target, prev)
            hist = folder / "history"
            hist.mkdir(exist_ok=True)
            last = sorted(hist.glob(f"{annotator}-*.json"))
            if not last or time.time() - last[-1].stat().st_mtime >= HISTORY_EVERY:
                stamp = time.strftime("%Y%m%d-%H%M%S")
                (hist / f"{annotator}-{stamp}.json").write_bytes(prev.read_bytes())
        data = dict(data, annotator=annotator, saved=time.strftime("%Y-%m-%d %H:%M:%S"))
        write_private(target, json.dumps(data, ensure_ascii=False))


def load_answers(folder: Path, annotator: str) -> dict | None:
    p = folder / f"{annotator}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


class Tokens:
    """Token file, read again when it changes: {token: {"annotator": id, "packs": [...], "label": ...}}."""

    def __init__(self, path: Path | None):
        self.path, self.mtime, self.table = path, None, {}

    def lookup(self, token: str | None) -> dict | None:
        if self.path is None or not token:
            return None
        try:
            mtime = self.path.stat().st_mtime
            if mtime != self.mtime:
                self.table, self.mtime = json.loads(self.path.read_text()), mtime
        except (OSError, ValueError):
            return None
        found = None
        for known, who in self.table.items():  # compare with every token, in constant time
            if hmac.compare_digest(known.encode(), token.encode()):
                found = who
        return found


class App:
    def __init__(self, root: Path | None = None, tokens: Path | None = None, pack: Path | None = None,
                 annotator: str | None = None):
        self.root, self.tokens = root, Tokens(tokens)
        self.local_pack, self.local_annotator = pack, annotator
        self._packs: dict[str, tuple[float, dict]] = {}

    def pack_dir(self, name: str) -> Path:
        if self.local_pack is not None:
            return self.local_pack
        return self.root / "packs" / name

    def answers_dir(self, name: str) -> Path:
        if self.local_pack is not None:
            return self.local_pack / "answers"
        return self.root / "answers" / name

    def pack(self, name: str) -> dict:
        p = self.pack_dir(name) / "pack.json"
        mtime = p.stat().st_mtime
        cached = self._packs.get(name)
        if not cached or cached[0] != mtime:
            cached = (mtime, json.loads(p.read_text(encoding="utf-8")))
            self._packs[name] = cached
        return cached[1]

    def who(self, handler) -> dict | None:
        if self.local_pack is not None:
            return {"annotator": self.local_annotator, "packs": [self.local_pack.name]}
        jar = cookies.SimpleCookie()
        try:
            jar.load(handler.headers.get("Cookie", ""))
        except cookies.CookieError:
            return None
        return self.tokens.lookup(jar[COOKIE].value if COOKIE in jar else None)


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "gold"
        sys_version = ""
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # no access log: links carry tokens
            pass

        def log_error(self, *args):
            pass

        def _send(self, code: int, body: bytes = b"", ctype: str = "text/plain; charset=utf-8",
                  extra: dict | None = None) -> None:
            self.send_response(code)
            for k, v in SECURITY.items():
                self.send_header(k, v)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _404(self) -> None:
            self._send(404, b"Not found")

        def _json(self, data) -> None:
            self._send(200, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def _pack_allowed(self, who: dict, name: str) -> bool:
            return bool(NAME_RE.match(name)) and name in who.get("packs", []) and \
                (self.app_pack_dir(name) / "pack.json").exists()

        def app_pack_dir(self, name: str) -> Path:
            return app.pack_dir(name)

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            try:
                self._get()
            except Exception as exc:  # never show a trace to the browser
                log(f"error in GET: {type(exc).__name__}: {exc}")
                traceback.print_exc(limit=3)
                self._send(500, b"Server error")

        def do_POST(self):
            try:
                self._post()
            except Exception as exc:
                log(f"error in POST: {type(exc).__name__}: {exc}")
                traceback.print_exc(limit=3)
                self._send(500, b"Server error")

        def _get(self):
            url = urlsplit(self.path)
            parts = [p for p in url.path.split("/") if p]
            if app.local_pack is None and url.path == "/" and "t" in parse_qs(url.query):
                token = parse_qs(url.query)["t"][0]
                if app.tokens.lookup(token) is None:
                    return self._404()
                # Move the token into a cookie; the page then reloads itself without it (a navigation the
                # site starts itself, so the SameSite=Strict cookie is sent even if the link came from elsewhere).
                cookie = f"{COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000"
                body = (b"<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=\"0;url=/\">"
                        b"<title>Gold labels</title><script>location.replace('/')</script>")
                return self._send(200, body, "text/html; charset=utf-8", {"Set-Cookie": cookie})
            who = app.who(self)
            if who is None:
                return self._404()
            if url.path == "/":
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if parts == ["api", "packs"]:
                rows = []
                for name in who.get("packs", []):
                    if not self._pack_allowed(who, name):
                        continue
                    pack = app.pack(name)
                    ans = load_answers(app.answers_dir(name), who["annotator"]) or {}
                    done = sum(1 for v in (ans.get("frames") or {}).values() if v.get("done") or v.get("skipped"))
                    rows.append({"name": name, "frames": len(pack["frames"]), "done": done,
                                 "practice": bool(pack.get("practice"))})
                return self._json({"annotator": who["annotator"], "packs": rows})
            if len(parts) == 3 and parts[:2] == ["api", "pack"] and self._pack_allowed(who, parts[2]):
                return self._json(app.pack(parts[2]))
            if len(parts) == 3 and parts[:2] == ["api", "state"] and self._pack_allowed(who, parts[2]):
                return self._json(load_answers(app.answers_dir(parts[2]), who["annotator"]) or {})
            if len(parts) == 3 and parts[0] == "img" and self._pack_allowed(who, parts[1]) and FILE_RE.match(parts[2]):
                files = {f["file"] for f in app.pack(parts[1])["frames"]}
                if parts[2] in files:
                    p = app.pack_dir(parts[1]) / "frames" / parts[2]
                    if p.is_file():
                        return self._send(200, p.read_bytes(), TYPES[p.suffix.lower()])
            return self._404()

        def _post(self):
            who = app.who(self)
            if who is None:
                return self._404()
            parts = [p for p in urlsplit(self.path).path.split("/") if p]
            if not (len(parts) == 3 and parts[:2] == ["api", "state"] and self._pack_allowed(who, parts[2])):
                return self._404()
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self._send(411, b"Length required")
            if length < 0 or length > MAX_BODY:
                self.close_connection = True
                return self._send(413, b"Too large")
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(data, dict):
                return self._send(400, b"Bad request")
            save_answers(app.answers_dir(parts[2]), who["annotator"], data)
            return self._json({"ok": True})

    return Handler


def make_server(app: App, bind: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((bind, port), make_handler(app))
    server.daemon_threads = True
    return server


def add_annotator(tokens: Path, annotator: str, packs: list[str], base_url: str, label: str = "") -> Path:
    if not NAME_RE.match(annotator) or not all(NAME_RE.match(p) for p in packs):
        raise SystemExit("annotator id and pack names: letters, digits, _ and - only")
    table = json.loads(tokens.read_text()) if tokens.exists() else {}
    if any(v["annotator"] == annotator for v in table.values()):
        raise SystemExit(f"annotator {annotator} has a link already")
    token = secrets.token_urlsafe(32)
    table[token] = {"annotator": annotator, "packs": packs, "label": label}
    tokens.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private(tokens, json.dumps(table, indent=1))
    links = tokens.parent / "links.txt"
    old = links.read_text() if links.exists() else ""
    line = f"{annotator}\t{label}\t{','.join(packs)}\t{base_url.rstrip('/')}/?t={token}\n"
    write_private(links, old + line)
    return links


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("local")
    p.add_argument("pack", type=Path)
    p.add_argument("--annotator", required=True)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true")
    p = sub.add_parser("host")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--tokens", required=True, type=Path)
    p.add_argument("--bind", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8797)
    p = sub.add_parser("add-annotator")
    p.add_argument("--tokens", required=True, type=Path)
    p.add_argument("--id", required=True)
    p.add_argument("--packs", nargs="+", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--label", default="")
    a = ap.parse_args(argv)
    if a.cmd == "add-annotator":
        links = add_annotator(a.tokens, a.id, a.packs, a.base_url, a.label)
        print(f"link for {a.id} written to {links}")
        return 0
    if a.cmd == "local":
        if not NAME_RE.match(a.annotator):
            raise SystemExit("annotator id: letters, digits, _ and - only")
        pack = a.pack.resolve()
        server = make_server(App(pack=pack, annotator=a.annotator), "127.0.0.1", a.port)
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        log(f"serving {pack.name} for {a.annotator} at {url} (Ctrl+C stops; answers in {pack / 'answers'})")
        if not a.no_open:
            webbrowser.open(url)
    else:
        server = make_server(App(root=a.root.resolve(), tokens=a.tokens.resolve()), a.bind, a.port)
        log(f"started on {a.bind}:{server.server_address[1]}, data {a.root}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    log("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
