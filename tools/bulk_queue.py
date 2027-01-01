"""A restart-safe queue of frame chunks for bulk labelling: which chunk is todo, running, done or failed.

  python tools/bulk_queue.py init QUEUE.json CHUNK.csv [CHUNK.csv ...]
  python tools/bulk_queue.py next QUEUE.json WORKER      prints the claimed chunk, or nothing when none is left
  python tools/bulk_queue.py done QUEUE.json CHUNK [--note TEXT]
  python tools/bulk_queue.py fail QUEUE.json CHUNK [--note TEXT]
  python tools/bulk_queue.py recover QUEUE.json [--retries 1]
  python tools/bulk_queue.py status QUEUE.json

One JSON file holds the state; every change takes a lock on ``QUEUE.json.lock`` and replaces the file atomically, so
two workers (on one machine) never claim the same chunk and an interrupted write leaves the old state. ``next`` takes
the first todo chunk in the order given to ``init`` (the balanced chunks of ``tools/sampling/chunks.py``), so the
first finished chunks are a fair sample. After a crash or a reboot, ``recover`` puts chunks left ``running`` back to
todo and gives failed chunks up to ``--retries`` further tries; a worker's own run folder for the chunk resumes
where it stopped (the rerun harness skips finished folders). Every change is appended to the chunk's history with
the time, the worker and the note.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

STATES = ("todo", "running", "done", "failed")


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@contextmanager
def locked(path):
    path = Path(path)
    with open(str(path) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(path.read_text()) if path.exists() else None
        holder = {"state": state}
        yield holder
        if holder["state"] is not None and holder["state"] != state:
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(holder["state"], indent=1))
            os.replace(tmp, path)


def init(queue, chunks: list[str]) -> dict:
    with locked(queue) as h:
        if h["state"] is not None:
            raise SystemExit(f"{queue} exists; it is never overwritten")
        entries = [{"name": Path(c).stem, "file": str(c), "state": "todo", "tries": 0, "history": []} for c in chunks]
        h["state"] = {"created": now(), "chunks": entries}
        return h["state"]


def change(chunk: dict, state: str, worker: str = "", note: str = "") -> None:
    chunk["state"] = state
    chunk["history"].append({"utc": now(), "state": state, "worker": worker, "note": note})


def claim(queue, worker: str) -> dict | None:
    with locked(queue) as h:
        state = json.loads(json.dumps(h["state"]))
        for chunk in state["chunks"]:
            if chunk["state"] == "todo":
                chunk["tries"] += 1
                change(chunk, "running", worker)
                h["state"] = state
                return chunk
    return None


def finish(queue, name: str, state: str, note: str = "") -> None:
    with locked(queue) as h:
        new = json.loads(json.dumps(h["state"]))
        chunk = next((c for c in new["chunks"] if c["name"] == name), None)
        if chunk is None:
            raise SystemExit(f"no chunk {name}")
        if chunk["state"] != "running":
            raise SystemExit(f"chunk {name} is {chunk['state']}, not running")
        change(chunk, state, note=note)
        h["state"] = new


def recover(queue, retries: int = 1) -> int:
    with locked(queue) as h:
        new = json.loads(json.dumps(h["state"]))
        moved = 0
        for chunk in new["chunks"]:
            if chunk["state"] == "running" or (chunk["state"] == "failed" and chunk["tries"] <= retries):
                change(chunk, "todo", note=f"recovered from {chunk['state']}")
                moved += 1
        h["state"] = new
        return moved


def status(queue) -> dict:
    state = json.loads(Path(queue).read_text())
    return {s: [c["name"] for c in state["chunks"] if c["state"] == s] for s in STATES}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("queue")
    p.add_argument("chunks", nargs="+")
    p = sub.add_parser("next")
    p.add_argument("queue")
    p.add_argument("worker")
    for name in ("done", "fail"):
        p = sub.add_parser(name)
        p.add_argument("queue")
        p.add_argument("chunk")
        p.add_argument("--note", default="")
    p = sub.add_parser("recover")
    p.add_argument("queue")
    p.add_argument("--retries", type=int, default=1)
    p = sub.add_parser("status")
    p.add_argument("queue")
    a = parser.parse_args(argv)
    if a.cmd == "init":
        print(f"{len(init(a.queue, a.chunks)['chunks'])} chunks")
    elif a.cmd == "next":
        chunk = claim(a.queue, a.worker)
        if chunk:
            print(chunk["name"], chunk["file"])
    elif a.cmd in ("done", "fail"):
        finish(a.queue, a.chunk, "done" if a.cmd == "done" else "failed", a.note)
    elif a.cmd == "recover":
        print(f"{recover(a.queue, a.retries)} chunk(s) back to todo")
    else:
        print(json.dumps({k: len(v) for k, v in status(a.queue).items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
