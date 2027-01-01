"""Bulk queue: chunks are claimed once each, in order; a restart puts running chunks back; the file is never
overwritten by init."""

import json
import threading

import pytest

from tools import bulk_queue as bq


def test_claim_finish_recover(tmp_path):
    q = tmp_path / "queue.json"
    bq.init(q, ["chunks/chunk_01.csv", "chunks/chunk_02.csv", "chunks/chunk_03.csv"])
    with pytest.raises(SystemExit):
        bq.init(q, ["x.csv"])
    assert bq.claim(q, "w1")["name"] == "chunk_01"
    assert bq.claim(q, "w1")["name"] == "chunk_02"
    bq.finish(q, "chunk_01", "done")
    bq.finish(q, "chunk_02", "failed", "run.sh exit 1")
    with pytest.raises(SystemExit):
        bq.finish(q, "chunk_01", "done")
    assert bq.claim(q, "w1")["name"] == "chunk_03"
    # a crash: chunk_03 stays running; recover puts it and the failed chunk (1 try so far) back
    assert bq.recover(q, retries=1) == 2
    assert bq.status(q) == {"todo": ["chunk_02", "chunk_03"], "running": [], "done": ["chunk_01"], "failed": []}
    state = json.loads(q.read_text())
    assert [h["state"] for h in state["chunks"][1]["history"]] == ["running", "failed", "todo"]


def test_two_workers_never_take_the_same_chunk(tmp_path):
    q = tmp_path / "queue.json"
    bq.init(q, [f"c{i:02d}.csv" for i in range(40)])
    got = []

    def worker(name):
        while True:
            chunk = bq.claim(q, name)
            if chunk is None:
                return
            got.append(chunk["name"])

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(got) == [f"c{i:02d}" for i in range(40)]
