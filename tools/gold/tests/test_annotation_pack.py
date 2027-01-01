"""Pack, page server and merge of the gold annotation page: blinding, saving, resuming, access, round trip."""

import http.client
import json
import threading

import pytest
from PIL import Image

import agreement
import make_pack
import merge
import serve
import to_gt
from make_pool import build

FORBIDDEN = ("planted", "proposed_by", "sources", "score", "teacher", "yolo", "m2f", "yoloworld", "duplicate")


@pytest.fixture
def pool(inputs, tmp_path):
    teacher, props, meta = inputs
    gold, _ = build(teacher, props, "pool_test", meta=meta, rate=0.3, seed=1)
    path = tmp_path / "pool.json"
    path.write_text(json.dumps(gold))
    frames = tmp_path / "frames"
    frames.mkdir()
    for f in gold["frames"]:
        Image.new("RGB", (1280, 720)).save(frames / f"{f['frame']}.png")
    return path, frames, gold


def make(pool, tmp_path, name="pack", **kw):
    path, frames, _ = pool
    out = tmp_path / name
    make_pack.build(path, frames, out, name, **kw)
    return out, json.loads((out / "pack.json").read_text())


def test_pack_is_blind(pool, tmp_path):
    out, pack = make(pool, tmp_path)
    text = (out / "pack.json").read_text().lower()
    for item in pack["items"]:
        assert set(item) == {"id", "frame", "bbox", "proposed_kind", "proposed_class", "class_words", "hint"}
    for word in FORBIDDEN:
        assert f'"{word}"' not in text, word
    assert not any(word in p.name.lower() for p in out.rglob("*") for word in FORBIDDEN)
    gold = pool[2]
    # Item order within a frame says nothing about planted items: it is a new seeded shuffle, not the pool's.
    planted = {it["id"] for it in gold["items"] if it["planted"]}
    assert planted and planted <= {it["id"] for it in pack["items"]}


def test_small_boxes_are_not_asked_and_frames_mix_continents(pool, tmp_path):
    _, pack = make(pool, tmp_path, min_side=50)
    gold = pool[2]
    big = {it["id"] for it in gold["items"] if make_pack.short_side(it["bbox"]) >= 50}
    assert {it["id"] for it in pack["items"]} == big
    frames = [{"frame": f"f{c}{k}", "continent": c} for c in "ABC" for k in range(3)]
    order = make_pack.frame_order(frames, 0)
    for start in (0, 3, 6):  # every round holds each continent once
        assert sorted(f["continent"] for f in order[start:start + 3]) == ["A", "B", "C"]
    assert make_pack.frame_order(frames, 0) == order


def request(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r, data


@pytest.fixture
def hosted(pool, tmp_path):
    root = tmp_path / "data"
    out, pack = make(pool, root / "packs", name="pilot")
    tokens = tmp_path / "private" / "tokens.json"
    serve.add_annotator(tokens, "t1", ["pilot"], "http://127.0.0.1:1", "test")
    token = next(iter(json.loads(tokens.read_text())))
    server = serve.make_server(serve.App(root=root, tokens=tokens), "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], token, pack, root, tokens
    server.shutdown()


def test_hosted_access_rules(hosted):
    port, token, pack, root, tokens = hosted
    assert oct(tokens.stat().st_mode & 0o777) == "0o600"
    assert oct((tokens.parent / "links.txt").stat().st_mode & 0o777) == "0o600"
    img = f"/img/pilot/{pack['frames'][0]['file']}"
    for path in ("/", "/api/packs", "/api/pack/pilot", "/api/state/pilot", img, "/?t=wrong" + token[5:]):
        r, data = request(port, "GET", path)
        assert r.status == 404 and data == b"Not found", path
    r, _ = request(port, "POST", "/api/state/pilot", body=b"{}", headers={"Content-Length": "2"})
    assert r.status == 404
    r, data = request(port, "GET", f"/?t={token}")
    assert r.status == 200 and token.encode() not in data
    cookie = r.getheader("Set-Cookie")
    assert cookie.startswith(f"{serve.COOKIE}={token};") and "HttpOnly" in cookie and "SameSite=Strict" in cookie
    assert r.getheader("Referrer-Policy") == "no-referrer" and "noindex" in r.getheader("X-Robots-Tag")
    h = {"Cookie": f"{serve.COOKIE}={token}"}
    r, data = request(port, "GET", "/", headers=h)
    assert r.status == 200 and b"Gold labels" in data and r.getheader("Referrer-Policy") == "no-referrer"
    r, data = request(port, "GET", img, headers=h)
    assert r.status == 200 and data[:4] == b"\x89PNG"
    for bad in ("/img/pilot/", "/img/pilot/..%2Fpack.json", "/img/pilot/../../private/tokens.json",
                "/img/other/x.png", "/api/pack/..", "/packs/pilot/pack.json", "/img/pilot/pack.json"):
        r, _ = request(port, "GET", bad, headers=h)
        assert r.status == 404, bad
    big = serve.MAX_BODY + 1
    r, _ = request(port, "POST", "/api/state/pilot", body=b"x", headers=dict(h, **{"Content-Length": str(big)}))
    assert r.status == 413
    r, data = request(port, "GET", "/api/packs", headers=h)
    assert json.loads(data)["annotator"] == "t1"


def test_saving_keeps_copies_and_survives_a_restart(hosted, tmp_path):
    port, token, pack, root, tokens = hosted
    h = {"Cookie": f"{serve.COOKIE}={token}", "Content-Type": "application/json"}
    for k in range(3):
        body = json.dumps({"cursor": {"fi": 1, "ii": k, "stage": "items"}, "items": {}}).encode()
        r, _ = request(port, "POST", "/api/state/pilot", body=body,
                       headers=dict(h, **{"Content-Length": str(len(body))}))
        assert r.status == 200
    folder = root / "answers" / "pilot"
    assert json.loads((folder / "t1.json").read_text())["cursor"]["ii"] == 2
    assert json.loads((folder / "t1.prev.json").read_text())["cursor"]["ii"] == 1
    assert len(list((folder / "history").glob("t1-*.json"))) == 1
    assert oct((folder / "t1.json").stat().st_mode & 0o777) == "0o600"
    assert not [p for p in folder.iterdir() if p.name.startswith(".")]
    # A new server on the same folder resumes at the same item.
    server = serve.make_server(serve.App(root=root, tokens=tokens), "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    r, data = request(server.server_address[1], "GET", "/api/state/pilot", headers=h)
    server.shutdown()
    assert json.loads(data)["cursor"] == {"fi": 1, "ii": 2, "stage": "items"}


def test_local_mode_binds_to_this_computer_only(pool, tmp_path):
    out, _ = make(pool, tmp_path)
    server = serve.make_server(serve.App(pack=out, annotator="t2"), "127.0.0.1", 0)
    assert server.server_address[0] == "127.0.0.1"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    r, data = request(server.server_address[1], "GET", "/api/packs")
    server.shutdown()
    assert r.status == 200 and json.loads(data)["packs"][0]["name"] == "pack"


def answers_for(pack, who, verdict_of, added=(), skip=()):
    """Scripted answers, as the page writes them."""
    items, frames = {}, {}
    for f in pack["frames"]:
        if f["frame"] in skip:
            frames[f["frame"]] = {"skipped": "disturbing"}
            continue
        frames[f["frame"]] = {"done": True}
        for i in f["items"]:
            items[str(i)] = verdict_of(i)
    return {"annotator": who, "frames": frames, "items": items, "added": list(added), "ignore": [],
            "timing": {"frames": {f["frame"]: 120.0 for f in pack["frames"]},
                       "items": {str(i["id"]): 3.0 for i in pack["items"]}}}


def test_round_trip_one_and_two_annotators(pool, tmp_path):
    path, _, gold_pool = pool
    out, pack = make(pool, tmp_path)
    planted = {it["id"] for it in gold_pool["items"] if it["planted"]}
    ids = [it["id"] for it in pack["items"]]
    frame0 = pack["frames"][0]["frame"]
    added = [{"uid": 1, "frame": frame0, "kind": "pedestrian", "bbox": [10, 10, 40, 100], "attributes": {}}]

    def a1(i):
        return {"verdict": "wrong"} if i in planted else {"verdict": "right"}

    def a2(i):
        if i == ids[0]:
            return {"verdict": "unsure", "back": True}
        return a1(i)

    ans1 = answers_for(pack, "a1", a1, added)
    (out / "answers").mkdir()
    (out / "answers" / "a1.json").write_text(json.dumps(ans1))
    (out / "answers" / "a1.prev.json").write_text("{}")
    gold_path, rep_path = tmp_path / "gold.json", tmp_path / "rep.json"
    assert merge.main(["--pool", str(path), "--pack", str(out), "--out", str(gold_path),
                       "--report", str(rep_path)]) == 0
    gold = json.loads(gold_path.read_text())
    rep = json.loads(rep_path.read_text())
    assert rep["annotators"]["a1"]["planted_caught"] == len(planted & set(ids))
    assert rep["annotators"]["a1"]["minutes_per_frame_mean"] == 2.0
    assert rep["annotators"]["a1"]["budget_hours"]["2000 frames, one annotator"] == 66.7
    gt, stats = to_gt.convert(gold)
    assert stats["added"] == 1 and stats["planted, left out"] == len(planted)
    assert all(it["final"] in ("right", "wrong") for it in gold["items"] if it["id"] in ids)
    # Two annotators: agreement and one listed disagreement.
    (out / "answers" / "a2.json").write_text(json.dumps(answers_for(pack, "a2", a2)))
    assert merge.main(["--pool", str(path), "--pack", str(out), "--out", str(gold_path),
                       "--report", str(rep_path)]) == 0
    gold = json.loads(gold_path.read_text())
    rep = json.loads(rep_path.read_text())
    first = next(it for it in gold["items"] if it["id"] == ids[0])
    assert first["final"] is None and first["by_annotator"]["a2"]["attributes"] == {"back": True}
    assert [d["item"] for d in rep["disagreements"]] == [ids[0]]
    pair = agreement.report(gold)["pairs"]["a1-a2"]
    assert pair["verdicts"]["items"] >= 1 and pair["verdicts"]["identical"] < 1
    assert all(set(f["annotators"]) == {"a1", "a2"} for f in gold["frames"])
    to_gt.convert(gold)


def test_unfinished_frames_are_left_out(pool, tmp_path):
    path, _, _ = pool
    out, pack = make(pool, tmp_path)
    ans = answers_for(pack, "a1", lambda i: {"verdict": "right"}, skip=())
    ans["frames"][pack["frames"][1]["frame"]] = {}
    gold, _ = merge.merge(json.loads(path.read_text()), pack, {"a1": ans})
    assert [f["frame"] for f in gold["frames"]] == [pack["frames"][0]["frame"]]


def test_merge_refuses_another_pool(pool, tmp_path):
    path, _, _ = pool
    out, _ = make(pool, tmp_path)
    other = tmp_path / "other.json"
    other.write_text(path.read_text() + " ")
    with pytest.raises(SystemExit):
        merge.main(["--pool", str(other), "--pack", str(out), "--out", str(tmp_path / "g.json")])
