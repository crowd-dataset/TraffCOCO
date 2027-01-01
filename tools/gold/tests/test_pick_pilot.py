"""Tests of the pilot frame picker. Run: uv run --offline --no-project --with pytest pytest tools/gold/tests"""

from collections import Counter

from pick_pilot import pick


def cand(frame, video, channel, continent, night="0", pool="dev"):
    return {"frame": frame, "video": video, "channel": channel, "continent": continent, "country": "X",
            "night": night, "gold_pool": pool}


def man(frame, flags="", ok="1"):
    return {"frame": frame, "ok": ok, "flags": flags, "file": frame + ".png"}


def test_constraints_and_night_first():
    c = [cand(f"v{i}_1", f"v{i}", f"ch{i}", "Asia", night="1" if i < 3 else "0") for i in range(8)]
    c += [cand("v0_2", "v0", "ch0", "Asia"), cand("w_1", "w", "ch1", "Asia")]  # same video / same channel
    c += [cand("t_1", "t", "cht", "Asia", pool="test")]
    m = {r["frame"]: man(r["frame"]) for r in c}
    m["v7_1"] = man("v7_1", "low_res")
    rows, short = pick(c, m, per=5, night=2, seed=0)
    assert len(rows) == 5 and not short
    assert sum(r["night"] == "1" for r in rows) == 2
    assert len({r["video"] for r in rows}) == 5 and len({r["channel"] for r in rows}) == 5
    names = {r["frame"] for r in rows}
    assert "t_1" not in names and "v7_1" not in names
    assert all(r["file"] == r["frame"] + ".png" for r in rows)
    assert pick(c, m, per=5, night=2, seed=0)[0] == rows  # repeatable


def test_shortfall_is_reported_and_bad_frames_left_out():
    c = [cand("a_1", "a", "c1", "Europe", night="1"), cand("b_1", "b", "c2", "Europe")]
    m = {"a_1": man("a_1", "black"), "b_1": man("b_1")}
    rows, short = pick(c, m, per=3, night=1, seed=0)
    assert [r["frame"] for r in rows] == ["b_1"]
    assert "Europe: 0 night frames of 1" in short and "Europe: 1 frames of 3" in short
    rows, _ = pick(c, {"b_1": man("b_1", ok="0")}, per=3, night=0)
    assert rows == []  # a frame that was not read is never picked


def test_countries_in_turn():
    c = [cand(f"a{i}_1", f"a{i}", f"cha{i}", "Asia") for i in range(8)]  # eight frames from country X
    for k, country in enumerate(("Y", "Z")):
        c += [dict(cand(f"{country}{i}_1", f"{country}{i}", f"ch{country}{i}", "Asia"), country=country)
              for i in range(2)]
    m = {r["frame"]: man(r["frame"]) for r in c}
    rows, short = pick(c, m, per=6, night=0, seed=0)
    assert not short and sorted(Counter(r["country"] for r in rows).values()) == [2, 2, 2]
    rows, _ = pick(c, m, per=6, night=0, seed=0, spread="random")
    assert len(rows) == 6  # the first list's rule still works


def test_low_resolution_quota():
    c, m = [], {}
    for k, continent in enumerate(("Africa", "Asia", "Europe")):
        for i in range(4):
            r = cand(f"{continent}{i}_1", f"{continent}{i}", f"ch{continent}{i}", continent)
            c.append(r)
            m[r["frame"]] = man(r["frame"], "low_res" if i == 0 else ("black" if i == 1 else ""))
    rows, short = pick(c, m, per=2, night=0, seed=0)
    assert not any(r["low_res"] for r in rows) and len(rows) == 6 and not short
    rows, short = pick(c, m, per=2, night=0, seed=0, low_res=2)
    assert [r["continent"] for r in rows if r["low_res"]] == ["Africa", "Asia"] and len(rows) == 6
    assert all(not r["frame"].endswith("1_1") for r in rows)  # black frames always out
    rows, short = pick(c, m, per=2, night=0, seed=0, low_res=4)
    assert sum(r["low_res"] for r in rows) == 3 and short and short[0].startswith("low-resolution quota: 3 of 4")
