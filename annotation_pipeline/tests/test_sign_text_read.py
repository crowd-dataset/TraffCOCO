"""Text read per traffic-sign box: only traffic signs are read, on a fixed schedule, each answer with its box."""

import threading
import time
from pathlib import Path

from PIL import Image

from annotation_pipeline.pipeline import sign_text_read as st

GROUPS = {"stop_sign": "traffic_sign", "speed_limit_sign": "traffic_sign", "shop_sign": "road_infrastructure",
          "billboard": "road_infrastructure", "car": "vehicle",
          # Even if a plate, a shop sign or an advert ever sat in the traffic-sign group, it is never read.
          "license_plate": "traffic_sign", "shop_sign_in_sign_group": "traffic_sign", "advert_board": "traffic_sign"}


def det(label, box):
    return {"final_label": label, "class_name": label, "bbox": list(box)}


def test_privacy_only_traffic_signs_are_read():
    assert st.may_read("stop_sign", GROUPS) and st.may_read("speed_limit_sign", GROUPS)
    for label in ("shop_sign", "billboard", "license_plate", "shop_sign_in_sign_group", "advert_board", "car",
                  "unknown_class"):
        assert not st.may_read(label, GROUPS), label
    dets = [det("stop_sign", (0, 0, 40, 40)), det("shop_sign", (0, 0, 90, 90)), det("billboard", (0, 0, 90, 90)),
            det("license_plate", (0, 0, 90, 90)), det("speed_limit_sign", (0, 0, 20, 30))]
    assert st.boxes_to_read(dets, GROUPS, 16) == [0, 4]
    assert st.boxes_to_read(dets, GROUPS, 24) == [0]


def test_replies_are_parsed():
    ok = st.parse_reply('```json\n{"text_present": true, "text": "STOP", "language": "en", "meaning": "stop"}\n```')
    assert ok == {"status": "ok", "text_present": True, "text": "STOP", "language": "en", "meaning": "stop"}
    # Without text, nothing else is kept (a meaning of a sign without text was guessed).
    assert st.parse_reply('{"text_present":false,"meaning":"no entry"}') == {
        "status": "ok", "text_present": False, "text": "", "language": "", "meaning": ""}
    assert st.parse_reply('{"text_present": "no"}')["text_present"] is False
    assert st.parse_reply('{"text_present":true,"text":"Centrum 2 km, Sta')["status"] == "cut_off"
    assert st.parse_reply("I cannot read it.")["status"] == "unparsable"
    assert st.parse_reply('{"text": "x"}')["status"] == "unparsable"


class FakeModel:
    per_call_budget = True
    records_usage = True

    def __init__(self, parallel):
        self.parallel_requests = parallel
        self.in_flight, self.peak, self.lock = 0, 0, threading.Lock()
        self.calls = []

    def infer(self, image_paths, prompt, kind, max_new_tokens=None):
        with self.lock:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            self.calls.append((kind, max_new_tokens, len(image_paths)))
        time.sleep(0.02)
        with self.lock:
            self.in_flight -= 1
        name = Path(image_paths[0]).stem
        return {"responses": [f'{{"text_present":true,"text":"{name}","language":"en","meaning":"m"}}']}


def frames(tmp_path):
    out = []
    for k in range(3):
        path = tmp_path / f"f{k}.png"
        Image.new("RGB", (400, 300)).save(path)
        out.append((f"f{k}", path, [det("stop_sign", (10, 10, 60, 60)), det("shop_sign", (100, 10, 200, 90)),
                                    det("speed_limit_sign", (250, 50, 300, 110))]))
    return out


def test_one_question_per_box_on_a_fixed_schedule(tmp_path):
    model = FakeModel(parallel=True)
    fs = frames(tmp_path)
    records = st.read_many(model, fs, GROUPS, tmp_path / "out", 24, workers=4)
    # Same order every run: frame by frame, box by box; answers stay with their boxes.
    assert [(r["frame"], r["index"]) for r in records] == [(f"f{k}", i) for k in range(3) for i in (0, 2)]
    assert all(r["text"] == f"{r['frame']}_text{r['index']}" for r in records)
    assert fs[1][2][2]["sign_text_read"]["text"] == "f1_text2" and "sign_text_read" not in fs[1][2][1]
    assert 1 < model.peak <= 4
    assert model.calls == [("sign_text", st.ANSWER_TOKENS, 1)] * 6


def test_an_in_process_model_is_asked_one_at_a_time(tmp_path):
    model = FakeModel(parallel=False)
    records = st.read_many(model, frames(tmp_path), GROUPS, tmp_path / "out", 24, workers=16)
    assert len(records) == 6 and model.peak == 1


def test_the_box_reading_decides_the_exported_text():
    read = {"status": "ok", "text_present": True, "text": "STOP", "language": "en", "meaning": ""}
    with_text = {"sign_text": {"text": "old"}, "sign_text_read": read}
    without = {"sign_text": {"text": "old"}, "sign_text_read": {"status": "ok", "text_present": False}}
    broken = {"sign_text": {"text": "old"}, "sign_text_read": {"status": "cut_off"}}
    untouched = {"bbox": [0, 0, 1, 1]}
    assert st.use_as_sign_text([with_text, without, broken, untouched]) == 2
    assert with_text["sign_text"] == {"text": "STOP", "language": "en"}
    assert "sign_text" not in without and broken["sign_text"] == {"text": "old"}
    assert untouched == {"bbox": [0, 0, 1, 1]}
