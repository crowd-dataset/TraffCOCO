"""Other grounders: their replies read back through LocateAnything's own parser; the VLM's boxes are kept only for
the phrases asked and only on the 0 to 1000 grid."""

from types import SimpleNamespace

from PIL import Image

from annotation_pipeline.models.grounding import other_grounders as og
from annotation_pipeline.models.grounding.locate_anything_parser import LocateAnythingParser


def test_phrases_and_reply_read_back_by_the_parser():
    assert og.phrases("car</c>traffic light</c>car</c> </c>bus") == ["car", "traffic light", "bus"]
    reply = og.to_reply([("car", [100, 200, 300, 400]), ("traffic light", [500.4, 0, 520.6, 40])])
    parsed = LocateAnythingParser().parse(reply, None, image_size=(2000, 1000))
    expected = [("car", [200, 200, 600, 400]), ("traffic light", [1000, 0, 1042, 40])]
    assert [(d["object_name"], d["bbox"]) for d in parsed] == expected


def test_vlm_reply_is_filtered():
    reply = ('```json\n[{"label": "Car", "bbox_2d": [10, 20, 30, 40]}, {"label": "tree", "bbox_2d": [1, 2, 3, 4]},'
             ' {"label": "bus", "bbox_2d": [10, 20, 1300, 40]}, {"label": "bus", "bbox_2d": [5, 6]}]\n```')
    boxes, dropped = og.parse_vlm_boxes(reply, ["car", "bus"])
    assert boxes == [("car", [10.0, 20.0, 30.0, 40.0])] and dropped == 3
    assert og.parse_vlm_boxes("no boxes here", ["car"]) == ([], 0)
    assert og.parse_vlm_boxes("[]", ["car"]) == ([], 0)


class FakeServedVLM:
    parallel_requests = True
    loaded = True
    records_usage = True

    def __init__(self):
        self.calls = []

    def infer(self, image_paths, prompt, kind, max_new_tokens=None):
        self.calls.append((kind, prompt, max_new_tokens, len(image_paths)))
        return {"responses": ['[{"label": "stop sign", "bbox_2d": [100, 100, 200, 300]}]']}


def test_vlm_grounder_answers_in_locate_anything_format():
    model = FakeServedVLM()
    grounder = og.VlmBoxGrounder(config=None, model=model)
    replies = grounder.generate_batch([Image.new("RGB", (64, 48)), Image.new("RGB", (64, 48))],
                                      ["stop sign</c>car", ""])
    assert replies == ["<ref>stop sign</ref><box><100><100><200><300></box>", ""]
    assert len(model.calls) == 1 and model.calls[0][0] == og.VLM_BOX_KIND and "stop sign; car" in model.calls[0][1]


def test_backend_choice():
    def config(name):
        return SimpleNamespace(models=SimpleNamespace(grounding_backend=name, grounding_dino={}))

    assert og.build_grounder(config("locate_anything")) is None
    assert isinstance(og.build_grounder(config("vlm_boxes")), og.VlmBoxGrounder)
    gd = og.build_grounder(config("grounding_dino"))
    assert isinstance(gd, og.GroundingDinoGrounder) and gd.box_threshold == 0.4 and gd.model is None
    try:
        og.build_grounder(config("nope"))
    except ValueError as exc:
        assert "nope" in str(exc)
    else:
        raise AssertionError("an unknown backend must fail")
