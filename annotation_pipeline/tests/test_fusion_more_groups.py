"""Fusion with the further groups of the trained or precomputed proposal sources (more_groups)."""

from annotation_pipeline.pipeline.detector_fusion import LAMP_HEAD_LABEL, fuse_proposals

GROUPS = {"traffic_cone": "temporary_object", "streetlight": "road_infrastructure", "pedestrian": "road_user",
          "car": "vehicle", "billboard": "road_infrastructure"}
IDS = {k: i for i, k in enumerate(GROUPS)}


def det(cls, x, oid="o"):
    return {"object_id": f"{oid}{x}", "class_name": cls, "bbox": [x, 0, x + 40, 80]}


def prop(cls, x, label=None, group=None):
    p = {"class_name": cls, "bbox": [x, 0, x + 40, 80], "detector": "src", "detector_label": label or cls,
         "detector_confidence": 0.9}
    if group:
        p["group"] = group
    return p


def test_without_more_groups_a_cone_proposal_is_ignored():
    fused, counts = fuse_proposals([det("traffic_cone", 0)], [prop("traffic_cone", 200)], GROUPS, IDS)
    assert len(fused) == 1 and counts["added"] == 0


def test_more_groups_adds_cones_and_keeps_unconfirmed_teacher_cones():
    fused, counts = fuse_proposals([det("traffic_cone", 0), det("traffic_cone", 400)],
                                   [prop("traffic_cone", 2), prop("traffic_cone", 200)], GROUPS, IDS,
                                   more_groups=True)
    assert counts["matched"] == 1 and counts["added"] == 1 and counts["dropped"] == 0 and len(fused) == 3


def test_more_groups_lamp_heads_are_evidence_only():
    lamp = prop("streetlight", 0, label=LAMP_HEAD_LABEL, group="streetlight")
    lamp["bbox"] = [10, 5, 30, 15]
    fused, counts = fuse_proposals([det("streetlight", 0)], [lamp], GROUPS, IDS, check_lamps=True, more_groups=True)
    assert counts["added"] == 0 and len(fused) == 1 and counts["streetlight_no_lamp"] == 0


def test_more_groups_commercial_sign_counts_as_billboard():
    board = prop("billboard", 0, label="commercial_sign", group="commercial_sign")
    board["bbox"] = [0, 0, 200, 200]
    fused, counts = fuse_proposals([det("pedestrian", 50)], [board], GROUPS, IDS, more_groups=True)
    assert counts["in_billboard"] == 1
    fused, counts = fuse_proposals([det("pedestrian", 50)], [board], GROUPS, IDS)
    assert counts["in_billboard"] == 0
