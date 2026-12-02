"""
Apply the post-verification steps added on 2026-11-28 to an existing COCO export:
the signal-head type (pipeline/signal_type.py) and pedestrians on two-wheelers
becoming riders (conflict_check.align_rider_labels). Both read only the
frame, the box and its label, so an export made before them can be brought
up to date without running the pipeline again.

  python tools/apply_post_steps.py --instances run/outputs/COCO_FORMAT/annotations/instances_final.json \
      --images run/random_frames --out instances_final_post.json

With ``--light-state [CHECKPOINT]`` the lit lamp of upright vehicle lights
is also read by the lamp-state classifier (pipeline/light_state.py), and with
``--two-wheeler [CHECKPOINT]`` motorcycles are told from scooters
(pipeline/two_wheeler.py).

With ``--occupants URL`` (a served scene VLM, e.g. http://127.0.0.1:8011/v1)
pedestrian boxes inside a vehicle box are also asked whether they are
vehicle occupants and dropped when both option orders say so
(pipeline/occupants.py).

Frames are looked up by file name in ``--images``; with ``--vistas DIR``
a missing frame is rebuilt from the Vistas validation JPEG the way
evaluation/vistas/prepare.py made it (1920 px wide, Lanczos).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from annotation_pipeline.pipeline.conflict_check import align_rider_labels  # noqa: E402
from annotation_pipeline.pipeline.light_state import assign_light_states  # noqa: E402
from annotation_pipeline.pipeline.signal_type import assign_signal_types  # noqa: E402
from annotation_pipeline.pipeline.two_wheeler import assign_two_wheeler_types  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instances", required=True, type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--vistas", type=Path, help="Vistas root, to rebuild frames that are not in --images")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--light-state", nargs="?", const="default", metavar="CHECKPOINT",
                        help="also read the lit lamp of upright vehicle lights (pipeline/light_state.py)")
    parser.add_argument("--two-wheeler", nargs="?", const="default", metavar="CHECKPOINT",
                        help="also tell motorcycles from scooters (pipeline/two_wheeler.py)")
    parser.add_argument("--occupants", metavar="URL", help="served VLM for the occupant question")
    parser.add_argument("--vlm", default="Qwen/Qwen3-VL-8B-Instruct", help="model name on that server")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    coco = json.loads(args.instances.read_text(encoding="utf-8"))
    out = copy.deepcopy(coco)
    names = {c["id"]: c["name"].replace(" ", "_") for c in coco["categories"]}
    by_name = {v: k for k, v in names.items()}
    images = {i["id"]: i["file_name"] for i in coco["images"]}
    dets: dict[str, list[dict]] = {}
    for a in out["annotations"]:
        x, y, w, h = a["bbox"]
        d = {"class_name": names[a["category_id"]], "bbox": [x, y, x + w, y + h], "_ann": a}
        dets.setdefault(images[a["image_id"]], []).append(d)

    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for name in dets:
            path = (args.images / name) if args.images else None
            if path is None or not path.exists():
                if not args.vistas:
                    raise SystemExit(f"frame {name} not found")
                im = Image.open(args.vistas / "validation/images" / f"{Path(name).stem}.jpg").convert("RGB")
                s = min(1.0, 1920 / im.width)
                if s < 1:
                    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
                path = Path(tmp) / name
                im.save(path)
            paths.append(path)
        class_ids = dict(by_name)
        signal = assign_signal_types(paths, dets, class_ids, checkpoint=args.checkpoint)
        lamps = None
        if args.light_state:
            lamps = assign_light_states(paths, dets, class_ids,
                                        checkpoint=None if args.light_state == "default" else args.light_state)
        wheels = None
        if args.two_wheeler:
            wheels = assign_two_wheeler_types(paths, dets, class_ids,
                                              checkpoint=None if args.two_wheeler == "default" else args.two_wheeler)
        riders = align_rider_labels(dets, class_ids)
        occupants = None
        if args.occupants:
            from annotation_pipeline.models.vlm.vllm_client import VllmVL
            from annotation_pipeline.pipeline.occupants import drop_vehicle_occupants

            model = VllmVL(args.vlm, url=args.occupants)
            model.load()
            model.max_new_tokens = 8
            occupants = drop_vehicle_occupants(model, paths, dets)
    kept = {id(d["_ann"]) for ds in dets.values() for d in ds}
    out["annotations"] = [a for a in out["annotations"] if id(a) in kept]

    next_id = max(names) + 1
    for ds in dets.values():
        for d in ds:
            a, label = d["_ann"], d["class_name"]
            if label not in by_name:
                by_name[label] = next_id
                out["categories"].append({"id": next_id, "name": label.replace("_", " "), "supercategory": ""})
                next_id += 1
            a["category_id"] = by_name[label]
            for key in ("signal_type", "light_state", "two_wheeler", "alternative_labels", "rider_of"):
                if key in d:
                    a[key] = d[key]
    args.out.write_text(json.dumps(out), encoding="utf-8")
    print(f"signal type {signal}, light state {lamps}, two-wheelers {wheels}, riders {riders}, "
          f"occupants {occupants} -> {args.out}")


if __name__ == "__main__":
    main()
