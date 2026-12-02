"""
Run a trained student detector (Ultralytics YOLO) on the Vistas validation
frames and write its boxes in the group format of
evaluation/vistas/score_groups.py ({frame: [{group, bbox, score, cls}]}).

  python evaluation/student/predict_groups.py --weights runs/teacher/weights/best.pt \
      --vistas ~/datasets/mapillary-vistas --out student_teacher.json [--frames ids.txt]

Frames are rebuilt from the validation JPEGs at 1920 px width, as
evaluation/vistas/prepare.py made them, so the boxes are in gt.json's
coordinates. With ``--images DIR`` (e.g. the IDD evaluation frames) the
frames in DIR are used as they are, so the boxes are in their gt.json's
coordinates. Boxes are kept down to score 0.05; pick the threshold with a
sweep, as for the zero-shot baselines.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

MAX_W = 1920


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--vistas", help="Vistas root: run on its validation images")
    parser.add_argument("--images", type=Path, help="or a folder of evaluation frames (e.g. IDD), used as they are")
    parser.add_argument("--out", required=True)
    parser.add_argument("--frames", help="file listing the frame stems to run (default: all)")
    parser.add_argument("--imgsz", type=int, default=1280)
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    names = model.names
    if args.images:
        images = sorted(q for q in args.images.iterdir() if q.suffix.lower() in (".jpg", ".png"))
    else:
        images = sorted((Path(args.vistas).expanduser() / "validation/images").glob("*.jpg"))
    if args.frames:
        keep = set(Path(args.frames).read_text().split())
        images = [p for p in images if p.stem in keep]
    out = {}
    for k, path in enumerate(images):
        im = Image.open(path).convert("RGB")
        s = 1.0 if args.images else min(1.0, MAX_W / im.width)
        if s < 1:
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        res = model.predict(im, conf=0.05, imgsz=args.imgsz, verbose=False)[0]
        out[path.stem] = [
            {"group": names[int(c)], "bbox": b, "score": round(float(sc), 4), "cls": names[int(c)]}
            for b, sc, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist())
        ]
        if k % 200 == 0:
            print(k, len(images), flush=True)
    Path(args.out).write_text(json.dumps(out))
    print(f"{sum(len(v) for v in out.values())} boxes on {len(out)} frames -> {args.out}")


if __name__ == "__main__":
    main()
