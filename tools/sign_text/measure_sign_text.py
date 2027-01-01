"""
Measure the text read per traffic-sign box on finished run folders, without running the pipeline again.

  python tools/sign_text/measure_sign_text.py read --run RUN [--run RUN ...] --out OUT [--min-side 16]
         [--workers 16] [--model Qwen/Qwen3-VL-8B-Instruct] [--url http://127.0.0.1:8011/v1]
  python tools/sign_text/measure_sign_text.py summary --out OUT [--sides 16 24 32]
  python tools/sign_text/measure_sign_text.py sample --out OUT --min-side 24 [--seed 0] [--reviewer 200] [--person 100]
  python tools/sign_text/measure_sign_text.py compare --a OUT_A --b OUT_B [--min-side 24]

``read`` takes each run's final export (``outputs/COCO_FORMAT/annotations/instances_final.json``), its frames
(``random_frames/``) and its ontology, and asks the question of annotation_pipeline/pipeline/sign_text_read.py for
every traffic-sign box whose shorter side is at least ``--min-side``, ``--workers`` questions at a time on the
stage's fixed schedule, against a served VLM. One record per box goes to ``OUT/<run name>.jsonl`` (with the seconds
of its question), the crops to ``OUT/crops``, the frames to ``OUT/<run name>_frames.json`` and the wall seconds of
the whole run to ``OUT/<run name>_wall.json``. A run already read is skipped.

``summary`` prints, for every minimum short side in ``--sides`` (the boxes of a larger side are a subset of those
read): frames, boxes asked, boxes per frame, seconds per frame, the shares of answers that are unparsable or cut
off, and the share that reports text. Seconds per frame are the summed seconds of the questions divided by the
frames; when the run's wall time was recorded, the wall seconds per frame of all boxes read are given as well. It
writes ``OUT/summary.json``.

``compare`` matches the boxes of two outputs (same run, frame and box) of at least ``--min-side`` and gives the share
where both parsed answers agree on text_present, and on the text (compared without case, line separators and extra
spaces) among the boxes where both report text.

``sample`` draws the judging samples among the parsed answers of boxes of at least ``--min-side``, with a fixed seed:
``OUT/sample_reviewer.csv`` (``--reviewer`` answers) and ``OUT/sample_person.csv`` (the first ``--person`` of them,
so the two judgements can be compared on the same answers). Nothing is judged here.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

EXPORT = "outputs/COCO_FORMAT/annotations/instances_final.json"
ONTOLOGY = "annotation_pipeline/models/ontology/traffic_ontology_v2.json"


def run_detections(run: Path) -> tuple[dict[str, list[dict]], dict[str, str], dict[str, Path]]:
    """Detections per frame (xyxy boxes, class names), the class groups and the frame paths of a run folder."""
    data = json.loads((run / EXPORT).read_text())
    names = {c["id"]: c["name"].replace(" ", "_") for c in data["categories"]}
    files = {i["id"]: i["file_name"] for i in data["images"]}
    dets: dict[str, list[dict]] = {Path(f).name: [] for f in files.values()}
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        dets[Path(files[a["image_id"]]).name].append({"class_name": names[a["category_id"]],
                                                      "bbox": [x, y, x + w, y + h], "annotation_id": a.get("id")})
    classes = json.loads((run / ONTOLOGY).read_text())["classes"]
    groups = {c["class_name"]: c.get("super_category") or "" for c in classes}
    frames = {p.name: p for p in (run / "random_frames").iterdir()}
    return dets, groups, frames


def read(a) -> int:
    from annotation_pipeline.models.vlm.vllm_client import VllmVL
    from annotation_pipeline.pipeline.sign_text_read import read_many

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = VllmVL(a.model, url=a.url)
    model.load()
    for run in map(Path, a.run):
        target = out / f"{run.name}.jsonl"
        if target.exists():
            print(f"{run.name}: already read, skipped")
            continue
        dets, groups, frames = run_detections(run)
        started = time.perf_counter()
        records = read_many(model, [(Path(n).stem, frames[n], dets[n]) for n in sorted(dets)], groups, out,
                            a.min_side, a.workers)
        wall = time.perf_counter() - started
        lines = [json.dumps(dict(r, run=run.name)) for r in records]
        (out / f"{run.name}_frames.json").write_text(json.dumps({n: None for n in sorted(dets)}, indent=1))
        (out / f"{run.name}_wall.json").write_text(json.dumps({"frames": len(dets), "boxes": len(records),
                                                               "min_side": a.min_side, "workers": a.workers,
                                                               "seconds": round(wall, 2)}))
        target.write_text("\n".join(lines) + ("\n" if lines else ""))
        print(f"{run.name}: {len(dets)} frames, {len(lines)} boxes read")
    return 0


def records(out: Path) -> tuple[list[dict], dict[str, int]]:
    rows, frames = [], {}
    for path in sorted(out.glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        frames[path.stem] = len(json.loads((out / f"{path.stem}_frames.json").read_text()))
    return rows, frames


def summary(a) -> int:
    out = Path(a.out)
    rows, frames = records(out)
    table = {}
    print("min side | frames | boxes asked | boxes per frame | question seconds per frame | wall seconds per frame "
          "(all boxes read) | unparsable | cut off | reports text")
    for side in a.sides:
        for run in sorted(frames) + ["all"]:
            mine = [r for r in rows if r["short_side"] >= side and (run == "all" or r["run"] == run)]
            n_frames = sum(frames.values()) if run == "all" else frames[run]
            n = len(mine)
            runs = sorted(frames) if run == "all" else [run]
            walls = [json.loads(p.read_text()) for p in (out / f"{r}_wall.json" for r in runs) if p.exists()]
            # The wall time covers every box read, so it is given only at the side the run was read with.
            wall = None
            if len(walls) == len(runs) and all(w["min_side"] == side for w in walls):
                wall = sum(w["seconds"] for w in walls) / n_frames
            entry = {"frames": n_frames, "boxes": n, "boxes_per_frame": n / n_frames,
                     "wall_seconds_per_frame": wall,
                     "seconds_per_frame": sum(r["seconds"] for r in mine) / n_frames,
                     "unparsable": sum(r["status"] == "unparsable" for r in mine) / n if n else 0.0,
                     "cut_off": sum(r["status"] == "cut_off" for r in mine) / n if n else 0.0,
                     "reports_text": sum(bool(r.get("text_present")) for r in mine) / n if n else 0.0}
            table[f"{side:g} {run}"] = entry
            print(f"{side:g} {run} | {n_frames} | {n} | {entry['boxes_per_frame']:.2f} | "
                  f"{entry['seconds_per_frame']:.2f} | "
                  f"{'-' if wall is None else format(wall, '.2f')} | {entry['unparsable']:.1%} | "
                  f"{entry['cut_off']:.1%} | {entry['reports_text']:.1%}")
    (out / "summary.json").write_text(json.dumps(table, indent=1))
    return 0


def sample(a) -> int:
    out = Path(a.out)
    rows, _ = records(out)
    pool = sorted((r for r in rows if r["short_side"] >= a.min_side and r["status"] == "ok"),
                  key=lambda r: (r["run"], r["frame"], r["index"]))
    random.Random(a.seed).shuffle(pool)
    chosen = pool[:a.reviewer]
    fields = ["run", "frame", "index", "label", "short_side", "crop", "text_present", "text", "language", "meaning"]
    for name, part in (("sample_reviewer.csv", chosen), ("sample_person.csv", chosen[:a.person])):
        with open(out / name, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fields, extrasaction="ignore")
            writer.writeheader()
            for r in part:
                writer.writerow(dict(r, crop=f"crops/{r['frame']}_text{r['index']}.png"))
    print(f"{len(pool)} parsed answers of boxes of at least {a.min_side:g} px; seed {a.seed}: "
          f"{len(chosen)} for the reviewer, {min(a.person, len(chosen))} of them for a person")
    return 0


def norm(text: str) -> str:
    """Text without case, with line separators ("/", "|", new lines) and repeated spaces as one space."""
    return " ".join(re.sub(r"[/|]", " ", str(text or "")).casefold().split())


def compare(a) -> int:
    ra, _ = records(Path(a.a))
    rb, _ = records(Path(a.b))
    key = {(r["run"], r["frame"], r["index"]): r for r in rb}
    pairs = [(r, key[(r["run"], r["frame"], r["index"])]) for r in ra
             if r["short_side"] >= a.min_side and (r["run"], r["frame"], r["index"]) in key]
    both = [(x, y) for x, y in pairs if x["status"] == "ok" and y["status"] == "ok"]
    present = sum(x["text_present"] == y["text_present"] for x, y in both)
    texts = [(x, y) for x, y in both if x["text_present"] and y["text_present"]]
    same = sum(norm(x["text"]) == norm(y["text"]) for x, y in texts)
    result = {"boxes_matched": len(pairs), "both_parsed": len(both),
              "text_present_agree": present / len(both) if both else None,
              "both_report_text": len(texts), "text_agree": same / len(texts) if texts else None}
    print(json.dumps(result))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("read")
    p.add_argument("--run", action="append", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--min-side", type=float, default=16.0)
    p.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--url", default="http://127.0.0.1:8011/v1")
    p.add_argument("--workers", type=int, default=16)
    p.set_defaults(handler=read)
    p = sub.add_parser("compare")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--min-side", type=float, default=24.0)
    p.set_defaults(handler=compare)
    p = sub.add_parser("summary")
    p.add_argument("--out", required=True)
    p.add_argument("--sides", type=float, nargs="+", default=[16, 24, 32])
    p.set_defaults(handler=summary)
    p = sub.add_parser("sample")
    p.add_argument("--out", required=True)
    p.add_argument("--min-side", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reviewer", type=int, default=200)
    p.add_argument("--person", type=int, default=100)
    p.set_defaults(handler=sample)
    a = ap.parse_args(argv)
    return a.handler(a)


if __name__ == "__main__":
    sys.exit(main())
