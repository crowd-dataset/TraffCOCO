"""
Ask the verification questions of finished pipeline runs again, with another
scene VLM or with a changed image or prompt, and score the answers against
the human labels.

  python evaluation/verifier_replay.py --runs RUN [RUN ...] --gt gt.json --out answers.json
         [--frames ids.txt] [--groups a,b,...] [--kinds verify,mover_verify,...] [--per-kind N]
         [--backend vllm --url http://127.0.0.1:8011/v1 --model Qwen/Qwen3-VL-8B-Instruct]
         [--backend qwen_drive --model-dir Qwen-Drive-1.0-4B]
         [--change none|swap_red_green|grey|mirror_box|blur_box|country=NAME]
  python evaluation/verifier_replay.py --score answers.json [more.json ...]

A RUN is a pipeline run folder (``outputs/conflict_check/<frame>.json`` logs
each question: its kind, box, candidate classes and replies; the frames are
in ``random_frames``). Each question is asked as the pipeline asks it
(annotation_pipeline/pipeline/conflict_check.py: the same crop with the box
in red, the same options and both option orders, the same rule for turning
the two replies into an answer), so with the pipeline's model and no change
the replay repeats the run.

The box is matched to the human label of highest overlap (IoU >= 0.5, as
in evaluation/vistas/score_groups.py); a box with no match is not a real
object. An answer is right when it keeps a real object in its group (or
relabels it within the group) or drops a box that is not a real object.
Traffic-light questions on Bosch frames are also scored for the lamp state
(Red, Yellow, Green, off).

Changes, made to the frame before the crop is cut:

* swap_red_green: red and green channels swapped (a red lamp looks green);
  the lamp state should follow the pixels;
* grey: no colour at all;
* mirror_box: the box's content mirrored left to right (shape and colour
  kept, text unreadable);
* blur_box: the box's content blurred (only the surroundings stay sharp);
* country=NAME: the prompt starts "This photo was taken in NAME." (the
  pipeline never tells the VLM where a frame is from).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "vistas"))

from annotation_pipeline.pipeline import conflict_check as cc  # noqa: E402
from groups import pred_groups  # noqa: E402
from score_groups import m  # noqa: E402

KINDS = ("verify", "mover_verify", "extra_box", "rider_type", "light_state")
STATE = {"traffic_light_red": "Red", "traffic_light_yellow": "Yellow", "traffic_light_green": "Green",
         "traffic_light_off": "off"}
SWAPPED = {"Red": "Green", "Green": "Red", "Yellow": "Yellow", "off": "off"}


# ----------------------------------------------------------------------
# Models: anything with infer(image_paths=[path], prompt=...) -> {"responses": [text]}
# ----------------------------------------------------------------------

class QwenDrive:
    """Qwen-Drive-1.0 (VQA mode: the VLM alone, no planner)."""

    parallel_requests = False

    def __init__(self, model_dir: str, max_new_tokens: int = 32) -> None:
        import torch
        from qwen_drive import QwenDriveForPlanning

        self.model = QwenDriveForPlanning.from_pretrained(
            model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
        self.max_new_tokens = max_new_tokens

    def infer(self, image_paths, prompt):
        with Image.open(image_paths[0]) as image:
            out = self.model.generate_text([image.convert("RGB")], prompt, max_new_tokens=self.max_new_tokens)
        return {"responses": [out.text]}


class Prefixed:
    """Wrap a model so every prompt starts with ``prefix``."""

    def __init__(self, model, prefix: str) -> None:
        self.model, self.prefix = model, prefix
        self.parallel_requests = getattr(model, "parallel_requests", False)

    def infer(self, image_paths, prompt):
        return self.model.infer(image_paths=image_paths, prompt=self.prefix + prompt)


def load_model(a):
    if a.backend == "qwen_drive":
        sys.path.insert(0, str(Path(a.model_dir).resolve().parent / "qwen-drive" / "src"))
        model = QwenDrive(a.model_dir)
    else:
        from annotation_pipeline.models.vlm.vllm_client import VllmVL

        model = VllmVL(a.model, url=a.url)
        model.load()
        model.max_new_tokens = cc.ANSWER_TOKENS
        model.parallel_requests = True
    if a.change.startswith("country="):
        model = Prefixed(model, f"This photo was taken in {a.change.split('=', 1)[1]}. ")
    return model


# ----------------------------------------------------------------------
# Questions
# ----------------------------------------------------------------------

def change_frame(image: Image.Image, box, change: str) -> Image.Image:
    image = image.convert("RGB")
    if change == "swap_red_green":
        r, g, b = image.split()
        return Image.merge("RGB", (g, r, b))
    if change == "grey":
        return image.convert("L").convert("RGB")
    if change in ("mirror_box", "blur_box"):
        x1, y1, x2, y2 = (round(v) for v in box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.width, max(x2, x1 + 1)), min(image.height, max(y2, y1 + 1))
        part = image.crop((x1, y1, x2, y2))
        if change == "mirror_box":
            part = part.transpose(Image.FLIP_LEFT_RIGHT)
        else:
            part = part.filter(ImageFilter.GaussianBlur(max(2.0, 0.15 * min(x2 - x1, y2 - y1))))
        image = image.copy()
        image.paste(part, (x1, y1))
    return image


def options_of(q: dict, class_groups: dict) -> tuple[list | None, int]:
    """The ``extra`` options and crop window of a logged question (not logged; rebuilt as find_conflicts)."""

    kind, own = q["kind"], q["candidates"][0]
    if kind in ("extra_box", "mover_verify"):
        return [cc.SEVERAL_OBJECTS, cc.NOT_A_MOVER], 0
    if kind == "verify":
        if class_groups.get(own) == cc.SIGN_GROUP:
            return [cc.NOT_A_SIGN, cc.SEVERAL_OBJECTS], cc.SIGN_MIN_WINDOW
        if own == cc.STREETLIGHT:
            return [cc.NOT_A_LAMP, cc.SEVERAL_OBJECTS], 0
        return [cc.SEVERAL_OBJECTS], 0
    return None, 0


def truth_of(gt_boxes: list, box, only: set | None = None) -> dict | None:
    best, hit = 0.0, None
    for g in gt_boxes:
        if only and g["group"] not in only and g["group"] != "ignore":
            continue
        v = m(box, g)
        if v > best:
            best, hit = v, g
    return hit if best >= 0.5 else None


def collect(a, gt: dict, class_groups: dict) -> list[dict]:
    keep = set(Path(a.frames).read_text().split()) if a.frames else None
    only = set(a.groups.split(",")) if a.groups else None
    kinds = set(a.kinds.split(","))
    by_kind = defaultdict(list)
    for run in a.runs:
        run = Path(run)
        frames = {p.stem: p for p in (run / "random_frames").iterdir()}
        for log in sorted((run / "outputs" / "conflict_check").glob("*.json")):
            stem = log.stem
            if stem not in gt or stem not in frames or (keep is not None and stem not in keep):
                continue
            for q in json.loads(log.read_text()):
                if q.get("kind") not in kinds or not q.get("bbox") or not q.get("candidates"):
                    continue
                # Only boxes whose own class the labels can tell right from wrong.
                own = pred_groups(q["candidates"][0], class_groups.get(q["candidates"][0])) or set()
                if not own or (only and not own & only):
                    continue
                hit = truth_of(gt[stem]["boxes"], q["bbox"], only)
                by_kind[q["kind"]].append({
                    "frame": stem, "path": str(frames[stem]), "kind": q["kind"], "bbox": q["bbox"],
                    "candidates": q["candidates"], "logged": q.get("answer"),
                    "logged_replies": q.get("replies"),
                    "truth_group": hit["group"] if hit else None, "truth_name": hit.get("name") if hit else None,
                })
    rng = random.Random(0)
    out = []
    for kind, qs in sorted(by_kind.items()):
        if a.per_kind and len(qs) > a.per_kind:
            qs = rng.sample(qs, a.per_kind)
        out += qs
    return out


def replay(a) -> None:
    gt = json.loads(Path(a.gt).read_text())
    ontology = json.loads(Path(a.ontology).read_text())["classes"]
    class_groups = {e["class_name"]: e.get("super_category") or "" for e in ontology}
    questions = collect(a, gt, class_groups)
    print(f"{len(questions)} questions: {dict(Counter(q['kind'] for q in questions))}", flush=True)
    model = load_model(a)
    tmp = Path(tempfile.mkdtemp(prefix="replay_"))

    def ask(k: int) -> dict:
        q = questions[k]
        extra, window = options_of(q, class_groups)
        with Image.open(q["path"]) as image:
            frame = change_frame(image, q["bbox"], a.change)
        crop = cc.make_crop(frame, tuple(q["bbox"]), tmp / f"{k}.png", window)
        try:
            answer, replies = cc._consistent_answer(model, crop, list(q["candidates"]), q["kind"], extra)
        except Exception as exc:  # a failed request counts as no answer
            answer, replies = None, [f"error: {exc}"]
        crop.unlink(missing_ok=True)
        return dict(q, answer=answer, replies=replies)

    workers = 16 if getattr(model, "parallel_requests", False) else 1
    done = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, result in enumerate(pool.map(ask, range(len(questions)))):
            done.append(result)
            if k % 200 == 0:
                print(k, len(questions), flush=True)
    meta = {"change": a.change, "backend": a.backend, "model": a.model_dir or a.model}
    Path(a.out).write_text(json.dumps({"meta": meta, "questions": done, "class_groups": class_groups}))
    score([a.out])


# ----------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------

def outcome(q: dict) -> tuple[bool, str]:
    """(dropped, label after the question)."""

    answer, own = q["answer"], q["candidates"][0]
    if answer in cc.DROP_ANSWERS:
        return True, own
    return False, answer or own


def score(paths: list[str]) -> None:
    for path in paths:
        data = json.loads(Path(path).read_text())
        meta, groups = data["meta"], data["class_groups"]
        rows = defaultdict(Counter)
        lamps = Counter()
        for q in data["questions"]:
            dropped, label = outcome(q)
            truth = q["truth_group"]
            if truth == "ignore":
                continue
            r = rows[q["kind"]]
            if truth is None:
                r["false"] += 1
                r["false_dropped"] += dropped
            else:
                r["real"] += 1
                r["real_right"] += (not dropped) and truth in (pred_groups(label, groups.get(label)) or set())
            r["same_as_logged"] += q["answer"] == q["logged"]
            r["n"] += 1
            if q["kind"] == "light_state" and q["truth_name"] in SWAPPED:
                said = STATE.get(label) if not dropped else "dropped"
                lamps["n"] += 1
                lamps["stated"] += said in SWAPPED
                lamps["right"] += said == q["truth_name"]
                lamps["right_if_swapped"] += said == SWAPPED[q["truth_name"]]
                lamps["flip_target"] += q["truth_name"] in ("Red", "Green")
                lamps["followed_pixels"] += q["truth_name"] in ("Red", "Green") and said == SWAPPED[q["truth_name"]]
        print(f"== {path}: {meta}")
        total = Counter()
        for kind, r in sorted(rows.items()):
            total.update(r)
            print(f"  {kind:14s} real {r['real']:5d} kept right {r['real_right'] / max(1, r['real']):6.1%} | "
                  f"not real {r['false']:5d} dropped {r['false_dropped'] / max(1, r['false']):6.1%} | "
                  f"same answer as the run {r['same_as_logged'] / max(1, r['n']):6.1%}")
        if total:
            right = total["real_right"] + total["false_dropped"]
            kept = total["real_right"] / max(1, total["real"])
            print(f"  {'all':14s} real {total['real']:5d} kept right {kept:6.1%} | "
                  f"not real {total['false']:5d} dropped {total['false_dropped'] / max(1, total['false']):6.1%} | "
                  f"right {right / max(1, total['n']):6.1%}")
        if lamps["n"]:
            print(f"  lamp state: {lamps['n']} Bosch lights, state given {lamps['stated'] / lamps['n']:.1%}, "
                  f"right {lamps['right'] / max(1, lamps['stated']):.1%} of given, "
                  f"red/green read as the swapped colour "
                  f"{lamps['followed_pixels'] / max(1, lamps['flip_target']):.1%}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", nargs="+", help="only score these answer files")
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--gt")
    ap.add_argument("--frames")
    ap.add_argument("--ontology", default=str(ROOT / "annotation_pipeline/models/ontology/traffic_ontology_v2.json"))
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--groups", help="only the groups the labels cover (IDD, Bosch)")
    ap.add_argument("--per-kind", type=int, default=0, help="at most this many questions of each kind (random)")
    ap.add_argument("--backend", choices=["vllm", "qwen_drive"], default="vllm")
    ap.add_argument("--url", default="http://127.0.0.1:8011/v1")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--model-dir")
    ap.add_argument("--change", default="none")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.score:
        score(a.score)
    else:
        replay(a)


if __name__ == "__main__":
    main()
