"""
Helper of the rerun harness (tools/rerun/*.sh): the JSON and frame-list work the shell scripts need.

  rerun_helper.py patch CONFIG PATCH [PATCH ...]
      Merge JSON objects key by key into a pipeline config. PATCH is a JSON object, or @FILE to read one.
      An object is merged into an object, any other value replaces the old one, and null removes the key
      (JSON Merge Patch, RFC 7386). With --try the patches are only read, to find mistakes early.
  rerun_helper.py frames DEST --from DIR [--from DIR ...] [--list FILE] [--cached DIR] [--limit N]
      Hard-link input frames into DEST (the random_frames/ of a run folder).
  rerun_helper.py check RUN
      Say whether a run folder is complete: environment, config, checkpoints, SAM 2 files, detector weights,
      frames and saved work. Exit code 1 when something is missing.
  rerun_helper.py merge --gt GT --prefix PREFIX [--ref REF] [--frames LIST] [--signals-as-lights] GROUPS [...]
      Merge the group files of several run folders and cut them and the reference to the same frames.
  rerun_helper.py verdict --max-diff 0.01
      Read the output of evaluation/bootstrap_ci.py on stdin: is the second file the same as the first?
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

MARKER = "rerun_setup.txt"
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp")  # the pipeline's supported_image_extensions
SAVED_WORK = ("pipeline_cache", "locate_anything", "scene_cache")  # what a run from the annotation stage reads
ABSENT = object()


# ---------------------------------------------------------------------------
# patch
# ---------------------------------------------------------------------------

def show(value) -> str:
    if value is ABSENT:
        return "(absent)"
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 90 else text[:87] + "..."


def merge_patch(config: dict, patch: dict, prefix: str = "") -> list[str]:
    """Merge ``patch`` into ``config`` in place, key by key; returns one line per changed key."""
    changes = []
    for key, value in patch.items():
        where = f"{prefix}{key}"
        old = config.get(key, ABSENT)
        if value is None:
            if old is not ABSENT:
                del config[key]
                changes.append(f"{where}: {show(old)} -> (removed)")
        elif isinstance(value, dict) and isinstance(old, dict):
            changes += merge_patch(old, value, where + ".")
        elif old is ABSENT or old != value or type(old) is not type(value):
            config[key] = value
            changes.append(f"{where}: {show(old)} -> {show(value)}")
    return changes


def load_patch(text: str) -> dict:
    source = Path(text[1:]).read_text(encoding="utf-8") if text.startswith("@") else text
    try:
        patch = json.loads(source)
    except json.JSONDecodeError as error:
        raise SystemExit(f"config patch is not JSON ({error}): {text}")
    if not isinstance(patch, dict):
        raise SystemExit(f"config patch must be a JSON object, for example '{{\"num_images\": 0}}': {text}")
    return patch


def cmd_patch(a) -> int:
    patches = [load_patch(text) for text in ([a.config] if a.only_try else []) + a.patches]
    if a.only_try:
        return 0
    path = Path(a.config)
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise SystemExit(f"{path} is not a JSON object")
    changes = [line for patch in patches for line in merge_patch(config, patch)]
    if changes:
        path.write_text(json.dumps(config, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    for line in changes:
        print(f"config: {line}")
    if not changes:
        print("config: no change")
    return 0


# ---------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------

def cmd_fill(a) -> int:
    """Add to CONFIG every top-level key of DEFAULT that CONFIG lacks, with the default's value; keep the rest."""
    config = json.loads(Path(a.config).read_text(encoding="utf-8"))
    default = json.loads(Path(a.default).read_text(encoding="utf-8"))
    missing = sorted(set(default) - set(config))
    for key in missing:
        config[key] = default[key]
    if missing:
        Path(a.config).write_text(json.dumps(config, indent=4) + "\n", encoding="utf-8")
        added = ", ".join(f"{k}={show(default[k])}" for k in missing)
        print("config: added from the code's default.config: " + added)
    return 0


def frame_name(name: str) -> str:
    """A frame's name without its image extension."""
    stem, ext = os.path.splitext(name)
    return stem if ext.lower() in IMAGE_EXT else name


def images(folder: Path) -> tuple[dict[str, Path], list[str]]:
    """({frame name: path}, [broken links]) of the images in ``folder``."""
    found, broken = {}, []
    for entry in sorted(folder.iterdir()):
        if entry.name.startswith(".") or entry.suffix.lower() not in IMAGE_EXT:
            continue
        if entry.is_file():
            found.setdefault(entry.stem, entry)
        elif entry.is_symlink():
            broken.append(entry.name)
    return found, broken


def link_frame(src: Path, dst: Path) -> str:
    """Hard-link ``src`` to ``dst`` (a link stays a link); copy only where a hard link is impossible."""
    if dst.exists() or dst.is_symlink():
        return "kept"  # never write through a file that is already there: it may be a hard link
    try:
        try:
            os.link(src, dst, follow_symlinks=False)
        except NotImplementedError:
            os.link(src, dst)
        return "linked"
    except OSError:
        if src.is_symlink():
            os.symlink(os.path.realpath(src), dst)
            return "linked"
        shutil.copy2(src, dst)
        return "copied"


def cmd_frames(a) -> int:
    found: dict[str, Path] = {}
    for folder in a.sources:
        here, broken = images(Path(folder))
        if broken:
            print(f"frames: {len(broken)} broken links in {folder}, for example {broken[0]}")
        for name, path in here.items():
            found.setdefault(name, path)
    names = set(found)
    notes = [f"{len(found)} in the frame folders"]
    wanted = cached = None
    if a.list:
        wanted = {frame_name(line.strip()) for line in Path(a.list).read_text().splitlines() if line.strip()}
        names &= wanted
        notes.append(f"{len(wanted)} in the list")
    if a.cached:
        cached = {p.stem for p in Path(a.cached).glob("*.json")}
        names &= cached
        notes.append(f"{len(cached)} with saved work")
    if cached is not None:
        lost = sorted((cached if wanted is None else cached & wanted) - set(found))
        if lost:
            print(f"frames: no image for {len(lost)} frames with saved work, for example {lost[0]}")
    chosen = sorted(names)
    if a.limit:
        chosen = chosen[:a.limit]
        notes.append(f"limit {a.limit}")
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    how = {"linked": 0, "copied": 0, "kept": 0}
    for name in chosen:
        how[link_frame(found[name], dest / found[name].name)] += 1
    extra = "".join(f", {count} {word}" for word, count in how.items() if count and word != "linked")
    print(f"frames: {len(chosen)} in {dest} ({'; '.join(notes)}{extra})")
    if not chosen:
        print("frames: none selected", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------

def read_marker(run: Path) -> dict[str, str]:
    """The key=value lines setup.sh wrote into the run folder (the last value of a key wins)."""
    path = run / MARKER
    if not path.is_file():
        return {}
    pairs = (line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)
    return {key.strip(): value.strip() for key, value in pairs}


def classifier_checkpoints(run: Path) -> list[Path]:
    """The checkpoint each small classifier of this code version loads: models/<name>/<name>.pt."""
    models = run / "annotation_pipeline" / "models"
    if not models.is_dir():
        return []
    return sorted(d / f"{d.name}.pt" for d in models.iterdir() if (d / f"{d.name}_classifier.py").is_file())


def filled(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def grounding(run: Path, stem: str) -> bool:
    """Does the frame have saved grounding that is not empty? Without it the annotation stage fails for the frame."""
    try:
        return bool(json.loads((run / "outputs" / "locate_anything" / "parsed" / f"{stem}.json").read_text()))
    except (OSError, ValueError):
        return False


def last_line(path: Path) -> str:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines() if path.is_file() else []
    return lines[-1].strip() if lines else ""


def check_run(run: Path) -> tuple[list[str], list[str]]:
    """(facts, problems) of a run folder. A problem is something that would make the run fail, fetch a
    file from the internet, or silently skip a step."""
    facts, problems = [], []
    marker = read_marker(run)
    if marker:
        facts.append(f"made by setup.sh on {marker.get('made', '?')} from {marker.get('code', '?')}")
    else:
        facts.append(f"not made by setup.sh (no {MARKER})")
    if not (run / "main.py").is_file():
        problems.append("main.py is missing: not a copy of the pipeline's code")
    for rel in (".venv/bin/python", "_stub", "secret"):
        path = run / rel
        if not path.exists():
            top = run / rel.split("/")[0]
            problems.append(f"{rel} is missing" + (f" ({top.name} is a broken link)" if top.is_symlink() else ""))
    try:
        config = json.loads((run / "config").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        problems.append(f"config cannot be read: {error}")
        return facts, problems

    backend = config.get("scene_understanding_backend")
    url = (config.get("scene_understanding") or {}).get("vllm_url", "http://127.0.0.1:8011/v1")
    facts.append(f"scene VLM backend {backend}" + (f" at {url}" if backend == "vllm" else ""))

    models = run / "annotation_pipeline" / "models"
    have = []
    for checkpoint in classifier_checkpoints(run):
        step = checkpoint.parent.name
        if not config.get(f"run_{step}", True):
            continue
        if filled(checkpoint):
            have.append(checkpoint.name)
        else:
            problems.append(f"{checkpoint.relative_to(run)} is missing: the {step} step would be skipped silently")
    facts.append("classifier checkpoints: " + (", ".join(have) or "none"))

    if config.get("run_segmentation", True) and config.get("segmentation_backend", "sam2") == "sam2":
        weights = (config.get("segmentation") or {}).get("sam2_model_id", "sam2.1_hiera_large") + ".pt"
        for rel, ok in (("sam2_repo", (models / "segmentation" / "sam2_repo").is_dir()),
                        (weights, filled(models / "segmentation" / weights))):
            if not ok:
                problems.append(f"annotation_pipeline/models/segmentation/{rel} is missing: "
                                "the pipeline would try to fetch it, and masks fail offline")
        facts.append(f"SAM 2 weights {weights}")

    proposals = config.get("detector_proposals") or {}
    if proposals.get("enabled"):
        detectors = proposals.get("detectors") or ["yolo", "panoptic"]
        if "yolo" in detectors:
            weights = str(proposals.get("yolo_weights", ""))
            if not (os.path.isabs(weights) and filled(Path(weights))):
                problems.append(f"detector_proposals.yolo_weights is '{weights}': it must be the full path of a "
                                "file that exists (a bare name makes Ultralytics download the weights)")
            facts.append(f"detector proposals on, YOLO weights {weights}")
        if "trained" in detectors:
            # The trained detector's weights: an absolute path, or one inside the run folder (the default).
            weights = str(proposals.get("trained_weights") or "")
            path = Path(weights) if os.path.isabs(weights) else run / weights
            if not (weights and filled(path)):
                problems.append(f"detector_proposals.trained_weights is '{weights}': no such file in the run folder "
                                "or at that path (add it with --add)")
            facts.append(f"detector proposals on, trained detector weights {weights}")
    else:
        facts.append("detector proposals off")

    frames_dir = run / "random_frames"
    frames, broken = images(frames_dir) if frames_dir.is_dir() else ({}, [])
    if broken:
        problems.append(f"{len(broken)} frames are broken links, for example {broken[0]}")
    limit = config.get("num_images", 0)
    if not frames:
        if config.get("download_random_frames"):
            facts.append("no frames: the pipeline samples and downloads its own (download_random_frames is true)")
        else:
            problems.append("random_frames/ has no images and download_random_frames is false: nothing to label")
    else:
        facts.append(f"{len(frames)} frames")
        if isinstance(limit, int) and 0 < limit < len(frames):
            problems.append(f"num_images is {limit} but there are {len(frames)} frames: only the first {limit} "
                            "would be labelled (patch num_images, 0 means all, or build with --limit)")

    stage = marker.get("start_stage", "")
    facts.append(f"starts at the {stage} stage" if stage else "starts from the beginning")
    if stage == "annotation":
        for part in SAVED_WORK:
            if not (run / "outputs" / part).is_dir():
                problems.append(f"outputs/{part} is missing: a run from the annotation stage needs it")
        with_work = {p.stem for p in (run / "outputs" / "pipeline_cache").glob("*.json")} & set(frames)
        empty = sum(not grounding(run, stem) for stem in with_work)
        note = f"; the saved grounding of {empty} is empty: they will log 'Annotation failed'" if empty else ""
        facts.append(f"saved work for {len(with_work)} of {len(frames)} frames{note}")
        if frames and not with_work:
            problems.append("none of the frames has saved work in outputs/pipeline_cache")

    end = last_line(run / "run.log")
    if end.startswith("EXIT "):
        facts.append(f"last run ended with {end}")
    elif (run / "run.log").is_file():
        facts.append("run.log has no EXIT line: a run is going on or was cut off")
    return facts, problems


def cmd_check(a) -> int:
    run = Path(a.run)
    if not run.is_dir():
        raise SystemExit(f"{run} is not a folder")
    facts, problems = check_run(run.resolve())
    print(f"check of {run}:")
    for line in facts:
        print(f"  {line}")
    for line in problems:
        print(f"  PROBLEM: {line}")
    print(f"  {'NOT complete: ' + str(len(problems)) + ' problem(s)' if problems else 'complete'}")
    return 1 if problems else 0


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------

def as_lights(groups: dict) -> dict:
    """IDD does not tell pedestrian signals from vehicle lights: score both as traffic_light."""
    return {frame: [dict(box, group="traffic_light") if box["group"] == "ped_bike_signal" else box for box in boxes]
            for frame, boxes in groups.items()}


def cmd_merge(a) -> int:
    gt_frames = set(json.loads(Path(a.gt).read_text()))
    run: dict[str, list] = {}
    twice = 0
    for path in a.groups:
        part = json.loads(Path(path).read_text())
        twice += len(run.keys() & part.keys())
        run.update(part)
    frames = set(run) & gt_frames
    ref = None
    if a.ref:
        ref = json.loads(Path(a.ref).read_text())
        frames &= set(ref)
    if a.frames:
        frames &= set(Path(a.frames).read_text().split())
    chosen = sorted(frames)
    name = Path(a.prefix).name
    sizes = f"this run has {len(run)}" + (f", the reference {len(ref)}" if ref is not None else "")
    print(f"{name}: {len(chosen)} frames scored ({sizes}, the ground truth {len(gt_frames)})")
    if twice:
        print(f"{name}: {twice} frames are in more than one run folder; the last one given counts")
    if not chosen:
        print(f"{name}: no frame is in the run, the ground truth and the reference at once", file=sys.stderr)
        return 1
    files = {"run": run} if ref is None else {"run": run, "ref": ref}
    for kind, data in files.items():
        cut = {frame: data[frame] for frame in chosen}
        Path(f"{a.prefix}_{kind}.json").write_text(json.dumps(as_lights(cut) if a.signals_as_lights else cut))
    Path(f"{a.prefix}_frames.txt").write_text("\n".join(chosen) + "\n")
    return 0


# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------

DIFFERENCE = re.compile(r"first minus this ([+-]\d+\.\d+) \[([+-]\d+\.\d+), ([+-]\d+\.\d+)\]")


def same_as_first(text: str, max_diff: float) -> list[tuple[bool, str]]:
    """For every comparison line of bootstrap_ci.py: (same?, the difference as printed). The same means
    an F1 difference of at most ``max_diff`` whose 95% interval includes zero."""
    verdicts = []
    for found in DIFFERENCE.finditer(text):
        diff, low, high = (float(v) for v in found.groups())
        verdicts.append((abs(diff) <= max_diff + 1e-9 and low <= 0 <= high, found.group(0)))
    return verdicts


def cmd_verdict(a) -> int:
    """Judges the first comparison only: score.sh puts the reference first and the run second."""
    verdicts = same_as_first(sys.stdin.read(), a.max_diff)
    if not verdicts:
        print("CHECK: no comparison with a reference found in the scores")
        return 2
    same, line = verdicts[0]
    rule = f"rule: F1 difference at most {a.max_diff:g} and its interval includes 0"
    print(f"CHECK{' ' + a.label if a.label else ''}: {'PASS' if same else 'FAIL'} ({line}; {rule})")
    return 0 if same else 1


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("patch")
    p.add_argument("--try", dest="only_try", action="store_true", help="only read the patches")
    p.add_argument("config")
    p.add_argument("patches", nargs="*")
    p.set_defaults(handler=cmd_patch)

    p = sub.add_parser("fill")
    p.add_argument("config")
    p.add_argument("default")
    p.set_defaults(handler=cmd_fill)

    p = sub.add_parser("frames")
    p.add_argument("dest")
    p.add_argument("--from", dest="sources", action="append", required=True)
    p.add_argument("--list")
    p.add_argument("--cached", help="a pipeline_cache folder: take only the frames that have a file in it")
    p.add_argument("--limit", type=int)
    p.set_defaults(handler=cmd_frames)

    p = sub.add_parser("check")
    p.add_argument("run")
    p.set_defaults(handler=cmd_check)

    p = sub.add_parser("merge")
    p.add_argument("--gt", required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--ref")
    p.add_argument("--frames")
    p.add_argument("--signals-as-lights", action="store_true")
    p.add_argument("groups", nargs="+")
    p.set_defaults(handler=cmd_merge)

    p = sub.add_parser("verdict")
    p.add_argument("--max-diff", type=float, default=0.01)
    p.add_argument("--label", default="")
    p.set_defaults(handler=cmd_verdict)

    a = ap.parse_args(argv)
    return a.handler(a)


if __name__ == "__main__":
    sys.exit(main())
