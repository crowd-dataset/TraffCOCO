"""Stand-ins for the tests of the rerun harness: a small finished run folder, a commit archive, and
command stubs (tmux, curl, the pipeline's Python) so that no test needs a GPU, a server or a tmux session."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import tarfile
from pathlib import Path

RERUN = Path(__file__).resolve().parents[1]
REPO = RERUN.parents[1]
MODELS = "annotation_pipeline/models"

# The pipeline's Python: notes how it was called, prints what fake_say holds, exits with what fake_rc holds.
FAKE_PYTHON = """#!/bin/bash
echo "$PWD|$PYTHONPATH|$HF_HUB_OFFLINE|$*" >> fake_calls.txt
echo "pipeline log line"
[ -f fake_say ] && cat fake_say
[ -f fake_rc ] && exit "$(cat fake_rc)"
exit 0
"""

# tmux: sessions are files in $STUB_STATE/sessions holding "id created"; every call is noted in calls.log.
FAKE_TMUX = """#!/bin/bash
S=$STUB_STATE
echo "tmux $*" >> "$S/calls.log"
cmd=$1
shift
case $cmd in
  has-session)
    name=${2#=}
    if [ -f "$S/countdown_$name" ]; then
      n=$(($(cat "$S/countdown_$name") - 1))
      if [ "$n" -le 0 ]; then rm -f "$S/sessions/$name" "$S/countdown_$name"; else echo "$n" > "$S/countdown_$name"; fi
    fi
    [ -f "$S/sessions/$name" ]
    ;;
  new)
    name=$3
    [ -f "$S/sessions/$name" ] && exit 1
    n=$(($(cat "$S/counter" 2>/dev/null || echo 0) + 1))
    echo "$n" > "$S/counter"
    echo "\\$$n 17000000$n" > "$S/sessions/$name"
    printf '%s' "$4" > "$S/new_$name.cmd"
    # server_dies holds how many starts end before the server answers (as when the GPU memory is taken)
    d=$(cat "$S/server_dies" 2>/dev/null || echo 0)
    if [ "$d" -gt 0 ]; then echo $((d - 1)) > "$S/server_dies"; echo 1 > "$S/countdown_$name"; exit 0; fi
    [ -f "$S/server_never_up" ] || touch "$S/server_up"
    ;;
  kill-session)
    name=${2#=}
    [ -f "$S/sessions/$name" ] || exit 1
    rm -f "$S/sessions/$name" "$S/server_up"
    ;;
  list-sessions | ls)
    for f in "$S"/sessions/*; do
      [ -f "$f" ] || continue
      case "$*" in *session_id*) echo "$(basename "$f") $(cat "$f")" ;; *) basename "$f" ;; esac
    done
    ;;
  display-message) echo "${STUB_OWN_SESSION:-}" ;;
  *) exit 1 ;;
esac
"""

FAKE_CURL = """#!/bin/bash
echo "curl $*" >> "$STUB_STATE/calls.log"
[ -f "$STUB_STATE/server_up" ]
"""


def write(path: Path, text: str = "x", executable: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def make_env(root: Path) -> Path:
    """What every run folder links to: the Python environment, the stubs, the secret, the SAM 2 files, weights."""
    env = root / "env"
    write(env / ".venv/bin/python", FAKE_PYTHON, executable=True)
    write(env / "_stub/decord/__init__.py", "")
    write(env / "secret", "{}")
    write(env / "sam2_repo/sam2/config.yaml")
    write(env / "sam2.1_hiera_large.pt")
    write(env / "yolo26x.pt")
    write(env / "two_wheeler.pt", "two wheeler weights")
    return env


def config(env: Path) -> dict:
    return {
        "scene_understanding_backend": "vllm",
        "download_random_frames": False,
        "run_segmentation": True,
        "segmentation_backend": "sam2",
        "num_images": 100,
        "run_signal_type": True,
        "scene_understanding": {"qwen_model_id": "Qwen/Qwen3-VL-8B-Instruct", "vllm_url": "http://127.0.0.1:8011/v1"},
        "segmentation": {"sam2_model_id": "sam2.1_hiera_large"},
        "detector_proposals": {"enabled": True, "mode": "replace", "yolo_weights": str(env / "yolo26x.pt"),
                               "yolo_classes": {"car": 0.4}},
    }


def code_files(folder: Path, classifiers=("signal_type", "light_state")) -> None:
    """The part of a run folder that git holds."""
    write(folder / "main.py", "print('never run in a test')\n")
    write(folder / "default.config", "{}")
    for name in classifiers:
        write(folder / MODELS / name / f"{name}_classifier.py", "")
    write(folder / MODELS / "crop_classifier.py", "")
    write(folder / MODELS / "segmentation/sam2_segmenter.py", "")
    ontology = {"classes": [{"class_name": "car", "super_category": "vehicle"},
                            {"class_name": "pedestrian_signal", "super_category": "traffic_signal"}]}
    write(folder / MODELS / "ontology/traffic_ontology_v2.json", json.dumps(ontology))


def make_template(root: Path, env: Path, name: str = "tpl", frames=("a.png", "b.png", "c.jpg")) -> Path:
    """A finished run folder of the 'reported' code: code, links, checkpoints, frames, saved work, results."""
    tpl = root / name
    code_files(tpl)
    write(tpl / "config", json.dumps(config(env), indent=4))
    for link in (".venv", "_stub", "secret"):
        os.symlink(env / link, tpl / link)
    for clf in ("signal_type", "light_state"):
        write(tpl / MODELS / clf / f"{clf}.pt", f"{clf} weights")
    os.symlink(env / "sam2_repo", tpl / MODELS / "segmentation/sam2_repo")
    os.symlink(env / "sam2.1_hiera_large.pt", tpl / MODELS / "segmentation/sam2.1_hiera_large.pt")
    write(tpl / "annotation_pipeline/__pycache__/x.pyc")
    for frame in frames:
        write(tpl / "random_frames" / frame, f"image {frame}")
    stems = [Path(frame).stem for frame in frames]
    for stem in stems[:-1]:  # the last frame has no saved work
        write(tpl / "outputs/pipeline_cache" / f"{stem}.json", "{}")
        write(tpl / "outputs/locate_anything/parsed" / f"{stem}.json", '[{"label": "car"}]')
        write(tpl / "outputs/scene_cache/parsed" / f"{stem}.json", "{}")
    write(tpl / "outputs/detector_proposals" / f"{stems[0]}.json", "{}")
    write(tpl / "outputs/COCO_FORMAT/annotations/instances_final.json", "{}")
    write(tpl / "run.log", "a log line\nEXIT 0\n")
    return tpl


def make_archive(root: Path) -> Path:
    """What 'git archive' of a newer commit gives: code with a third classifier, no config, no checkpoints."""
    src = root / "commit"
    code_files(src, classifiers=("signal_type", "light_state", "two_wheeler"))
    archive = root / "code.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(src.rglob("*")):
            tar.add(path, arcname=str(path.relative_to(src)), recursive=False)
    return archive


def make_stubs(root: Path) -> tuple[Path, Path]:
    """(folder to put first in PATH, state folder of the stubs)."""
    stubs, state = root / "stubs", root / "state"
    write(stubs / "tmux", FAKE_TMUX, executable=True)
    write(stubs / "curl", FAKE_CURL, executable=True)
    (state / "sessions").mkdir(parents=True)
    write(state / "calls.log", "")
    return stubs, state


def script(name: str, *args, env: dict | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Run one of the harness scripts; returns the finished process with its output as text."""
    full = dict(os.environ, **(env or {}))
    return subprocess.run(["bash", str(RERUN / name), *map(str, args)], capture_output=True, text=True, env=full,
                          cwd=cwd)


def tree(folder: Path) -> list[str]:
    """Every path below ``folder`` with its size and time of change: to see that nothing was touched."""
    lines = []
    for path in sorted(folder.rglob("*")):
        info = path.lstat()
        lines.append(f"{path.relative_to(folder)} {info.st_size} {info.st_mtime_ns} {stat.S_IFMT(info.st_mode)}")
    return lines
