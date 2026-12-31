"""Run manifest: what made an export, written next to it as ``run_manifest.json``.

It records the code (a hash of the teacher's Python files, and the git commit when the folder is a checkout or
the origin a run folder was built from), the hash of the config that was loaded, the models the config names as
they are on this machine (the Hugging Face snapshot each model ID resolves to, the SHA-256 of each weight file),
whether they match the teacher record ``teacher/teacher_v1.json``, and the dataset version tag (config key
``dataset_version``, empty until a tier is released). Nothing personal and no secret is written.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

HASH_CACHE = Path.home() / ".cache" / "traffcoco" / "sha256.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_cached(path: Path) -> str:
    """SHA-256 of a large file, cached by path, size and modification time (weights are read once)."""
    path = Path(path).resolve()
    stat = path.stat()
    key = f"{path}|{stat.st_size}|{int(stat.st_mtime)}"
    try:
        cache = json.loads(HASH_CACHE.read_text())
    except (OSError, ValueError):
        cache = {}
    if key not in cache:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
        cache[key] = digest.hexdigest()
        try:
            HASH_CACHE.parent.mkdir(parents=True, exist_ok=True)
            HASH_CACHE.write_text(json.dumps(cache))
        except OSError:
            pass
    return cache[key]


def code_files(root: Path) -> list[Path]:
    """The teacher's Python files: main.py and the other top-level modules, annotation_pipeline/ and
    locateanything_runtime/ (tests and caches left out)."""
    root = Path(root)
    files = sorted(p for p in root.glob("*.py"))
    for folder in ("annotation_pipeline", "locateanything_runtime"):
        files += sorted(p for p in (root / folder).rglob("*.py")
                        if "__pycache__" not in p.parts and "tests" not in p.parts)
    return files


def code_hash(root: Path) -> str:
    """SHA-256 over the paths and contents of ``code_files``."""
    digest = hashlib.sha256()
    for path in code_files(root):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def git_commit(root: Path) -> dict[str, Any]:
    """The checkout's commit and whether tracked files differ from it; else the origin a run folder was built
    from (file ``CODE_ORIGIN``, written by tools/rerun/setup.sh); else nothing."""
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=20, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=20, check=True).stdout.strip() != ""
        return {"commit": commit, "uncommitted_changes": dirty}
    except (OSError, subprocess.SubprocessError):
        origin = Path(root) / "CODE_ORIGIN"
        return {"origin": origin.read_text(encoding="utf-8").strip()} if origin.is_file() else {}


def config_models(config: Any, root: Path) -> tuple[dict[str, str], dict[str, str]]:
    """({model ID: config key}, {weight file path: config key}) named anywhere in a loaded config (JSON)."""
    ids, weights = {}, {}

    def walk(node: Any, key: str = "") -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, k)
        elif isinstance(node, list):
            for v in node:
                walk(v, key)
        elif isinstance(node, str) and node:
            if key.endswith("model_id") and "/" in node and not node.startswith(("/", "~", ".")):
                ids[node] = key
            elif node.endswith((".pt", ".pth", ".safetensors")):
                path = Path(os.path.expanduser(node))
                weights[str(path if path.is_absolute() else Path(root) / path)] = key

    walk(config)
    return ids, weights


def hf_snapshot(model_id: str) -> str | None:
    """The snapshot (revision) a model ID resolves to in the local Hugging Face cache, or None."""
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
               / "hub")
    folder = hub / ("models--" + model_id.replace("/", "--"))
    ref = folder / "refs" / "main"
    if ref.is_file():
        return ref.read_text().strip()
    snaps = sorted((folder / "snapshots").glob("*")) if (folder / "snapshots").is_dir() else []
    return snaps[-1].name if len(snaps) == 1 else None


# Small classifiers at fixed places in the code, loaded when their step is switched on (config key, default on).
CLASSIFIER_STEPS = {"signal_type": "run_signal_type", "light_state": "run_light_state",
                    "two_wheeler": "run_two_wheeler"}


def find_value(config: Any, key: str) -> Any:
    """The first value of ``key`` anywhere in a nested config, or None."""
    if isinstance(config, dict):
        if key in config:
            return config[key]
        for value in config.values():
            found = find_value(value, key)
            if found is not None:
                return found
    return None


def loaded_weights(config: Any, root: Path) -> dict[str, str]:
    """{path: why it is loaded} for the weight files a run loads: those the config names, the SAM 2 checkpoint
    that ``sam2_model_id`` names, and the checkpoint of each small classifier whose step is on."""
    root = Path(root)
    _, weights = config_models(config, root)
    models = root / "annotation_pipeline" / "models"
    sam = find_value(config, "sam2_model_id")
    if sam:
        weights.setdefault(str(models / "segmentation" / f"{sam}.pt"), "sam2_model_id")
    for name, key in CLASSIFIER_STEPS.items():
        has_step = (models / name / f"{name}_classifier.py").is_file()  # older code may lack the step
        if has_step and find_value(config, key) is not False:
            weights.setdefault(str(models / name / f"{name}.pt"), key)
    return weights


def relative(path: str, root: Path) -> str:
    """A weight file's path inside the run folder (absolute when it lies elsewhere): unique, unlike its name."""
    try:
        return str(Path(path).relative_to(Path(root)))
    except ValueError:
        return path


def models_used(config: Any, root: Path) -> dict[str, Any]:
    ids, _ = config_models(config, root)
    weights = loaded_weights(config, root)
    present = sorted(relative(str(p), root) for p in (Path(root) / "annotation_pipeline" / "models").rglob("*.pt")
                     if str(p) not in weights)
    return {
        "huggingface": {mid: {"key": key, "revision": hf_snapshot(mid)} for mid, key in sorted(ids.items())},
        "weight_files": {relative(p, root): {"key": key, "name": Path(p).name,
                                             "sha256": sha256_cached(Path(p)) if Path(p).is_file() else None}
                         for p, key in sorted(weights.items())},
        "weight_files_present_not_loaded": present,
    }


def compare_with_record(used: dict[str, Any], record: dict[str, Any]) -> list[str]:
    """Differences between the models a run used and the teacher record (empty: they match)."""
    diffs = []
    recorded_ids = {m["id"]: m.get("revision") for m in record.get("huggingface_models", {}).values()}
    for mid, info in used["huggingface"].items():
        if info["revision"] is None:
            continue  # named in the config (an alternative backend) but not on this machine: it was not used
        if mid not in recorded_ids:
            diffs.append(f"model {mid} is not in the teacher record")
        elif info["revision"] != recorded_ids[mid]:
            diffs.append(f"model {mid}: revision {info['revision']} here, {recorded_ids[mid]} in the record")
    recorded = {info.get("sha256"): name for name, info in record.get("weight_files", {}).items()}
    for path, info in used["weight_files"].items():
        if info["sha256"] is None:
            diffs.append(f"weight file {path} is missing")
        elif info["sha256"] not in recorded:
            diffs.append(f"weight file {path}: not a file of the teacher record")
    return diffs


def build_manifest(root: Path, config_file: Path | None, dataset_version: str = "",
                   config: Any = None) -> dict[str, Any]:
    root = Path(root)
    if config is None and config_file and Path(config_file).is_file():
        config = json.loads(Path(config_file).read_text(encoding="utf-8"))
    manifest: dict[str, Any] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code": {"sha256": code_hash(root), "files": len(code_files(root)), **git_commit(root)},
        "config": {"file": str(config_file) if config_file else None,
                   "sha256": sha256_file(config_file) if config_file and Path(config_file).is_file() else None},
        "dataset_version": dataset_version or "",
    }
    if config is not None:
        manifest["models"] = models_used(config, root)
    teacher = root / "teacher" / "teacher_v1.json"
    if teacher.is_file():
        record = json.loads(teacher.read_text(encoding="utf-8"))
        manifest["teacher"] = {"file": "teacher/teacher_v1.json", "sha256": sha256_file(teacher),
                               "teacher_version": record.get("teacher_version")}
        if "models" in manifest:
            diffs = compare_with_record(manifest["models"], record)
            manifest["teacher"]["matches_teacher_record"] = not diffs
            manifest["teacher"]["differences"] = diffs
            manifest["teacher"]["named_but_not_on_this_machine"] = sorted(
                mid for mid, info in manifest["models"]["huggingface"].items() if info["revision"] is None)
    return manifest


def write_manifest(out_dir: Path, root: Path, config_file: Path | None, dataset_version: str = "") -> Path:
    path = Path(out_dir) / "run_manifest.json"
    path.write_text(json.dumps(build_manifest(root, config_file, dataset_version), indent=2) + "\n",
                    encoding="utf-8")
    return path
