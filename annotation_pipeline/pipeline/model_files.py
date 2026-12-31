"""
Check, before any GPU work, that the model files a run will load are there and are the pinned ones.

The default configuration names two model files by path inside the repository: the trained detector's weights
(``detector_proposals.trained_weights``) and the grounder's folder (``grounding_dino.model_id``). Neither is in
git. With ``trained_weights_sha256`` / ``model_sha256`` set, the file (for the grounder: its
``model.safetensors``) must also have that SHA-256. A missing or different file stops the run at its start with
a message that says what is missing and how to get it, instead of failing hours later or running with another
model.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


class ModelFileError(SystemExit):
    """A model file the run needs is missing or is not the pinned one."""


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _resolve(value: str, root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def required_files(detector: dict | None, grounding_backend: str, grounder: dict | None, *, detector_runs: bool,
                   grounding_runs: bool) -> list[tuple[str, str, str | None, str]]:
    """(what, configured path, expected sha256 or None, how to get it) of every model file the run will load."""
    out = []
    detector = detector or {}
    if (detector_runs and detector.get("enabled", False) and "trained" in (detector.get("detectors") or [])
            and not detector.get("precomputed")):
        path = detector.get("trained_weights")
        if path:
            out.append(("trained detector weights (detector_proposals.trained_weights)", str(path),
                        detector.get("trained_weights_sha256"),
                        "the YOLO26m trained on the Mapillary Vistas training labels is not published yet; put the "
                        "weights file there, or use the off-the-shelf configuration "
                        "(annotation_pipeline/configs/off_the_shelf.config copied to config)"))
    grounder = grounder or {}
    if grounding_runs and grounding_backend == "grounding_dino":
        model_id = str(grounder.get("model_id") or "")
        # A Hugging Face id (organisation/name) is loaded from the hub cache and is not checked here; a local
        # folder (absolute, or starting with ./, ~ or annotation_pipeline/) is.
        if model_id.startswith(("/", ".", "~", "annotation_pipeline/")):
            revision = grounder.get("revision") or "the pinned revision"
            hub = grounder.get("hub_id") or "the grounder"
            out.append(("grounder folder (grounding_dino.model_id)", model_id, grounder.get("model_sha256"),
                        f"download {hub} at revision {revision} into that folder, for example "
                        f"`huggingface-cli download {hub} --revision {revision} --local-dir {model_id}`"))
    return out


def check_model_files(config: Any, root: Path, *, detector_runs: bool, grounding_runs: bool,
                      verify_sha: bool = True) -> list[str]:
    """Stop with a clear message when a needed model file is missing or differs; return what was checked."""
    models = getattr(config, "models", config)
    checked = []
    for what, value, expected, how in required_files(
            getattr(models, "detector_proposals", None), getattr(models, "grounding_backend", ""),
            getattr(models, "grounding_dino", None), detector_runs=detector_runs, grounding_runs=grounding_runs):
        path = _resolve(value, root)
        target = path / "model.safetensors" if path.is_dir() else path
        if not target.is_file():
            raise ModelFileError(f"Missing model file for the {what}: {target} not found. To get it: {how}.")
        if expected and verify_sha:
            got = sha256(target)
            if got != expected:
                raise ModelFileError(f"The {what} at {target} is not the pinned file: SHA-256 {got}, expected "
                                     f"{expected}. To get the pinned one: {how}.")
        checked.append(f"{what}: {target}" + (" (SHA-256 checked)" if expected and verify_sha else ""))
    return checked
