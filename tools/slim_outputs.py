"""Slim a finished run folder for bulk labelling: keep what a replay and a rerun need, drop the pictures.

  python tools/slim_outputs.py RUN_FOLDER [RUN_FOLDER ...] [--dry-run]

A finished run folder holds about 36 MB a frame, almost all of it pictures that can be made again: crops of the
verification questions, visualisations, copies of the frame in every export format, per-object segmentation pictures.
This tool deletes every picture (``.png``, ``.jpg``, ``.jpeg``) under ``RUN_FOLDER/outputs`` except those in a folder
named ``masks`` (the SAM 2 masks and the surface maps, which the replay reads), then the folders left empty. Every
other file stays: the scene answers, the grounding, the detector proposals, the verification records, the logs, the
mask records, the COCO files, the YOLO label files and the manifests. The frames themselves (``random_frames/``) are
outside ``outputs`` and stay.

What stays is what ``tools/replay_export.py`` reads to rebuild the final labels, and what ``tools/rerun/setup.sh
--cache`` copies to start a new run from the annotation stage; the bulk-run test checks both on a slimmed copy.
Writes ``outputs/slim.json`` (files and bytes deleted and kept) and prints the same.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

PICTURES = {".png", ".jpg", ".jpeg"}
KEEP_FOLDER = "masks"


def to_drop(outputs: Path) -> list[Path]:
    return sorted(p for p in outputs.rglob("*") if p.is_file() and not p.is_symlink()
                  and p.suffix.lower() in PICTURES and KEEP_FOLDER not in p.relative_to(outputs).parts[:-1])


def prune(run: Path, dry_run: bool = False) -> dict:
    run = Path(run)
    outputs = run / "outputs"
    if not outputs.is_dir():
        raise SystemExit(f"{run}: no outputs folder")
    drop = to_drop(outputs)
    dropped_bytes = sum(p.stat().st_size for p in drop)
    if not dry_run:
        for path in drop:
            path.unlink()
        for folder in sorted((p for p in outputs.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            if not any(folder.iterdir()):
                folder.rmdir()
    dropped = set(drop) if dry_run else set()
    kept = [p for p in outputs.rglob("*") if p.is_file() and p not in dropped]
    report = {"run": str(run), "dry_run": dry_run, "files_dropped": len(drop), "bytes_dropped": dropped_bytes,
              "files_kept": len(kept), "bytes_kept": sum(p.stat().st_size for p in kept),
              "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if not dry_run:
        (outputs / "slim.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args(argv)
    for run in a.runs:
        r = prune(run, a.dry_run)
        print(f"{run}: {'would drop' if a.dry_run else 'dropped'} {r['files_dropped']} pictures "
              f"({r['bytes_dropped'] / 1e6:.1f} MB); kept {r['files_kept']} files ({r['bytes_kept'] / 1e6:.1f} MB)",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
