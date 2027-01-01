"""
Bootstrap confidence intervals over images for the F1 of several methods
and for the F1 difference of each method to the first one (paired: the
same resampled images for every method).

  python evaluation/bootstrap_ci.py GT OURS.json BASELINE.json@0.6 ... [--min-side 24]
         [--frames ids.txt] [--groups a,b,...] [--signals-as-lights] [--n 2000]
         [--cluster-regex REGEX]

Each prediction file is in the group format of evaluation/vistas/score_groups.py;
``FILE@T`` keeps only boxes with score >= T (the baseline's best threshold
from evaluation/score_sweep.py --sweep).

``--cluster-regex`` resamples clusters of images instead of single images:
images whose names give the same first captured group of the regex (a drive,
a video, a channel) are drawn together, because the frames of one drive are
not independent. The regex is searched in the image name and must match every
image. For IDD frames ``'__(.+)__'`` is the drive; for CROWD frames
``'^(.+)_[0-9]+$'`` is the video. Without the option images are resampled one
by one, as before.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SCORER = Path(__file__).resolve().parent / "vistas" / "score_groups.py"


def per_frame(gt: str, spec: str, a) -> dict[str, list[int]]:
    path, _, t = spec.partition("@")
    pred = json.loads(Path(path).read_text())
    gt_frames = set(json.loads(Path(gt).read_text()))
    keep = set(Path(a.frames).read_text().split()) if a.frames else gt_frames
    pred = {k: v for k, v in pred.items() if k in keep and k in gt_frames}
    if t:
        pred = {k: [b for b in v if b.get("score", 1) >= float(t)] for k, v in pred.items()}
    if a.signals_as_lights:
        pred = {k: [dict(b, group="traffic_light") if b["group"] == "ped_bike_signal" else b for b in v]
                for k, v in pred.items()}
    with tempfile.TemporaryDirectory() as tmp:
        p, out = Path(tmp) / "pred.json", Path(tmp) / "frames.json"
        p.write_text(json.dumps(pred))
        cmd = [sys.executable, str(SCORER), gt, str(p), str(a.min_side)] + ([a.groups] if a.groups else [])
        subprocess.run(cmd, check=True, capture_output=True, env=dict(os.environ, PER_FRAME=str(out)))
        return json.loads(out.read_text())


def f1(counts: list[list[int]]) -> float:
    t = sum(c[0] for c in counts)
    fp = sum(c[1] for c in counts)
    fn = sum(c[2] for c in counts)
    return 2 * t / (2 * t + fp + fn) if t else 0.0


def clusters(frames: list[str], regex: str) -> list[list[str]]:
    """The images grouped by the first captured group of ``regex``, in the order of the captured names."""
    pattern = re.compile(regex)
    if pattern.groups < 1:
        raise SystemExit("--cluster-regex needs a captured group, for example '__(.+)__'")
    by_name: dict[str, list[str]] = {}
    missed = []
    for frame in frames:
        found = pattern.search(frame)
        if found is None or found.group(1) is None:
            missed.append(frame)
        else:
            by_name.setdefault(found.group(1), []).append(frame)
    if missed:
        raise SystemExit(f"--cluster-regex gives no cluster for {len(missed)} of {len(frames)} images, "
                         f"for example {missed[0]}")
    if len(by_name) < 2:
        raise SystemExit(f"--cluster-regex puts all {len(frames)} images in one cluster: nothing to resample")
    return [by_name[name] for name in sorted(by_name)]


def resamples(frames: list[str], n: int, seed: int, cluster_regex: str | None = None) -> list[list[str]]:
    """``n`` bootstrap samples of the images; with ``cluster_regex`` whole clusters are drawn, as many as there are."""
    rng = random.Random(seed)
    if not cluster_regex:
        return [[rng.choice(frames) for _ in frames] for _ in range(n)]
    groups = clusters(frames, cluster_regex)
    return [[frame for _ in groups for frame in rng.choice(groups)] for _ in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gt")
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--min-side", type=float, default=0)
    ap.add_argument("--frames")
    ap.add_argument("--groups")
    ap.add_argument("--signals-as-lights", action="store_true")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cluster-regex", help="resample together the images whose names share this regex's first group")
    a = ap.parse_args()
    runs = [per_frame(a.gt, s, a) for s in a.preds]
    frames = sorted(set.intersection(*(set(r) for r in runs)))
    samples = resamples(frames, a.n, a.seed, a.cluster_regex)

    def ci(values: list[float]) -> tuple[float, float]:
        v = sorted(values)
        return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]

    base = [f1([runs[0][f] for f in s]) for s in samples]
    if a.cluster_regex:
        count = len(clusters(frames, a.cluster_regex))
        print(f"{len(frames)} images in {count} clusters ({a.cluster_regex}), {a.n} resamples of clusters, "
              f"min side {a.min_side}")
    else:
        print(f"{len(frames)} images, {a.n} resamples, min side {a.min_side}")
    for spec, run in zip(a.preds, runs):
        point = f1([run[f] for f in frames])
        boot = [f1([run[f] for f in s]) for s in samples]
        lo, hi = ci(boot)
        line = f"{spec}: F1 {point:.3f} [{lo:.3f}, {hi:.3f}]"
        if run is not runs[0]:
            diff = [b0 - b for b0, b in zip(base, boot)]
            dlo, dhi = ci(diff)
            share = sum(d > 0 for d in diff) / len(diff)
            line += f"  first minus this {f1([runs[0][f] for f in frames]) - point:+.3f} [{dlo:+.3f}, {dhi:+.3f}], "
            line += f"first ahead in {share:.1%}"
        print(line)


if __name__ == "__main__":
    main()
