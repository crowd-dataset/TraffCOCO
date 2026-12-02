"""
Bootstrap confidence intervals over images for the F1 of several methods
and for the F1 difference of each method to the first one (paired: the
same resampled images for every method).

  python evaluation/bootstrap_ci.py GT OURS.json BASELINE.json@0.6 ... [--min-side 24]
         [--frames ids.txt] [--groups a,b,...] [--signals-as-lights] [--n 2000]

Each prediction file is in the group format of evaluation/vistas/score_groups.py;
``FILE@T`` keeps only boxes with score >= T (the baseline's best threshold
from evaluation/score_sweep.py --sweep).
"""

from __future__ import annotations

import argparse
import json
import os
import random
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
    a = ap.parse_args()
    runs = [per_frame(a.gt, s, a) for s in a.preds]
    frames = sorted(set.intersection(*(set(r) for r in runs)))
    rng = random.Random(a.seed)
    samples = [[rng.choice(frames) for _ in frames] for _ in range(a.n)]

    def ci(values: list[float]) -> tuple[float, float]:
        v = sorted(values)
        return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]

    base = [f1([runs[0][f] for f in s]) for s in samples]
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
