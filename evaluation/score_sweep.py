"""
Score predictions in group format against a gt.json with
evaluation/vistas/score_groups.py, optionally over a range of score
thresholds (for detectors that give a score per box, such as the
zero-shot baselines), and report the best F1.

  python evaluation/score_sweep.py GT PRED [--min-side 24] [--frames ids.txt] [--groups a,b,...]
         [--signals-as-lights] [--sweep]

--groups limits scoring to the groups the ground truth labels (IDD, Bosch);
--signals-as-lights scores pedestrian and bicycle signals as traffic
lights, for ground truth that does not tell them apart (IDD).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SCORER = Path(__file__).resolve().parent / "vistas" / "score_groups.py"
THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def score(gt: str, pred: dict, min_side: float, groups: str | None) -> tuple[float, float, float, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(pred, f)
    cmd = [sys.executable, str(SCORER), gt, f.name, str(min_side)] + ([groups] if groups else [])
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()
    Path(f.name).unlink()
    p, r, f1 = map(float, re.search(r"P ([\d.]+)% R ([\d.]+)% F1 ([\d.]+)", out[0]).groups())
    return p, r, f1, "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gt")
    ap.add_argument("pred")
    ap.add_argument("--min-side", type=float, default=0)
    ap.add_argument("--frames")
    ap.add_argument("--groups")
    ap.add_argument("--signals-as-lights", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="try score thresholds; report the best F1")
    a = ap.parse_args()
    pred = json.loads(Path(a.pred).read_text())
    gt_frames = set(json.loads(Path(a.gt).read_text()))
    keep = set(Path(a.frames).read_text().split()) if a.frames else gt_frames
    pred = {k: v for k, v in pred.items() if k in keep and k in gt_frames}
    if a.signals_as_lights:
        pred = {k: [dict(b, group="traffic_light") if b["group"] == "ped_bike_signal" else b for b in v]
                for k, v in pred.items()}
    if not a.sweep:
        print(score(a.gt, pred, a.min_side, a.groups)[3])
        return
    best = None
    for t in THRESHOLDS:
        res = score(a.gt, {k: [b for b in v if b.get("score", 1) >= t] for k, v in pred.items()},
                    a.min_side, a.groups)
        print(f"t={t:.2f}  P {res[0]:.1f}% R {res[1]:.1f}% F1 {res[2]:.3f}")
        if best is None or res[2] > best[1][2]:
            best = (t, res)
    print(f"BEST t={best[0]:.2f}\n{best[1][3]}")


if __name__ == "__main__":
    main()
