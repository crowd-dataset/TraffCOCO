"""Score prediction files in group format on the same frames and compare pairs of them with paired intervals.

usage: compare_group_files.py --gt GT.json [--frames FRAMES.txt] --pred NAME=FILE ... --pair A:B ... \\
                              [--groups LIST] [--signals-as-lights] [--min-side 24 --min-side 0] [--out OUT.json]

Every prediction file is scored as it is (no threshold), on the frames of FRAMES.txt (default: all frames of the
ground truth; a frame a file lacks counts as a frame without boxes). For each minimum object side: P, R and F1 per
file, overall and per group; and for each pair A:B the F1 difference A - B with a 95% interval from a paired
bootstrap over frames (the same resampled frames for both files), overall and per group. The scoring is that of
evaluation/vistas/score_groups.py (match_frame), through evaluation/proposal_sources.py.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from proposal_sources import counts, f, load, totals  # noqa: E402


def paired(per_a: dict, per_b: dict, frames: list[str], group: str | None, n: int, seed: int) -> list[float]:
    """[F1(a) - F1(b), low, high]; the same resamples for every call with the same frames, n and seed."""
    rng = random.Random(seed)
    ta = [totals(per_a, [fr], group) for fr in frames]
    tb = [totals(per_b, [fr], group) for fr in frames]

    def f1(rows, idx) -> float:
        return f(sum(rows[i][0] for i in idx), sum(rows[i][1] for i in idx), sum(rows[i][2] for i in idx))[2]

    every = range(len(frames))
    ds = sorted(f1(ta, s) - f1(tb, s) for s in ([rng.randrange(len(frames)) for _ in frames] for _ in range(n)))
    return [f1(ta, every) - f1(tb, every), ds[int(0.025 * n)], ds[int(0.975 * n) - 1]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--frames")
    ap.add_argument("--pred", action="append", required=True, help="NAME=FILE (repeatable)")
    ap.add_argument("--pair", action="append", default=[], help="A:B, F1 of A minus F1 of B (repeatable)")
    ap.add_argument("--groups")
    ap.add_argument("--signals-as-lights", action="store_true")
    ap.add_argument("--min-side", type=float, action="append")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    gt = json.loads(Path(a.gt).read_text())
    frames = Path(a.frames).read_text().split() if a.frames else sorted(gt)
    missing = [fr for fr in frames if fr not in gt]
    if missing:
        raise SystemExit(f"{len(missing)} frames are not in the ground truth, such as {missing[0]}")
    only = set(a.groups.split(",")) if a.groups else None
    files = dict(p.split("=", 1) for p in a.pred)
    preds = {nm: load(path, frames, a.signals_as_lights) for nm, path in files.items()}
    sides = a.min_side or [24.0]
    out: dict = {"frames": len(frames), "files": files, "sides": {}}
    for side in sides:
        per = {nm: counts(gt, p, side, only) for nm, p in preds.items()}
        groups = sorted({g for c in per.values() for fr in c.values() for k in ("tp", "fn") for g in fr[k]})
        res: dict = {"files": {}, "pairs": {}}
        for nm in preds:
            row = dict(zip(("P", "R", "F1"), f(*totals(per[nm]))), TP_FP_FN=totals(per[nm]), groups={})
            for g in groups:
                row["groups"][g] = dict(zip(("P", "R", "F1"), f(*totals(per[nm], group=g))),
                                        TP_FP_FN=totals(per[nm], group=g))
            res["files"][nm] = row
        for pair in a.pair:
            x, y = pair.split(":")
            res["pairs"][pair] = {"all": paired(per[x], per[y], frames, None, a.n, a.seed),
                                  "groups": {g: paired(per[x], per[y], frames, g, a.n, a.seed) for g in groups}}
        out["sides"][f"{side:g}"] = res
        print(f"== objects >= {side:g} px, {len(frames)} frames")
        for nm, row in res["files"].items():
            print(f"{nm:28s} P {row['P']:.1%} R {row['R']:.1%} F1 {row['F1']:.4f} (TP FP FN {row['TP_FP_FN']})")
        for pair, d in res["pairs"].items():
            v = d["all"]
            print(f"{pair:28s} F1 difference {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]")
        print("  per group, P/R/F1 per file, then the differences:")
        for g in groups:
            rows = {nm: res["files"][nm]["groups"][g] for nm in preds}
            cells = "; ".join(f"{nm} {r['P']:.0%}/{r['R']:.0%}/{r['F1']:.3f}" for nm, r in rows.items())
            diffs = "; ".join(f"{pair} {d['groups'][g][0]:+.3f} [{d['groups'][g][1]:+.3f}, {d['groups'][g][2]:+.3f}]"
                              for pair, d in res["pairs"].items())
            print(f"  {g}: {cells} | {diffs}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
