"""Score the exports of finished pipeline runs against human labels and against other methods, once the runs are
shown to be complete.

usage: score_runs.py --gt GT.json --frames FRAMES.txt (--runs RUN ... | --labels FINAL.json [--precise PRECISE.json])
                     [--expect PATH=JSON ...] [--expect-off PATH ...] [--ontology ONTOLOGY.json]
                     [--compare NAME[@SIDE]=FILE[@THRESHOLD|@best] ...] [--pair A:B ...]
                     [--threshold-frames LIST.txt] [--groups LIST] [--signals-as-lights]
                     [--leave-out FRAMES.txt] [--without-group streetlight] [--min-side 24 --min-side 0]
                     [--n 2000] [--seed 0] [--workers 8] [--cluster-regex REGEX] [--check-only] --out OUT.json

The labels to score are either the run folders themselves (--runs: each folder holds its config, run.log and
outputs/; a copy holding run.log.tail instead of run.log is accepted) or a prediction file in group format
(--labels, for labels that were scored before and are only re-scored).

Checks before anything is scored (any failure stops with exit status 3 and scores nothing):
  * every run's run.log ends with "EXIT 0";
  * every --expect PATH=JSON holds in every run's config (PATH is a dotted key, JSON its exact value; JSON may be
    @FILE, a JSON file whose content is the value), and every --expect-off PATH is absent, null, false or empty;
  * every frame of FRAMES.txt is in exactly one run's export (instances_final.json) and in no other, the export
    holds no other frame, and, when instances_precise.json or the saved detector proposals are scored, the same
    holds for them.

With --check-only the checks are run, their result is written to OUT.json.complete.txt, and nothing is scored
(the exports are not converted and no score is computed). --save-groups DIR writes the scored files of the runs in
group format (with "cls": the exported class, for the saved detector proposals the detector's default class of the
group); with --check-only too it converts and writes them and scores nothing.

Scored files: "labels" (the full export), "labels_precise" (the high-precision export, when present),
"detector_alone" (the boxes the run's own detector-proposal stage saved in outputs/detector_proposals/, as they
were, already at the thresholds the run used), and every --compare file. A compare file is taken as it is, at a
fixed score threshold (@0.3), or at its best threshold (@best: for each minimum object side, the threshold of
evaluation/score_sweep.py's list with the highest F1 on --threshold-frames, default the scored frames; the same
rule as the earlier best-threshold baselines). NAME@24=FILE gives a file used only for that minimum side (for
example a high-precision export gated for that side).

For each minimum side, P, R and F1 overall and per group, and paired F1 differences with 95% intervals (overall
also of precision and recall, from the same draws; paired
bootstrap over frames, the resamples of evaluation/compare_group_files.py: same seed, same draws; with
--cluster-regex over whole clusters of frames, as evaluation/bootstrap_ci.py draws them), for "labels"
against every other file and for every --pair. Each is given on all frames and, with --leave-out, on the frames
not in that list; and overall with every group and without --without-group (its boxes and objects left out; the
matching is per group, so the other groups' counts do not change). The log prints every value with its name.
Matching is that of evaluation/vistas/score_groups.py (match_frame), through evaluation/proposal_sources.py.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from proposal_sources import counts, f  # noqa: E402
from score_sweep import THRESHOLDS  # noqa: E402
from bootstrap_ci import clusters  # noqa: E402

HERE = Path(__file__).resolve().parent
COCO2GROUPS = HERE / "vistas" / "coco2groups.py"
ANNOTATIONS = Path("outputs") / "COCO_FORMAT" / "annotations"
ONTOLOGY = Path("annotation_pipeline") / "models" / "ontology" / "traffic_ontology_v2.json"


class Incomplete(Exception):
    """A run or the set of runs is not complete; nothing is scored."""


def dotted(config: dict, path: str):
    node = config
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            raise KeyError(path)
        node = node[key]
    return node


def json_value(text: str):
    return json.loads(Path(text[1:]).read_text()) if text.startswith("@") else json.loads(text)


def last_line(run: Path) -> str:
    for name in ("run.log", "run.log.tail"):
        p = run / name
        if p.exists():
            lines = p.read_text(errors="replace").splitlines()
            return lines[-1].strip() if lines else ""
    return ""


def check_run(run: Path, expect: list[tuple[str, object]], expect_off: list[str]) -> list[str]:
    """The problems of one run folder (empty when it passes)."""
    bad = []
    if last_line(run) != "EXIT 0":
        bad.append(f"{run}: run.log does not end with EXIT 0")
    cfg_file = run / "config"
    if not cfg_file.exists():
        return bad + [f"{run}: no config"]
    cfg = json.loads(cfg_file.read_text())
    for path, value in expect:
        try:
            got = dotted(cfg, path)
        except KeyError:
            bad.append(f"{run}: config has no {path}")
            continue
        if got != value:
            bad.append(f"{run}: config {path} is {json.dumps(got)[:200]}, expected {json.dumps(value)[:200]}")
    for path in expect_off:
        try:
            got = dotted(cfg, path)
        except KeyError:
            continue
        if got not in (None, False, "", [], {}, 0):
            bad.append(f"{run}: config {path} is {json.dumps(got)[:200]}, expected off")
    return bad


def export_frames(instances: Path) -> list[str]:
    return [os.path.splitext(x["file_name"])[0] for x in json.loads(instances.read_text())["images"]]


def coverage(per_run: dict[str, list[str]], frames: list[str], what: str) -> list[str]:
    """Every frame in exactly one run, no frame twice, no other frame."""
    seen: dict[str, list[str]] = {}
    for run, names in per_run.items():
        for n in names:
            seen.setdefault(n, []).append(run)
    want = set(frames)
    bad = []
    missing = [n for n in frames if n not in seen]
    twice = sorted(n for n, rs in seen.items() if len(rs) > 1)
    extra = sorted(n for n in seen if n not in want)
    if missing:
        bad.append(f"{what}: {len(missing)} of {len(frames)} frames missing, such as {missing[0]}")
    if twice:
        bad.append(f"{what}: {len(twice)} frames more than once, such as {twice[0]} in {seen[twice[0]]}")
    if extra:
        bad.append(f"{what}: {len(extra)} frames not in the frame list, such as {extra[0]}")
    return bad


def proposal_files(run: Path) -> dict[str, Path]:
    d = run / "outputs" / "detector_proposals"
    return {p.stem: p for p in sorted(d.glob("*.json"))} if d.is_dir() else {}


def check_runs(runs: list[Path], frames: list[str], expect, expect_off) -> dict[str, dict]:
    """Stop (Incomplete) on any problem; else {"final"|"precise"|"proposals": {run: [frames]}} of what is there."""
    bad = []
    for run in runs:
        bad += check_run(run, expect, expect_off)
    finals = {str(r): r / ANNOTATIONS / "instances_final.json" for r in runs}
    missing = [r for r, p in finals.items() if not p.exists()]
    bad += [f"{r}: no instances_final.json" for r in missing]
    if bad:
        raise Incomplete("\n".join(bad))
    found = {"final": {r: export_frames(p) for r, p in finals.items()}}
    bad += coverage(found["final"], frames, "full export")
    precise = {str(r): r / ANNOTATIONS / "instances_precise.json" for r in runs}
    if any(p.exists() for p in precise.values()):
        bad += [f"{r}: no instances_precise.json" for r, p in precise.items() if not p.exists()]
        found["precise"] = {r: export_frames(p) for r, p in precise.items() if p.exists()}
        bad += coverage(found["precise"], frames, "high-precision export")
    props = {str(r): proposal_files(r) for r in runs}
    if any(props.values()):
        found["proposals"] = {r: list(p) for r, p in props.items()}
        bad += coverage(found["proposals"], frames, "saved detector proposals")
    if bad:
        raise Incomplete("\n".join(bad))
    return found


def convert_export(instances: Path, ontology: Path) -> dict:
    """Group format of an export, by evaluation/vistas/coco2groups.py (the conversion of every reported number)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "groups.json"
        subprocess.run([sys.executable, str(COCO2GROUPS), str(instances), str(ontology), str(out)], check=True,
                       capture_output=True, text=True)
        return json.loads(out.read_text())


def saved_proposals(run: Path) -> dict:
    out = {}
    for stem, p in proposal_files(run).items():
        boxes = json.loads(p.read_text())["proposals"]
        out[stem] = [{"group": b["group"], "bbox": b["bbox"], "cls": b.get("class_name") or b["group"],
                      "score": float(b.get("detector_confidence", b.get("score", 1.0)))} for b in boxes]
    return out


def run_labels(runs: list[Path], found: dict, ontology: Path | None) -> dict[str, dict]:
    files: dict[str, dict] = {"labels": {}}
    if "precise" in found:
        files["labels_precise"] = {}
    if "proposals" in found:
        files["detector_alone"] = {}
    for run in runs:
        ont = ontology or run / ONTOLOGY
        files["labels"].update(convert_export(run / ANNOTATIONS / "instances_final.json", ont))
        if "precise" in found:
            files["labels_precise"].update(convert_export(run / ANNOTATIONS / "instances_precise.json", ont))
        if "proposals" in found:
            files["detector_alone"].update(saved_proposals(run))
    return files


# ---------------------------------------------------------------------------------------------------------------
# scoring


def frame_rows(per: dict, frames: list[str], groups: set | None, leave_group: str | None) -> list[tuple]:
    """(TP, FP, FN) per frame, over the given groups (None: all) minus leave_group."""
    rows = []
    for fr in frames:
        c = per[fr]
        row = []
        for k in ("tp", "fp", "fn"):
            row.append(sum(v for g, v in c[k].items()
                           if (groups is None or g in groups) and g != leave_group))
        rows.append(tuple(row))
    return rows


def resamples(n_frames: int, n: int, seed: int) -> list[list[int]]:
    """The draws of compare_group_files.paired: one generator, n lists of n_frames indices."""
    rng = random.Random(seed)
    return [[rng.randrange(n_frames) for _ in range(n_frames)] for _ in range(n)]


def cluster_draws(frames: list[str], regex: str, n: int, seed: int) -> tuple[list[list[int]], list[list[int]]]:
    """Units (the frame indices of each cluster, clusters as evaluation/bootstrap_ci.py forms them) and n draws of
    as many clusters as there are, with the generator calls of bootstrap_ci.resamples (same seed, same clusters)."""
    pos = {fr: i for i, fr in enumerate(frames)}
    units = [[pos[fr] for fr in group] for group in clusters(frames, regex)]
    rng = random.Random(seed)
    every = range(len(units))
    return units, [[rng.choice(every) for _ in units] for _ in range(n)]


def paired(ra: list[tuple], rb: list[tuple], draws: list[list[int]],
           units: list[list[int]] | None = None, which: int = 2) -> list[float]:
    """[F1(a) - F1(b), low, high] as compare_group_files.paired, on precomputed draws; with units (clusters of
    frame indices) the draws pick units and each unit counts with all its frames. which = 0 gives the same for
    precision, 1 for recall (same draws)."""
    if units is not None:
        point = paired(ra, rb, [list(range(len(ra)))], which=which)[0]
        ua = [tuple(sum(ra[i][k] for i in u) for k in range(3)) for u in units]
        ub = [tuple(sum(rb[i][k] for i in u) for k in range(3)) for u in units]
        res = paired(ua, ub, draws, which=which)
        return [point, res[1], res[2]]

    def f1(rows, idx) -> float:
        return f(sum(rows[i][0] for i in idx), sum(rows[i][1] for i in idx), sum(rows[i][2] for i in idx))[which]

    n = len(draws)
    try:
        import numpy as np
        a, b = np.asarray(ra, dtype=np.int64), np.asarray(rb, dtype=np.int64)
        idx = np.asarray(draws, dtype=np.int64)
        sa, sb = a[idx].sum(axis=1), b[idx].sum(axis=1)
        ds = sorted(f(*map(int, x))[which] - f(*map(int, y))[which] for x, y in zip(sa, sb))
    except ImportError:
        ds = sorted(f1(ra, s) - f1(rb, s) for s in draws)
    every = range(len(ra))
    return [f1(ra, every) - f1(rb, every), ds[int(0.025 * n)], ds[int(0.975 * n) - 1]]


def summed(rows: list[tuple]) -> tuple[int, int, int]:
    return tuple(sum(r[i] for r in rows) for i in range(3))


def _sweep_job(args):
    gt_path, pred, frames, side, only, signals = args
    gt = json.loads(Path(gt_path).read_text())
    best = None
    for t in THRESHOLDS:
        kept = {fr: [b for b in boxes if b["score"] >= t] for fr, boxes in pred.items()}
        per = counts(gt, kept, side, only)
        res = f(*summed(frame_rows(per, frames, None, None)))
        if best is None or res[2] > best[1][2]:
            best = (t, res)
    return best


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--runs", nargs="+", type=Path)
    ap.add_argument("--labels")
    ap.add_argument("--precise")
    ap.add_argument("--ontology", type=Path)
    ap.add_argument("--expect", action="append", default=[], help="PATH=JSON (repeatable)")
    ap.add_argument("--expect-off", action="append", default=[], help="PATH (repeatable)")
    ap.add_argument("--compare", action="append", default=[], help="NAME[@SIDE]=FILE[@THRESHOLD|@best]")
    ap.add_argument("--pair", action="append", default=[], help="A:B (repeatable)")
    ap.add_argument("--threshold-frames")
    ap.add_argument("--groups")
    ap.add_argument("--signals-as-lights", action="store_true")
    ap.add_argument("--leave-out")
    ap.add_argument("--without-group")
    ap.add_argument("--min-side", type=float, action="append")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cluster-regex", help="resample whole clusters of frames (the regex's first group, as in "
                    "evaluation/bootstrap_ci.py; for IDD '__(.+)__' is the drive) instead of single frames")
    ap.add_argument("--name", default="labels", help="a name for the log lines (for example the dataset)")
    ap.add_argument("--check-only", action="store_true", help="run the completeness checks and stop; score nothing")
    ap.add_argument("--save-groups", type=Path, help="write the runs' files in group format (labels.json, "
                    "labels_precise.json, detector_alone.json, the frames of FRAMES.txt) into this folder")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if bool(a.runs) == bool(a.labels):
        ap.error("give either --runs or --labels")

    frames = Path(a.frames).read_text().split()
    if len(set(frames)) != len(frames):
        raise SystemExit("the frame list names a frame more than once")
    gt = json.loads(Path(a.gt).read_text())
    missing = [fr for fr in frames if fr not in gt]
    if missing:
        raise SystemExit(f"{len(missing)} frames are not in the ground truth, such as {missing[0]}")
    expect = [(p.split("=", 1)[0], json_value(p.split("=", 1)[1])) for p in a.expect]
    report: dict = {"frames": len(frames), "checks": [], "files": {}, "thresholds": {}, "sides": {}}

    # 1. completeness
    if a.runs:
        try:
            found = check_runs(a.runs, frames, expect, a.expect_off)
        except Incomplete as exc:
            print("INCOMPLETE: nothing scored\n" + str(exc))
            Path(a.out + ".incomplete.txt").write_text(str(exc) + "\n")
            return 3
        for what, per_run in found.items():
            line = f"complete: {what}, {sum(map(len, per_run.values()))} frames in {len(per_run)} runs, each once"
            report["checks"].append(line)
            print(line)
        line = (f"complete: {len(a.runs)} runs end with EXIT 0; config checks passed: "
                f"{', '.join([p for p, _ in expect] + [p + ' off' for p in a.expect_off]) or 'none given'}")
        report["checks"].append(line)
        print(line)
        if a.check_only and not a.save_groups:
            Path(a.out + ".complete.txt").write_text("\n".join(report["checks"]) + "\n")
            return 0
        raw = run_labels(a.runs, found, a.ontology)
        if a.save_groups:
            a.save_groups.mkdir(parents=True, exist_ok=True)
            for nm, d in raw.items():
                (a.save_groups / f"{nm}.json").write_text(json.dumps({fr: d.get(fr, []) for fr in frames}))
                print(f"written: {a.save_groups / (nm + '.json')}")
            if a.check_only:
                Path(a.out + ".complete.txt").write_text("\n".join(report["checks"]) + "\n")
                return 0
        report["files"].update({k: "from the runs" for k in raw})
    else:
        raw = {"labels": json.loads(Path(a.labels).read_text())}
        report["files"]["labels"] = a.labels
        if a.precise:
            raw["labels_precise"] = json.loads(Path(a.precise).read_text())
            report["files"]["labels_precise"] = a.precise

    sides = a.min_side or [24.0]
    only = set(a.groups.split(",")) if a.groups else None
    preds = {nm: load_dict(d, frames, a.signals_as_lights) for nm, d in raw.items()}
    for nm, d in raw.items():
        lacking = [fr for fr in frames if fr not in d]
        if lacking:
            print(f"note: {nm} has no entry for {len(lacking)} frames (scored as frames without boxes)")

    # 2. compare files, per side
    specs: dict[str, dict] = {}     # name -> {side or None: (file, threshold spec)}
    for c in a.compare:
        left, right = c.split("=", 1)
        nm, _, side = left.partition("@")
        path, _, thr = right.partition("@")
        specs.setdefault(nm, {})[float(side) if side else None] = (path, thr)
    tframes = Path(a.threshold_frames).read_text().split() if a.threshold_frames else frames
    loaded: dict[str, dict] = {}
    jobs, keys = [], []
    for nm, by_side in specs.items():
        for side in sides:
            path, thr = by_side.get(side) or by_side.get(None) or (None, None)
            if path is None:
                continue
            if path not in loaded:
                loaded[path] = json.loads(Path(path).read_text())
            report["files"].setdefault(nm, {})[f"{side:g}"] = path + (f"@{thr}" if thr else "")
            if thr == "best":
                keep = load_dict(loaded[path], tframes, a.signals_as_lights)
                jobs.append((a.gt, keep, tframes, side, only, a.signals_as_lights))
                keys.append((nm, side))
    best = {}
    if jobs:
        with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(jobs)))) as ex:
            for key, res in zip(keys, ex.map(_sweep_job, jobs)):
                best[key] = res
    side_preds: dict[float, dict[str, dict]] = {}
    for side in sides:
        sp = {nm: p for nm, p in preds.items()}
        for nm, by_side in specs.items():
            path, thr = by_side.get(side) or by_side.get(None) or (None, None)
            if path is None:
                continue
            p = load_dict(loaded[path], frames, a.signals_as_lights)
            if thr == "best":
                t, res = best[(nm, side)]
                report["thresholds"].setdefault(nm, {})[f"{side:g}"] = t
                print(f"threshold: {nm}, objects >= {side:g} px, best on {len(tframes)} frames: {t:.2f} "
                      f"(there P {res[0]:.1%} R {res[1]:.1%} F1 {res[2]:.4f})")
            elif thr:
                t = float(thr)
                report["thresholds"].setdefault(nm, {})[f"{side:g}"] = t
            else:
                t = None
            sp[nm] = {fr: [b for b in boxes if b["score"] >= t] for fr, boxes in p.items()} if t is not None else p
        side_preds[side] = sp

    # 3. scores
    frame_sets = {"all frames": frames}
    if a.leave_out:
        out_set = set(Path(a.leave_out).read_text().split())
        kept = [fr for fr in frames if fr not in out_set]
        frame_sets[f"without the {len(frames) - len(kept)} left-out frames"] = kept
    variants = {"all groups": None}
    if a.without_group:
        variants[f"without {a.without_group}"] = a.without_group
    for side in sides:
        sp = side_preds[side]
        per = {nm: counts(gt, p, side, only) for nm, p in sp.items()}
        pairs = [f"labels:{nm}" for nm in sp if nm != "labels"] + [p for p in a.pair]
        groups = sorted({g for c in per.values() for fr in c.values() for k in ("tp", "fn") for g in fr[k]})
        res_side: dict = {"files": list(sp), "pairs": pairs, "sets": {}}
        for set_name, fs in frame_sets.items():
            if a.cluster_regex:
                units, draws = cluster_draws(fs, a.cluster_regex, a.n, a.seed)
                how = f"whole clusters ({len(units)}) by {a.cluster_regex}"
            else:
                units, draws = None, resamples(len(fs), a.n, a.seed)
                how = "frames"
            res_set: dict = {"frames": len(fs), "resampled": how, "variants": {}}
            for var_name, leave in variants.items():
                rows = {nm: frame_rows(per[nm], fs, None, leave) for nm in sp}
                res = {"files": {}, "pairs": {}}
                for nm in sp:
                    tot = summed(rows[nm])
                    res["files"][nm] = dict(zip(("P", "R", "F1"), f(*tot)), TP_FP_FN=list(tot))
                for pair in pairs:
                    x, y = pair.split(":")
                    res["pairs"][pair] = {"all": paired(rows[x], rows[y], draws, units),
                                          "P": paired(rows[x], rows[y], draws, units, 0),
                                          "R": paired(rows[x], rows[y], draws, units, 1)}
                if leave is None:
                    for nm in sp:
                        res["files"][nm]["groups"] = {}
                        for g in groups:
                            tot = summed(frame_rows(per[nm], fs, {g}, None))
                            res["files"][nm]["groups"][g] = dict(zip(("P", "R", "F1"), f(*tot)),
                                                                 TP_FP_FN=list(tot))
                    for pair in pairs:
                        x, y = pair.split(":")
                        res["pairs"][pair]["groups"] = {
                            g: paired(frame_rows(per[x], fs, {g}, None), frame_rows(per[y], fs, {g}, None), draws,
                                      units)
                            for g in groups}
                res_set["variants"][var_name] = res
                head = f"{a.name}, objects >= {side:g} px, {set_name} ({len(fs)}), {var_name}"
                if a.cluster_regex:
                    head += ", resampled by cluster"
                for nm, row in res["files"].items():
                    print(f"{head}: {nm} P {row['P']:.1%} R {row['R']:.1%} F1 {row['F1']:.4f} "
                          f"(TP FP FN {tuple(row['TP_FP_FN'])})")
                for pair, d in res["pairs"].items():
                    v = d["all"]
                    print(f"{head}: F1 {pair.replace(':', ' minus ')} {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]")
                    for k in ("P", "R"):
                        v = d[k]
                        print(f"{head}: {k} {pair.replace(':', ' minus ')} {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]")
                if leave is None:
                    for g in groups:
                        cells = "; ".join(f"{nm} {res['files'][nm]['groups'][g]['P']:.0%}/"
                                          f"{res['files'][nm]['groups'][g]['R']:.0%}/"
                                          f"{res['files'][nm]['groups'][g]['F1']:.3f}" for nm in sp)
                        diffs = "; ".join(f"{pair.replace(':', ' minus ')} {d['groups'][g][0]:+.3f} "
                                          f"[{d['groups'][g][1]:+.3f}, {d['groups'][g][2]:+.3f}]"
                                          for pair, d in res["pairs"].items())
                        print(f"{head}, group {g}: {cells} | {diffs}")
            res_side["sets"][set_name] = res_set
        report["sides"][f"{side:g}"] = res_side
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(f"written: {a.out}")
    return 0


def load_dict(pred: dict, frames: list[str], signals_as_lights: bool) -> dict:
    """proposal_sources.load on a dictionary already read (same scores, same order)."""
    out = {}
    for fr in frames:
        boxes = [dict(b, score=float(b.get("score", 1.0))) for b in pred.get(fr, [])]
        if signals_as_lights:
            boxes = [dict(b, group="traffic_light") if b["group"] == "ped_bike_signal" else b for b in boxes]
        out[fr] = sorted(boxes, key=lambda b: -b["score"])
    return out


if __name__ == "__main__":
    sys.exit(main())
