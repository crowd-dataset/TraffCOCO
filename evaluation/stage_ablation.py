"""
Stage ablation of the teacher: what each stage adds to the box F1, against the full pipeline, with the run-to-run
spread of the pipeline as the noise floor, next to the share of the wall time the stage takes.

  python evaluation/stage_ablation.py score --arms ARMS.json --out RESULTS.json [--n 2000] [--seed 0]
  python evaluation/stage_ablation.py docs --results RESULTS.json --docs docs/results.md

``ARMS.json`` describes the comparison:

  {"reference": "A", "repeat": "A2",
   "sets": {"idd": {"gt": GT.json, "groups": "car,truck,...", "signals_as_lights": true},
            "vistas": {"gt": GT.json, "mask": {"vistas": VISTAS_FOLDER}}},
   "ontology": traffic_ontology_v2.json,
   "arms": {NAME: {"label": TEXT, "how": "replay" | "run", "stage": STAGE,
                   "sets": {SET: [instances_final.json, ...]}, "reports": [replay_report.json, ...],
                   "against": ARM, "box_masks": false}},
   "timing": {SET: {"log": RUN_LOG, "progress": PROGRESS_LOG, "run": RUN_NAME}}}

``score`` converts every export to the scorer's group format (evaluation/vistas/coco2groups.py), keeps the frames
that every arm and the ground truth have, and computes for each arm and set the F1 for objects of at least 24 px
and its difference to the reference (or to the arm named in ``against``, such as the replay of the reference for
the replay arms) with a paired bootstrap over frames (``--n`` resamples, seed ``--seed``, drawn as
evaluation/bootstrap_ci.py draws them). The repeat arm (the reference run again) gives the noise floor. An
effect counts as real when its 95% interval excludes zero and its size is above 0.005. For replay arms the replay
reports say how many decisions had no stored reply (then the run's own decision was kept), so how exact the replay
is. With a ``mask`` entry the Vistas mask IoU against the human masks is computed with
evaluation/vistas/mask_quality.py for the reference and, for arms with ``box_masks``, for the boxes filled as
masks (what is left without SAM 2). The stage shares of the wall time come from the run logs named in ``timing``
(stage banners as in the timing runs). Everything is printed and written to ``RESULTS.json``.

``docs`` writes the table from ``RESULTS.json`` into ``docs/results.md`` between the lines
``<!-- stage ablation: start -->`` and ``<!-- stage ablation: end -->`` (appended if they are missing).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "vistas")]
import bootstrap_ci as bc  # noqa: E402

MIN_SIDE = 24.0
REAL = 0.005
START, END = "<!-- stage ablation: start -->", "<!-- stage ablation: end -->"


def markers(name: str) -> tuple[str, str]:
    """The lines that enclose a generated section in the results file."""

    return f"<!-- {name}: start -->", f"<!-- {name}: end -->"


def replay_share(replay: dict | None) -> tuple[int, int]:
    """Decisions of a replay without a saved reply, and all its decisions (stored masks are not decisions)."""

    if not replay:
        return 0, 0
    decisions = sum(v for k, v in replay.items() if not k.startswith("masks."))
    return sum(v for k, v in replay.items() if k.endswith("no_stored_reply")), decisions


# Stage banners of main.py's log, in order; a stage ends where the next one starts.
BANNERS = [
    ("scene", None),
    ("ontology", "ONTOLOGY REASONING"),
    ("grounding", "LOCATE ANYTHING GROUNDING"),
    ("annotation incl. grounding retry", "LOCATE ANYTHING SUMMARY"),
    ("detectors", "DETECTOR PROPOSALS"),
    ("fusion and VLM verification", "FINAL SAM 2 SEGMENTATION"),
    ("light state, occupants, SAM 2", "@annotation_pipeline.pipeline.light_state"),
    ("surface segmentation", "SURFACE SEGMENTATION"),
    ("combined output, export", "FINAL COMBINED OUTPUT"),
]
LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ - \w+ +- (\S+) - (.*)$")


def run_bounds(progress: Path, run: str) -> tuple[datetime | None, datetime | None]:
    """Start and end of one run in a queue's progress.log (lines "DATE TIME start RUN" and "DATE TIME end RUN")."""
    bounds: dict[str, datetime] = {}
    for line in Path(progress).read_text().splitlines():
        m = re.match(r"^(\S+ \S+) (start|end) (\S+)", line)
        if m and m.group(3).rstrip(":") == run:
            bounds.setdefault(m.group(2), datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
    return bounds.get("start"), bounds.get("end")


def stage_seconds(log: Path, start: datetime | None = None, end: datetime | None = None) -> dict[str, float]:
    """Wall seconds per stage of one run, from its log's stage banners; the run's start and end default to the
    log's first and last time stamps."""
    first: dict[str, datetime] = {}
    log_start = log_end = None
    for line in Path(log).read_text(errors="replace").replace("\r", "\n").splitlines():
        m = LINE.match(line)
        if not m:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        log_start = log_start or t
        log_end = t
        key = m.group(3).strip() if m.group(2) == "__main__" else "@" + m.group(2)
        first.setdefault(key, t)
    start, end = start or log_start, end or log_end
    marks = [(label, start if banner is None else first.get(banner)) for label, banner in BANNERS]
    marks = [(label, t) for label, t in marks if t is not None]
    return {label: ((marks[i + 1][1] if i + 1 < len(marks) else end) - t).total_seconds()
            for i, (label, t) in enumerate(marks)}


def to_groups(instances: list[str], ontology: str, work: Path, name: str) -> Path:
    """One group file for all exports of an arm and set."""
    merged: dict = {}
    for i, path in enumerate(instances):
        out = work / f"{name}_{i}.json"
        subprocess.run([sys.executable, str(HERE / "vistas" / "coco2groups.py"), path, ontology, str(out)],
                       check=True, capture_output=True)
        merged.update(json.loads(out.read_text()))
    target = work / f"{name}.json"
    target.write_text(json.dumps(merged))
    return target


def box_mask_export(instances: str, out: Path) -> Path:
    """The export with every mask replaced by its filled box (the mask a box gives without SAM 2)."""
    import numpy as np
    from mask_quality import encode_rle

    data = json.loads(Path(instances).read_text())
    sizes = {i["id"]: (i["height"], i["width"]) for i in data["images"]}
    for a in data["annotations"]:
        h, w = sizes[a["image_id"]]
        x, y, bw, bh = a["bbox"]
        mask = np.zeros((h, w), dtype=bool)
        mask[int(round(y)):int(round(y + bh)), int(round(x)):int(round(x + bw))] = True
        a["segmentation"] = encode_rle(mask)
        a["area"] = int(mask.sum())
    out.write_text(json.dumps(data))
    return out


def mask_iou(gt: str, vistas: str, ontology: str, exports: list[str], work: Path, name: str, n: int,
             seed: int) -> dict:
    """Mean mask IoU (objects of at least 24 px) of matched boxes against the human Vistas masks."""
    out = work / f"masks_{name}.json"
    cmd = [sys.executable, str(HERE / "vistas" / "mask_quality.py"), gt, vistas, ontology, *exports,
           "--min-side", "24", "--n", str(n), "--seed", str(seed), "--json", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    every = json.loads(out.read_text())["sizes"]["24"]["all"]
    return {"pairs": every["pairs"], "mean": every["mask_iou_mean"], "interval": every["mask_iou_interval"],
            "share_at_least_0.75": every["share_mask_iou_ge_0.75"]}


def replay_exactness(reports: list[str]) -> dict:
    """Decisions a replay took from stored replies, and those that had none (the run's decision was kept)."""
    total: dict[str, int] = {}
    for path in reports:
        use = json.loads(Path(path).read_text()).get("stored_replies", {}).get("use", {})
        for step, counts in use.items():
            for key, value in counts.items():
                total[f"{step}.{key}"] = total.get(f"{step}.{key}", 0) + value
    return total


def score(a) -> int:
    spec = json.loads(Path(a.arms).read_text())
    ref, rep = spec["reference"], spec.get("repeat")
    arms = spec["arms"]
    results: dict = {"reference": ref, "repeat": rep, "min_side": MIN_SIDE, "resamples": a.n, "seed": a.seed,
                     "real": REAL, "sets": {}, "arms": {}, "timing": {}}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for set_name, s in spec["sets"].items():
            files = {name: to_groups(arm["sets"][set_name], spec["ontology"], work, f"{set_name}_{name}")
                     for name, arm in arms.items() if set_name in arm.get("sets", {})}
            opts = SimpleNamespace(frames=None, signals_as_lights=s.get("signals_as_lights", False),
                                   min_side=MIN_SIDE, groups=s.get("groups"))
            runs = {name: bc.per_frame(s["gt"], str(path), opts) for name, path in files.items()}
            frames = sorted(set.intersection(*(set(r) for r in runs.values())))
            samples = bc.resamples(frames, a.n, a.seed)
            out = {"frames": len(frames), "arms": {}}
            for name, run in runs.items():
                against = arms[name].get("against", ref)
                point = bc.f1([run[f] for f in frames])
                if name == ref:
                    out["arms"][name] = {"f1": point}
                    print(f"{set_name} {name}: F1 {point:.4f}")
                    continue
                other = runs[against]
                diff = sorted(bc.f1([run[f] for f in smp]) - bc.f1([other[f] for f in smp]) for smp in samples)
                lo, hi = diff[int(0.025 * len(diff))], diff[int(0.975 * len(diff)) - 1]
                delta = point - bc.f1([other[f] for f in frames])
                real = (lo > 0 or hi < 0) and abs(delta) > REAL
                # Two-sided bootstrap p-value of the difference (at least one resample in the tail counted).
                tail = min(sum(d <= 0 for d in diff), sum(d >= 0 for d in diff))
                p = min(1.0, 2 * max(tail, 1) / len(diff))
                out["arms"][name] = {"f1": point, "against": against, "delta": delta, "lo": lo, "hi": hi,
                                     "real": real, "p": p}
                print(f"{set_name} {name}: F1 {point:.4f}; minus {against} {delta:+.4f} [{lo:+.4f}, {hi:+.4f}]; "
                      f"real effect {real}")
            if "mask" in s:
                gt, vistas = s["gt"], s["mask"]["vistas"]
                masks = {ref: mask_iou(gt, vistas, spec["ontology"], arms[ref]["sets"][set_name], work, ref, a.n,
                                       a.seed)}
                for name, arm in arms.items():
                    if arm.get("box_masks") and set_name in arm.get("sets", {}):
                        boxed = [str(box_mask_export(p, work / f"boxmask_{name}_{i}.json"))
                                 for i, p in enumerate(arm["sets"][set_name])]
                        masks[name] = mask_iou(gt, vistas, spec["ontology"], boxed, work, f"{name}_box", a.n, a.seed)
                for name, m in masks.items():
                    print(f"{set_name} {name}: mask IoU against human masks {json.dumps(m)}")
                out["mask_iou"] = masks
            results["sets"][set_name] = out
    for name, arm in arms.items():
        entry = {k: arm.get(k) for k in ("label", "how", "stage")}
        entry["short"] = name
        if arm.get("reports"):
            entry["replay"] = replay_exactness(arm["reports"])
            print(f"{name}: replay decisions {entry['replay']}")
        results["arms"][name] = entry
    for set_name, timing in spec.get("timing", {}).items():
        # {"log": run.log, "progress": the queue's progress.log, "run": the run's name in it} or just the log
        timing = timing if isinstance(timing, dict) else {"log": timing}
        log = timing["log"]
        start, end = run_bounds(timing["progress"], timing["run"]) if timing.get("progress") else (None, None)
        seconds = stage_seconds(Path(log), start, end)
        total = sum(seconds.values())
        results["timing"][set_name] = {k: v / total for k, v in seconds.items()}
        print(f"{set_name} stage shares of the wall time (from {log}): "
              + "; ".join(f"{k} {v / total:.1%}" for k, v in seconds.items()))
    Path(a.out).write_text(json.dumps(results, indent=1))
    return 0


def earlier_sentence(earlier: dict, label: str) -> str:
    """One sentence on an earlier result of the same comparison: its frames and the arms that were real."""
    parts = []
    for s, part in earlier["sets"].items():
        real = [f"{earlier['arms'].get(n, {}).get('short') or n} {r['delta']:+.4f}"
                for n, r in part["arms"].items() if r.get("real")]
        parts.append(f"{s} ({part['frames']} frames): " + (", ".join(real) if real else "no arm real"))
    return f"{label}: " + "; ".join(parts) + "."


def holm(pvalues: dict) -> dict:
    """Holm-adjusted p-values (step-down, monotone, capped at 1)."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    out, running, m = {}, 0.0, len(order)
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[key]))
        out[key] = running
    return out


def render(results: dict, name: str = "stage ablation", title: str = "Stage ablation",
           gpu_runs: tuple = (), notes: tuple = (), earlier: tuple[dict, str] | None = None) -> str:
    ref, rep = results["reference"], results.get("repeat")
    sets = list(results["sets"])
    start, end = markers(name)
    lines = [start, "", f"### {title}", "",
             f"Box F1 for objects of at least {results['min_side']:.0f} px on the frames of every arm "
             + ", ".join(f"({s}: {results['sets'][s]['frames']} frames)" for s in sets)
             + f"; differences to the arm named after \"vs\" with paired 95% bootstrap intervals over frames "
             f"({results['resamples']} resamples, seed {results['seed']}). The row {rep} is the full pipeline "
             f"run again: its difference is the noise floor. An effect counts as real when its interval excludes "
             f"zero and its size is above {results['real']}. "
             + ("Replay rows are rebuilt from the saved replies on the "
                "CPU and compared with the replay of the full pipeline; the last column counts the verification "
                "decisions that had no saved reply (then the run's decision was kept). A replay is exact only when "
                "there are none; the others are approximate. "
                if any(arm.get("replay") is not None for arm in results["arms"].values()) else "")
             + "Generated by `evaluation/stage_ablation.py`.", ""]
    head = "| Arm | How | " + " | ".join(f"{s}: F1, difference [95% interval]" for s in sets)
    head += " | Stage's share of the wall time (" + ", ".join(sets) + ") | Decisions without a saved reply (share) |"
    lines += [head, "|" + "---|" * (4 + len(sets))]
    # Holm correction over the arm comparisons (not the repeat of the reference), when p-values were computed.
    family = {(s, n): r["p"] for s in sets for n, r in results["sets"][s]["arms"].items()
              if "p" in r and n not in (ref, rep)}
    adjusted = holm(family) if family else {}
    for arm_name, arm in results["arms"].items():
        cells = []
        for s in sets:
            r = results["sets"][s]["arms"].get(arm_name)
            if r is None:
                cells.append("not run")
            elif arm_name == ref:
                cells.append(f"{r['f1']:.4f}")
            else:
                mark = " (real)" if r["real"] else ""
                label = results["arms"].get(r["against"], {}).get("short") or r["against"]
                holm_p = f", Holm p {adjusted[(s, arm_name)]:.3f}" if (s, arm_name) in adjusted else ""
                cells.append(f"{r['f1']:.4f}, {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] vs {label}{mark}"
                             f"{holm_p}")
        if all(c == "not run" for c in cells):
            continue  # an arm without results (not run in this comparison)
        stage = arm.get("stage")
        share = ", ".join(f"{results['timing'][s].get(stage, 0):.1%}" for s in results["timing"]) if stage else ""
        missing, decisions = replay_share(arm.get("replay"))
        how = arm.get("how") or ""
        count = ""
        if arm.get("replay") is not None:
            how = "exact (replay)" if missing == 0 else "approximate (replay)"
            if missing and arm_name in gpu_runs:
                how += "; GPU run below"
            count = f"{missing:,} of {decisions:,} ({missing / decisions:.1%})" if decisions else "0"
        lines.append(f"| {arm.get('label') or arm_name} | {how} | " + " | ".join(cells) + f" | {share} | {count} |")
    for s in sets:
        masks = results["sets"][s].get("mask_iou")
        if masks:
            lines += ["", f"Mask IoU against the human masks ({s}, matched boxes of at least 24 px): "
                      + "; ".join(f"{results['arms'].get(n, {}).get('label') or n}"
                                  f"{' (filled boxes)' if n != ref else ''}: {m['mean']:.3f} "
                                  f"[{m['interval'][0]:.3f}, {m['interval'][1]:.3f}], "
                                  f"{m['share_at_least_0.75']:.1%} at least 0.75 ({m['pairs']} pairs)"
                                  for n, m in masks.items()) + "."]
    if adjusted:
        lines += ["", f"Holm p: two-sided paired bootstrap p-values ({results['resamples']} resamples; at least one "
                  f"resample is counted in the tail, so the smallest possible value is {2 / results['resamples']:.3f}"
                  f"), Holm-corrected over the {len(adjusted)} arm comparisons of the table. Extra information "
                  "only: the rule fixed beforehand (interval excludes zero and size above the threshold) decides "
                  "what counts as real."]
    if earlier:
        lines += ["", earlier_sentence(*earlier)]
    for note in notes:
        lines += ["", note]
    lines += ["", end]
    return "\n".join(lines) + "\n"


def docs(a) -> int:
    results = json.loads(Path(a.results).read_text())
    earlier = (json.loads(Path(a.earlier).read_text()), a.earlier_label) if a.earlier else None
    section = render(results, a.name, a.title, tuple(x for x in a.gpu_runs.split(",") if x), tuple(a.note), earlier)
    print(section)
    path = Path(a.docs)
    text = path.read_text(encoding="utf-8")
    start, end = markers(a.name)
    if start in text and end in text:
        text = text[:text.index(start)] + section.rstrip("\n") + text[text.index(end) + len(end):]
    else:
        text = text.rstrip("\n") + "\n\n" + section
    path.write_text(text, encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("score")
    p.add_argument("--arms", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(handler=score)
    p = sub.add_parser("docs")
    p.add_argument("--results", required=True)
    p.add_argument("--docs", default=str(HERE.parent / "docs" / "results.md"))
    p.add_argument("--name", default="stage ablation", help="the section's marker name")
    p.add_argument("--title", default="Stage ablation", help="the section's heading")
    p.add_argument("--gpu-runs", default="", help="replay arms that also have a GPU run (comma separated)")
    p.add_argument("--note", action="append", default=[], help="a paragraph added below the table (repeatable)")
    p.add_argument("--earlier", help="results of an earlier, smaller run of the same arms: one sentence on it")
    p.add_argument("--earlier-label", default="Earlier result", help="how that sentence begins")
    p.set_defaults(handler=docs)
    a = ap.parse_args(argv)
    return a.handler(a)


if __name__ == "__main__":
    sys.exit(main())
