"""
Cost model of labelling with the teacher and training the student, on one GPU machine.

  python evaluation/cost_model.py --timing TIMING_FOLDER --student STUDENT_FOLDER
         [--curve figures/learning_curve_pilot.json] [--epochs 80] [--json out.json] [--docs docs/results.md]

TIMING_FOLDER holds the timing runs of the teacher (``progress.log`` with lines "DATE TIME start RUN" and
"DATE TIME end RUN"; one folder per run with ``run.log`` and its frames in ``random_frames/``): ``a_<set>`` is the
whole pipeline as released, ``b_<set>_ref`` and ``b_<set>_lever`` are the same frames restarted from the saved
annotation without and with the verification setting that skips the questions about detector-added boxes. The
teacher's seconds per frame are the wall time of ``a_<set>`` per frame, and with that setting
``a - b_ref + b_lever``.

STUDENT_FOLDER is a learning-curve run of the student: ``train_<model>.log`` (Ultralytics, "N epochs completed in H
hours"), the training data of each model, ``progress.log`` (lines "trained" and "predicted") and ``predict.log``
("B boxes on F frames -> ..."). Training seconds per image and epoch come from the model trained alone on the GPU
(``--alone``, default human_1799, whose training images are counted in ``human_png/images/train``); the student's
labelling seconds per frame are the wall time of the prediction step over all frames it predicted (model loading and
image reading included).

The learning curve (``--curve``, made by tools/make_learning_curve.py) gives the F1 of students trained on 250 to
1,799 teacher-labelled frames; a line F1 = a + b ln(frames) is fitted to it per test set, and its value at larger
sizes is printed as an extrapolation, far outside the measured range.

Printed: every input with the file it came from, the per-frame costs, and for each dataset size the GPU-days of
teacher labelling (as released and with the setting), of student labelling and of student training (``--epochs``
epochs), the teacher's share of the total, and the fitted F1. With ``--docs`` the same table is written between
``<!-- cost model: start -->`` and ``<!-- cost model: end -->`` in that file (appended if the lines are missing).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

SIZES = (20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000, 2_000_000)
START, END = "<!-- cost model: start -->", "<!-- cost model: end -->"
IMAGES = (".png", ".jpg", ".jpeg")
DAY = 86400.0


def stamp(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")


def run_seconds(progress: Path) -> dict[str, float]:
    """Wall seconds of every run of a queue's progress.log."""
    bounds: dict[str, dict[str, datetime]] = {}
    for line in progress.read_text().splitlines():
        m = re.match(r"^(\S+ \S+) (start|end) (\S+)", line)
        if m:
            bounds.setdefault(m.group(3), {}).setdefault(m.group(2), stamp(m.group(1)))
    return {run: (b["end"] - b["start"]).total_seconds() for run, b in bounds.items() if "start" in b and "end" in b}


def count_images(folder: Path) -> int:
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in IMAGES)


def teacher_costs(root: Path) -> dict:
    """Seconds per frame of the teacher per test set, as released and with the verification setting."""
    seconds = run_seconds(root / "progress.log")
    out = {}
    for run in sorted(r for r in seconds if r.startswith("a_")):
        name = run[2:]
        frames = count_images(root / run / "random_frames")
        released = seconds[run]
        ref, lever = seconds.get(f"b_{name}_ref"), seconds.get(f"b_{name}_lever")
        with_setting = released - ref + lever if ref is not None and lever is not None else None
        out[name] = {"frames": frames, "released": released / frames,
                     "with_setting": with_setting / frames if with_setting is not None else None}
    frames = sum(v["frames"] for v in out.values())
    out["pooled"] = {"frames": frames,
                     "released": sum(v["released"] * v["frames"] for v in out.values()) / frames,
                     "with_setting": sum(v["with_setting"] * v["frames"] for v in out.values()) / frames}
    return out


def student_costs(root: Path, alone: str) -> dict:
    """Training seconds per image and epoch, and labelling seconds per frame, of the student."""
    text = (root / f"train_{alone}.log").read_text(errors="replace")
    m = re.findall(r"(\d+) epochs completed in ([\d.]+) hours", text)
    epochs, hours = int(m[-1][0]), float(m[-1][1])
    images = count_images(root / "human_png" / "images" / "train") if alone.startswith("human_") and \
        (root / "human_png").is_dir() else None
    if images is None:
        raise SystemExit(f"cannot count the training images of {alone}")
    times = {}
    for line in (root / "progress.log").read_text().splitlines():
        m2 = re.match(r"^(\S+ \S+) (trained|predicted)$", line)
        if m2:
            times[m2.group(2)] = stamp(m2.group(1))
    predicted = sum(int(f) for f in re.findall(r"boxes on (\d+) frames ->", (root / "predict.log").read_text()))
    predict_seconds = (times["predicted"] - times["trained"]).total_seconds()
    return {"alone": alone, "epochs": epochs, "hours": hours, "train_images": images,
            "train_seconds_per_image_epoch": hours * 3600 / (epochs * images),
            "predicted_frames": predicted, "predict_seconds": predict_seconds,
            "label_seconds_per_frame": predict_seconds / predicted}


def fit_curve(curve: dict) -> dict:
    """F1 = a + b ln(frames), least squares on the teacher-label students, per test set."""
    out = {}
    for name, s in curve["sets"].items():
        points = [(int(k.split("_")[1]), v["f1"]) for k, v in s["models"].items() if k.startswith("teacher_")]
        xs = [math.log(n) for n, _ in points]
        ys = [f for _, f in points]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        out[name] = {"a": my - b * mx, "b": b, "points": sorted(points),
                     "gain_per_doubling": b * math.log(2)}
    return out


def table(teacher: dict, student: dict, fits: dict, epochs: int) -> list[dict]:
    rows = []
    for n in SIZES:
        t_rel = n * teacher["pooled"]["released"] / DAY
        t_set = n * teacher["pooled"]["with_setting"] / DAY
        s_lab = n * student["label_seconds_per_frame"] / DAY
        s_train = n * epochs * student["train_seconds_per_image_epoch"] / DAY
        rows.append({"frames": n, "teacher_days_released": t_rel, "teacher_days_setting": t_set,
                     "student_label_days": s_lab, "student_train_days": s_train,
                     "teacher_share": t_set / (t_set + s_train),
                     "f1_fit": {k: f["a"] + f["b"] * math.log(n) for k, f in fits.items()}})
    return rows


# Published times of human annotation, read in the papers themselves (where: section and page of the PDF).
HUMAN = [
    {"source": "Cordts et al., The Cityscapes Dataset for Semantic Urban Scene Understanding (CVPR 2016; "
               "arXiv:1604.01685)",
     "where": "Section 2.2, Classes and annotations, page 2",
     "what": "fine pixel-level annotation and quality control",
     "seconds": 1.5 * 3600, "per": "image", "note": "more than 1.5 h on average for a single image"},
    {"source": "Cordts et al. (as above)", "where": "Section 2.2, page 3",
     "what": "coarse polygon annotation", "seconds": 7 * 60, "per": "image",
     "note": "aimed at less than 7 min of annotation time per image"},
    # The same abstract quotes 35 s for drawing a box the usual way, from another paper (not opened): left out.
    {"source": "Papadopoulos et al., Extreme clicking for efficient object annotation (ICCV 2017; "
               "arXiv:1708.02750)", "where": "Abstract, page 1",
     "what": "one box by extreme clicking", "seconds": 7, "per": "box", "note": "7 s per box"},
]


def boxes_per_frame(gt: Path, min_side: float = 24.0) -> float:
    """Mean number of ground-truth boxes per frame whose shorter side is at least min_side (the scored objects)."""
    data = json.loads(Path(gt).read_text())
    count = sum(1 for v in data.values() for b in v["boxes"]
                if min(b["bbox"][2] - b["bbox"][0], b["bbox"][3] - b["bbox"][1]) >= min_side)
    return count / len(data)


def human_rows(teacher: dict, boxes: dict[str, float]) -> list[dict]:
    """Published human times per frame (per box times the scored boxes per frame of each test set)."""
    rows = []
    for h in HUMAN:
        if h["per"] == "box":
            per_frame = {name: h["seconds"] * n for name, n in boxes.items()}
        else:
            per_frame = {"any": h["seconds"]}
        rows.append(dict(h, seconds_per_frame=per_frame))
    return rows


def render(result: dict) -> str:
    teacher, student, fits = result["teacher"], result["student"], result["fits"]
    rows, epochs, sources = result["rows"], result["epochs"], result["sources"]
    sets = [k for k in teacher if k != "pooled"]
    lines = [START, "", "### Cost model: teacher labelling and student training on one GPU machine", "",
             "Teacher seconds per frame (wall time of the timing runs, VLM server already up): "
             + "; ".join(f"{k} ({teacher[k]['frames']} frames) {teacher[k]['released']:.1f} as released, "
                         f"{teacher[k]['with_setting']:.1f} without the questions about detector-added boxes"
                         for k in sets)
             + f"; pooled {teacher['pooled']['released']:.1f} and {teacher['pooled']['with_setting']:.1f}.",
             "",
             f"Student (YOLO26m, 1,280 px): training {student['train_seconds_per_image_epoch']:.3f} s per image and "
             f"epoch ({student['alone']}: {student['epochs']} epochs on {student['train_images']} images in "
             f"{student['hours']:.2f} h, alone on the GPU, validation included); labelling "
             f"{student['label_seconds_per_frame']:.3f} s per frame ({student['predicted_frames']} frames in "
             f"{student['predict_seconds']:.0f} s, loading and reading included).",
             "",
             "Learning curve of students on teacher labels, F1 = a + b ln(frames) fitted to 250 to 1,799 frames: "
             + "; ".join(f"{k}: a {f['a']:.4f}, b {f['b']:.4f} (+{f['gain_per_doubling']:.4f} F1 per doubling)"
                         for k, f in fits.items())
             + ". Values beyond 1,799 frames are extrapolations of four points and only show the scale.",
             "",
             f"GPU-days for a dataset of N frames (pooled teacher cost; student training for {epochs} epochs, the "
             f"learning-curve setting; the teacher and a training never share the GPU, so the days add up):", "",
             "| N frames | Teacher, as released | Teacher, with the setting | Student labelling | "
             f"Student training ({epochs} epochs) | Teacher's share | Fitted F1 ("
             + ", ".join(fits) + ") |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['frames']:,} | {r['teacher_days_released']:.1f} | {r['teacher_days_setting']:.1f} | "
                     f"{r['student_label_days']:.2f} | {r['student_train_days']:.1f} | {r['teacher_share']:.0%} | "
                     + ", ".join(f"{v:.3f}" for v in r["f1_fit"].values()) + " |")
    if result.get("human"):
        boxes = result["boxes_per_frame"]
        lines += ["", "Published times of human annotation (person time, not GPU time; the teacher needs "
                  f"{teacher['pooled']['with_setting']:.1f} GPU seconds per frame). Per-box times are multiplied by "
                  "the scored ground-truth boxes per frame (shorter side at least 24 px: "
                  + ", ".join(f"{k} {v:.1f}" for k, v in boxes.items()) + ").", "",
                  "| Source | Where in the paper | What | Published time | Seconds per frame |",
                  "|---|---|---|---|---|"]
        for h in result["human"]:
            per = ", ".join(f"{k} {v:,.0f}" if k != "any" else f"{v:,.0f}"
                            for k, v in h["seconds_per_frame"].items())
            lines.append(f"| {h['source']} | {h['where']} | {h['what']} | {h['note']} | {per} |")
        lines += ["", "These are polygon or box annotation of other label sets, so they show the scale only."]
    if result.get("figure"):
        lines += ["", f"Figure: `{result['figure']}.png` (interactive: `{result['figure']}.html`), F1 of the student "
                  "against the GPU-days of teacher labelling and training."]
    lines += ["", "Inputs: " + "; ".join(f"{k} from `{v}`" for k, v in sources.items())
              + ". Generated by `evaluation/cost_model.py`.", "", END]
    return "\n".join(lines) + "\n"


def figure(result: dict, prefix: Path) -> None:
    """F1 of the student against GPU-days (teacher labelling with the setting, plus training), PNG and HTML."""
    import plotly.graph_objects as go

    teacher, student, epochs = result["teacher"], result["student"], result["epochs"]

    def days(n: float) -> float:
        return n * (teacher["pooled"]["with_setting"] + epochs * student["train_seconds_per_image_epoch"]) / 86400

    fig = go.Figure()
    colours = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for (name, f), colour in zip(result["fits"].items(), colours):
        measured = [n for n, _ in f["points"]]
        grid = [measured[0] * (2_000_000 / measured[0]) ** (k / 200) for k in range(201)]
        inside = [n for n in grid if n <= measured[-1]]
        beyond = [n for n in grid if n >= measured[-1]]
        for part, dash, label in ((inside, "solid", "fit"), (beyond, "dash", "extrapolation")):
            fig.add_trace(go.Scatter(x=[days(n) for n in part], y=[f["a"] + f["b"] * math.log(n) for n in part],
                                     mode="lines", line=dict(color=colour, dash=dash),
                                     name=f"{name}: {label}",
                                     hovertemplate="%{x:.2f} GPU-days, F1 %{y:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[days(n) for n, _ in f["points"]], y=[v for _, v in f["points"]],
                                 mode="markers", marker=dict(color=colour, size=8),
                                 name=f"{name}: measured (250 to 1,799 frames)",
                                 text=[f"{n:,} frames" for n, _ in f["points"]],
                                 hovertemplate="%{text}: %{x:.2f} GPU-days, F1 %{y:.3f}<extra></extra>"))
    fig.update_layout(template="plotly_white", width=900, height=520,
                      xaxis=dict(type="log", title="GPU-days (teacher labelling and student training)"),
                      yaxis=dict(title="Student F1 (objects of at least 24 px)"),
                      title="Student F1 against GPU-days (fitted on teacher labels; dashed: extrapolation)")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(prefix) + ".html", include_plotlyjs=True, full_html=True)
    fig.write_image(str(prefix) + ".png", scale=2)


def write_docs(path: Path, section: str) -> None:
    text = path.read_text(encoding="utf-8")
    if START in text and END in text:
        text = text[:text.index(START)] + section.rstrip("\n") + text[text.index(END) + len(END):]
    else:
        text = text.rstrip("\n") + "\n\n" + section
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timing", type=Path)
    ap.add_argument("--student", type=Path)
    ap.add_argument("--alone", default="human_1799")
    ap.add_argument("--curve", type=Path, default=Path(__file__).resolve().parents[1] / "figures"
                    / "learning_curve_pilot.json")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--gt", action="append", default=[], metavar="SET=GT.json",
                    help="ground truth of a test set, for the scored boxes per frame (repeatable)")
    ap.add_argument("--stored", type=Path, help="read the costs from this --json file of an earlier run")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--docs", type=Path)
    ap.add_argument("--figure", type=Path, help="write the figure to this path (.png and .html are added)")
    a = ap.parse_args(argv)
    if a.stored:
        result = json.loads(a.stored.read_text())
        print(f"Costs read from the stored result {a.stored} (made by this script from the timing logs).")
    else:
        if not (a.timing and a.student):
            ap.error("--timing and --student are needed unless --stored is given")
        teacher = teacher_costs(a.timing)
        student = student_costs(a.student, a.alone)
        fits = fit_curve(json.loads(a.curve.read_text()))
        home = str(Path.home())
        result = {"teacher": teacher, "student": student, "fits": fits, "epochs": a.epochs,
                  "rows": table(teacher, student, fits, a.epochs),
                  "sources": {"teacher timing": str(a.timing).replace(home, "~"),
                              "student timing": str(a.student).replace(home, "~"), "learning curve": a.curve.name}}
        if a.gt:
            result["boxes_per_frame"] = {k: boxes_per_frame(Path(v)) for k, v in (g.split("=", 1) for g in a.gt)}
            result["human"] = human_rows(teacher, result["boxes_per_frame"])
    if a.figure:
        figure(result, a.figure)
        root = Path(__file__).resolve().parents[1]
        result = dict(result, figure=str(a.figure.resolve().relative_to(root)) if a.figure.resolve().is_relative_to(
            root) else a.figure.name)
    section = render(result)
    print(json.dumps({k: result[k] for k in ("teacher", "student", "fits") if k in result}, indent=1, default=str))
    print(section)
    if a.json:
        a.json.write_text(json.dumps({k: v for k, v in result.items() if k != "figure"}, indent=1, default=str))
    if a.docs:
        write_docs(a.docs, section)
    return 0


if __name__ == "__main__":
    sys.exit(main())
