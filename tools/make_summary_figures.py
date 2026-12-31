"""
Draw the summary figures and tables of the results as vector files.

  uv run --no-project --with matplotlib==3.10.1 python tools/make_summary_figures.py --out figures/summary

Writes a PDF and a PNG of each figure and prints every value drawn:

  source_map         the localities of the source videos, sized by hours of video
  operating_points   precision against recall of the pipeline and of the baselines
  group_f1           F1 per object group, pipeline against its two detectors merged
  learning_curve     F1 of the student against the number of training images
  stage_effects      change of F1 when one stage of the pipeline is left out
  ontology_classes   fine classes per category, valid worldwide or tied to places

and prints two tables: the source videos per continent, and the box tightness.
All numbers are read from mapping.csv, the ontology, figures/results.json,
figures/learning_curve_pilot.json and the generated tables of docs/results.md.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results.md"
ONTOLOGY = ROOT / "annotation_pipeline" / "models" / "ontology" / "traffic_ontology_v2.json"

OURS, MERGED, OTHER = "#eb6834", "#2a78d6", "#8a8984"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SETS = (("vistas", "Mapillary Vistas"), ("idd", "IDD"))


def setup() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42,
        "legend.frameon": False,
    })


def save(fig, out: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=400 if ext == "pdf" else 200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[{name}] written\n")


def md_tables(path: Path) -> list[dict]:
    """Every markdown table of a file: its header and its rows, as lists of cells."""
    tables, rows = [], []
    for line in path.read_text().splitlines() + [""]:
        if line.startswith("|"):
            rows.append([c.strip().strip("*") for c in line.strip().strip("|").split("|")])
        elif rows:
            tables.append({"head": rows[0], "rows": rows[2:]})
            rows = []
    return tables


def find_tables(start: list[str]) -> list[dict]:
    found = [t for t in md_tables(RESULTS) if t["head"][:len(start)] == start]
    if not found:
        raise SystemExit(f"{RESULTS.name}: no table that starts with {start}")
    return found


def source_rows(path: Path) -> list[dict]:
    """One row per locality: place, videos, and hours by day and night."""
    csv.field_size_limit(10 ** 9)
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            videos = [v for v in r["videos"].strip("[]").split(",") if v]
            hours = {0: 0.0, 1: 0.0}
            segments = 0
            columns = [ast.literal_eval(r[c]) for c in ("start_time", "end_time", "time_of_day")]
            for starts, ends, times in zip(*columns):
                for a, b, night in zip(starts, ends, times):
                    hours[night] += (b - a) / 3600
                    segments += 1
            rows.append({"continent": r["continent"], "country": r["iso3"], "lat": float(r["lat"]),
                         "lon": float(r["lon"]), "videos": set(videos), "segments": segments,
                         "day": hours[0], "night": hours[1]})
    return rows


def source_table(rows: list[dict]) -> None:
    print("Source videos per continent (mapping.csv)")
    groups = defaultdict(list)
    for r in rows:
        groups[r["continent"]].append(r)
    for name, part in sorted(groups.items()) + [("Total", rows)]:
        day, night = sum(r["day"] for r in part), sum(r["night"] for r in part)
        videos = set().union(*(r["videos"] for r in part))
        print(f"  {name} & {len({r['country'] for r in part}):,} & {len(part):,} & {len(videos):,} & "
              f"{sum(r['segments'] for r in part):,} & {day + night:,.0f} & {100 * night / (day + night):.0f}\\% \\\\")
    print()


def source_map(rows: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.9, 3.15))
    rows = sorted(rows, key=lambda r: -(r["day"] + r["night"]))
    size = [0.8 + 0.22 * (r["day"] + r["night"]) for r in rows]
    ax.scatter([r["lon"] for r in rows], [r["lat"] for r in rows], s=size, color=MERGED, alpha=0.45, linewidths=0,
               rasterized=True)  # 10,000 marks: a small image inside the PDF
    ax.set(xlim=(-180, 180), ylim=(-57, 80), xticks=range(-180, 181, 60), yticks=(-30, 0, 30, 60))
    ax.set_xticklabels([f"{abs(x)}°{'W' if x < 0 else 'E' if x > 0 else ''}" for x in range(-180, 181, 60)])
    ax.set_yticklabels(["30°S", "0°", "30°N", "60°N"])
    ax.grid(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    for h in (1, 100, 1000):
        ax.scatter([], [], s=0.8 + 0.22 * h, color=MERGED, alpha=0.45, linewidths=0, label=f"{h:,} h")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncols=3, title="Hours of video per locality",
              title_fontsize=7.5, columnspacing=2.5)
    top = max(rows, key=lambda r: r["day"] + r["night"])
    print(f"localities {len(rows):,}; most hours in one: {top['day'] + top['night']:.0f}")
    save(fig, out, "source_map")


def operating_points(out: Path) -> None:
    curves = json.loads((ROOT / "figures" / "results.json").read_text())["pr_min_side_24"]
    table = find_tables(["Method", "Trained on"])[0]
    column = {"vistas": 3, "idd": 5}
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.1), sharey=True)
    for ax, (key, title) in zip(axes, SETS):
        for f1 in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            r = [x / 10 for x in range(int(500 * f1 / (2 - f1)) * 2 + 2, 1000)]
            p = [f1 * 100 * x / (2 * x - f1 * 100) for x in r]
            ax.plot(r, p, color=GRID, lw=0.8, zorder=1)
            ax.text(89.5, f1 * 100 * 89.5 / (179 - f1 * 100), f"{f1}", fontsize=6.5, color=MUTED, va="center")
        for points in curves[key]["baselines"].values():
            points = [q for q in points if q[2] >= 20 and q[1] > 0]
            ax.plot([q[2] for q in points], [q[1] for q in points], color=OTHER, lw=0.8, alpha=0.55, zorder=2)
        print(f"{title}: precision, recall, F1 at 24 px")
        for row in table["rows"]:
            name = row[0]
            if "YOLO26x" in name:
                continue
            try:
                p, r, f1 = (float(x.strip("* ")) for x in row[column[key]].split("/"))
            except ValueError:  # a row without numbers yet (for example a gate still to be fitted)
                print(f"  {name}: no numbers ({row[column[key]]}), not drawn")
                continue
            print(f"  {name}: {p}, {r}, {f1}")
            ours = name.startswith("TraffCOCO")
            zero = row[1] == "open vocabulary"
            ax.scatter(r, p, s=46 if ours else 22, marker="*" if ours else "o" if zero else "s", zorder=4,
                       color=OURS if ours else "white" if zero else MERGED, linewidths=0.9,
                       edgecolors=OURS if ours else INK if zero else MERGED)
            short = name.replace("TraffCOCO, ", "Ours, ").replace(" (per-group NMS)", "").replace(" Swin-L", "")
            short = short.replace("YOLO11x + Mask2Former", "both merged").replace("Grounding", "G.")
            short = short.replace("Trained detector alone (YOLO26m)", "trained detector alone")
            short = short.replace("Ours, off-the-shelf detectors", "Ours (off-the-shelf)")
            short = short.replace("Ours, trained detector", "Ours (trained detector)")
            dx, dy, ha = LABELS[key].get(short, (5, 0, "left"))
            ax.annotate(short, (r, p), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=6.8)
        ax.set(xlim=(30, 89), ylim=(10, 95), xlabel="Recall (%)", title=title)
    axes[0].set_ylabel("Precision (%)")
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "operating_points")


# Label offsets in points, where the default (right of the mark) would collide.
LABELS = {
    "vistas": {"Mask2Former": (-5, 6, "right"), "YOLO-World-X": (4, -6, "left"), "YOLOE-26x": (0, -8, "center"),
               "MM-G.-DINO-L": (-5, 0, "right"), "LLMDet-L": (5, -1, "left"),
               "Ours (trained detector)": (-5, 5, "right"), "trained detector alone": (5, -6, "left"),
               "Ours (off-the-shelf)": (5, -5, "left")},
    "idd": {"Mask2Former": (-5, 5, "right"), "both merged": (-5, -4, "right"), "YOLOE-26x": (5, 4, "left"),
            "OWLv2-L": (5, -3, "left"), "OWLv2-B": (-5, -2, "right"),
            "MM-G.-DINO-L": (-5, 0, "right"), "Ours (trained detector)": (-6, -6, "right"),
            "trained detector alone": (5, -5, "left"), "Ours (off-the-shelf)": (5, -5, "left")},
}


GROUPS = {"ped_bike_signal": "ped./bicycle signal", "commercial_sign": "billboard, shop sign",
          "temp_barrier": "temporary barrier"}


def group_f1(out: Path, min_objects: int = 100) -> None:
    tables = find_tables(["Group", "Objects", "Ours P"])[:2]
    counts = [sum(int(r[1].replace(",", "")) >= min_objects for r in t["rows"]) for t in tables]
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 5.0), sharex=True, gridspec_kw={"height_ratios": counts})
    for ax, table, (_, title) in zip(axes, tables, SETS):
        rows = [r for r in table["rows"] if int(r[1].replace(",", "")) >= min_objects]
        rows.sort(key=lambda r: float(r[4]))
        print(f"{title}: group, objects, F1 ours, F1 merged")
        for y, r in enumerate(rows):
            ours = float(r[4])
            # A group the two detectors never propose has recall 0 there: no mark, not a score of 0.
            merged = float(r[7]) if float(r[6]) > 0 else None
            print(f"  {r[0]}, {r[1]}, {ours}, {merged}")
            if merged is not None:
                ax.plot([ours, merged], [y, y], color=OTHER, lw=1.2, alpha=0.6, zorder=2)
                ax.scatter(merged, y, s=20, color=MERGED, marker="s", zorder=3, linewidths=0)
            ax.scatter(ours, y, s=26, color=OURS, zorder=4, linewidths=0)
        ax.set_yticks(range(len(rows)), [f"{GROUPS.get(r[0], r[0].replace('_', ' '))} ({int(r[1].replace(',', '')):,})"
                                         for r in rows])
        ax.set(xlim=(0, 1), title=title)
        ax.grid(True, axis="x")
        ax.tick_params(axis="y", length=0)
    axes[1].set_xlabel("F1, objects of at least 24 px")
    axes[0].scatter([], [], s=26, color=OURS, label="Pipeline")
    axes[0].scatter([], [], s=20, color=MERGED, marker="s", label="Its two detectors, merged")
    axes[0].legend(loc="lower right", handletextpad=0.2, borderpad=0)
    fig.tight_layout(h_pad=0.8)
    save(fig, out, "group_f1")


def learning_curve(out: Path) -> None:
    data = json.loads((ROOT / "figures" / "learning_curve_pilot.json").read_text())
    sizes = data["sizes"]
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.95), sharey=True)
    for ax, (key, title) in zip(axes, SETS):
        for kind, colour, marker in (("human", MERGED, "s"), ("teacher", OURS, "o")):
            rows = [data["sets"][key]["models"][f"{kind}_{n}"] for n in sizes]
            f1 = [r["f1"] for r in rows]
            err = [[r["f1"] - r["ci"][0] for r in rows], [r["ci"][1] - r["f1"] for r in rows]]
            ax.errorbar(sizes, f1, yerr=err, color=colour, marker=marker, ms=3.8, lw=1.4, elinewidth=0.8,
                        label=f"{kind.capitalize()} labels")
            print(f"{title}, {kind} labels: " + ", ".join(f"{n}: {v:.3f}" for n, v in zip(sizes, f1)))
        ax.set_xscale("log")
        ax.set_xticks(sizes, ["250", "500", "1,000", "1,799"])
        ax.minorticks_off()
        ax.set(title=title, xlim=(210, 2150))
        ax.grid(True, axis="y")
        ax.tick_params(axis="x", labelsize=6.8)
    axes[0].set_ylabel("F1")
    axes[1].legend(loc="lower right", handlelength=1.4, borderpad=0)
    fig.supxlabel("Training images", fontsize=8, y=0.03)
    fig.tight_layout(w_pad=0.6, pad=0.3)
    save(fig, out, "learning_curve")


def stage_effects(out: Path) -> None:
    names = {
        "no detector proposals": "No detector proposals", "no YOLO26x": "No YOLO26x",
        "no Mask2Former": "No Mask2Former", "no grounding retry": "No grounding retry",
        "ontology by string matching": "Word overlap for retrieval", "no VLM verification": "No verification*",
        "no occupant check": "No occupant check*", "no SAM": "No SAM 2 masks*",
    }
    # The table of GPU runs comes second and replaces the replayed row of the same stage.
    effects = {}
    number = r"([+-]\d\.\d+) \[([+-]\d\.\d+), ([+-]\d\.\d+)\]"
    for table in find_tables(["Arm", "How"]):
        for row in table["rows"]:
            for start, label in names.items():
                if row[0].startswith(start):
                    effects[label] = [tuple(map(float, re.search(number, row[c]).groups())) for c in (3, 2)]
    order = [n for n in names.values() if n in effects][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.2), sharey=True)
    for i, (ax, (_, title)) in enumerate(zip(axes, SETS)):
        print(f"{title}: change of F1 [95% interval]")
        ax.axvspan(-0.005, 0.005, color=GRID, zorder=0, lw=0)
        ax.axvline(0, color=MUTED, lw=0.7, zorder=1)
        for y, name in enumerate(order):
            d, low, high = effects[name][i]
            # copysign: an end written -0.0000 lies below zero.
            real = math.copysign(1, low) == math.copysign(1, high) and abs(d) > 0.005
            print(f"  {name}: {d:+.4f} [{low:+.4f}, {high:+.4f}]{' real' if real else ''}")
            ax.plot([low, high], [y, y], color=OURS if real else OTHER, lw=1.4, solid_capstyle="butt")
            ax.scatter(d, y, s=24, color=OURS if real else "white", edgecolors=OURS if real else OTHER, zorder=3)
        ax.set(title=title, xlabel="Change of F1", xlim=(-0.2, 0.025))
        ax.set_yticks(range(len(order)), order)
        ax.grid(True, axis="x")
        ax.tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "stage_effects")


def ontology_classes(out: Path) -> None:
    data = json.loads(ONTOLOGY.read_text())
    classes = data if isinstance(data, list) else data["classes"]
    world, tied = Counter(), Counter()
    for c in classes:
        name = c["super_category"].replace("_", " ").capitalize()
        # "Global" may carry a remark in brackets or a list of places after it.
        is_global = "global" in [p.split("(")[0].strip().lower() for p in c["country"].split(",")]
        (world if is_global else tied)[name] += 1
    order = sorted(world | tied, key=lambda n: world[n] + tied[n])
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    for y, n in enumerate(order):
        ax.barh(y, world[n], height=0.62, color=MERGED, label="Valid worldwide" if y == 0 else None)
        ax.barh(y, tied[n], left=world[n], height=0.62, color=OURS, edgecolor="white", linewidth=0.8,
                label="Tied to countries or regions" if y == 0 else None)
        ax.text(world[n] + tied[n] + 3, y, f"{world[n] + tied[n]}", va="center", fontsize=7.5)
        print(f"  {n}: {world[n]} worldwide, {tied[n]} tied to places")
    print(f"  all: {sum(world.values())} worldwide, {sum(tied.values())} tied to places")
    ax.set_yticks(range(len(order)), order)
    ax.set(xlabel="Fine classes", xlim=(0, math.ceil(1.1 * max(world[n] + tied[n] for n in order))))
    ax.grid(True, axis="x")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", handlelength=1)
    fig.tight_layout(pad=0.3)
    save(fig, out, "ontology_classes")


def tightness_table() -> None:
    table = next(t for t in md_tables(RESULTS) if "@0.75" in " ".join(t["head"]))
    print("Box tightness: F1 at IoU 0.5, F1 at IoU 0.75, mean IoU of the matched boxes (Vistas, then IDD)")
    for row in table["rows"]:
        print(f"  {row[0]} & " + " & ".join(c.strip() for cell in row[1:3] for c in cell.split("/")) + r" \\")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "figures" / "summary")
    ap.add_argument("--mapping", type=Path, default=ROOT / "mapping.csv")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    setup()
    rows = source_rows(args.mapping)
    source_table(rows)
    source_map(rows, args.out)
    operating_points(args.out)
    group_f1(args.out)
    learning_curve(args.out)
    stage_effects(args.out)
    ontology_classes(args.out)
    tightness_table()


if __name__ == "__main__":
    main()
