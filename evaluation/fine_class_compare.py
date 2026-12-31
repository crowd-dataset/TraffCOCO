"""
Fine classes of two runs of the same frames: how often their names differ, and which is right where the human labels
are finer than the scorer's merged groups.

  python evaluation/fine_class_compare.py --ontology traffic_ontology_v2.json \
         --set vistas GT.json A.json,B.json --set idd GT.json A.json,B.json [--names A B] [--n 2000] [--seed 0]
         [--json out.json]
  python evaluation/fine_class_compare.py --results out.json --docs docs/results.md [--names A B] [--note TEXT]

Each ``--set`` names a test set, its ground truth (the gt.json of evaluation/vistas/prepare.py or
evaluation/idd/prepare.py) and, for each of the two arms, its COCO exports (comma separated; several folders of one
arm are joined); a file already in group format with "cls" is taken as it is. --frames keeps only the listed frames,
--cluster-regex resamples whole clusters (drives) instead of frames. Printed:

1. Agreement between the arms: their boxes in the same frame are matched one to one, greedily by IoU (at least 0.5,
   like the scorer); among the matched boxes, the share whose fine class differs, by group (the first arm's group),
   and the 20 most frequent changes (first arm's class -> second arm's class).
2. Fine classes against human labels, only where the human labels are finer than the merged groups:
   - Mapillary Vistas: the families of evaluation/vistas/fine_labels.py (signal type, person or rider, arrow
     direction, sign kind, billboard or shop sign, truck or trailer), unchanged.
   - IDD: one family added here, fixed before any score of the arms was looked at: "autorickshaw". Its human boxes
     are the IDD boxes named autorickshaw; a box of ours makes a claim when its class is in the scorer's group
     other_vehicle; the claim is right when the class is auto_rickshaw, tuk_tuk or qingqi_rickshaw.
   For each family and arm: matched boxes and the share with the right fine class, and the second arm minus the first
   with a paired 95% bootstrap interval over frames (``--n`` resamples, seed ``--seed``, drawn as
   evaluation/bootstrap_ci.py draws them; the share is a ratio of the resampled sums).
   Everything else cannot be scored at a finer level: IDD has no subtypes of signs, lights, persons, riders or
   vehicles beyond its groups (besides one caravan), and Vistas has none for sign types beyond the sign kinds, for
   vehicles beyond its classes, or for markings other than arrows.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "vistas")]
import bootstrap_ci as bc  # noqa: E402

RICKSHAWS = {"auto_rickshaw", "tuk_tuk", "qingqi_rickshaw"}


def to_groups(exports: list[str], ontology: str, work: Path, name: str) -> dict:
    """The boxes of COCO exports in group format; a file already in group format ({frame: [{group, bbox, cls}]})
    is taken as it is."""
    merged: dict = {}
    for i, path in enumerate(exports):
        data = json.loads(Path(path).read_text())
        if not (isinstance(data, dict) and "images" in data and "annotations" in data):
            merged.update(data)
            continue
        out = work / f"{name}_{i}.json"
        subprocess.run([sys.executable, str(HERE / "vistas" / "coco2groups.py"), path, ontology, str(out)],
                       check=True, capture_output=True)
        merged.update(json.loads(out.read_text()))
    return merged


def iou(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def match(boxes_a: list[dict], boxes_b: list[dict], threshold: float = 0.5) -> list[tuple[dict, dict]]:
    """One-to-one greedy matching by IoU."""
    pairs = sorted(((iou(a["bbox"], b["bbox"]), i, j) for i, a in enumerate(boxes_a) for j, b in enumerate(boxes_b)),
                   reverse=True)
    used_a, used_b, out = set(), set(), []
    for value, i, j in pairs:
        if value < threshold:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out.append((boxes_a[i], boxes_b[j]))
    return out


def agreement(a: dict, b: dict) -> dict:
    by_group: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    changes: Counter = Counter()
    for frame in sorted(set(a) & set(b)):
        for x, y in match(a[frame], b[frame]):
            entry = by_group[x["group"]]
            entry[1] += 1
            if x["cls"] != y["cls"]:
                entry[0] += 1
                changes[(x["cls"], y["cls"])] += 1
    total = [sum(v[0] for v in by_group.values()), sum(v[1] for v in by_group.values())]
    return {"matched": total[1], "differ": total[0],
            "by_group": {g: {"matched": v[1], "differ": v[0]} for g, v in sorted(by_group.items())},
            "top_changes": [[f, t, n] for (f, t), n in changes.most_common(20)]}


def rickshaw_family(gt: dict, pred: dict) -> dict[str, list[int]]:
    """{frame: [right, matched]} of the IDD autorickshaw family."""
    out = {}
    for frame, boxes in pred.items():
        if frame not in gt:
            continue
        humans = [g for g in gt[frame]["boxes"] if g["name"] == "autorickshaw"]
        ours = [p for p in boxes if p["group"] == "other_vehicle"]
        pairs = match(ours, humans)
        out[frame] = [sum(p["cls"] in RICKSHAWS for p, _ in pairs), len(pairs)]
    return out


def compare_family(fa: dict, fb: dict, n: int, seed: int, cluster_regex: str | None = None) -> dict:
    frames = sorted(set(fa) & set(fb))

    def share(f, sample):
        right = sum(f[x][0] for x in sample)
        total = sum(f[x][1] for x in sample)
        return right / total if total else 0.0

    samples = bc.resamples(frames, n, seed, cluster_regex)
    diff = sorted(share(fb, s) - share(fa, s) for s in samples)
    return {"frames": len(frames),
            "a": {"matched": sum(fa[x][1] for x in frames), "share_right": share(fa, frames)},
            "b": {"matched": sum(fb[x][1] for x in frames), "share_right": share(fb, frames)},
            "difference": share(fb, frames) - share(fa, frames),
            "interval": [diff[int(0.025 * len(diff))], diff[int(0.975 * len(diff)) - 1]]}


FEW = 20
NAME = "fine classes of two runs"


def render(results: dict, na: str, nb: str, notes: tuple = (), name: str = NAME) -> str:
    start, end = f"<!-- {name}: start -->", f"<!-- {name}: end -->"
    lines = [start, f"## Fine classes: {na} against {nb}", "",
             f"Boxes of {na} and {nb} in the same frame matched one to one by IoU (at least 0.5). Generated by "
             "`evaluation/fine_class_compare.py`.", "",
             "| Set | Matched boxes | Fine class differs | Groups with the most changes (differ of matched) |",
             "|---|---|---|---|"]
    for name, r in results.items():
        ag = r["agreement"]
        top = sorted(ag["by_group"].items(), key=lambda kv: -kv[1]["differ"])[:5]
        groups = "; ".join(f"{g} {v['differ']} of {v['matched']}" for g, v in top)
        lines.append(f"| {name} | {ag['matched']} | {ag['differ']} ({ag['differ'] / max(1, ag['matched']):.1%}) | "
                     f"{groups} |")
    for name, r in results.items():
        changes = ", ".join(f"{f} -> {t} {n}" for f, t, n in r["agreement"]["top_changes"])
        lines += ["", f"The 20 most frequent changes on {name} ({na} -> {nb}): {changes}."]
    lines += ["", f"Fine class against the human labels, where they are finer than the merged groups: share of the "
              f"matched boxes whose fine class is right, and {nb} minus {na} with a paired 95% bootstrap interval "
              f"over frames. A box counts only when its class makes a claim the family can test, so the arms can "
              f"have different numbers of boxes. Families with fewer than {FEW} matched boxes in an arm are not "
              "scored; \"no claim\": an arm makes no claim the family can test.", "",
              f"| Set | Family | {na}: right of matched | {nb}: right of matched | Difference [95% interval] |",
              "|---|---|---|---|---|"]
    for name, r in results.items():
        for fam, f in r["families"].items():
            cells = [f"{round(x['share_right'] * x['matched'])} of {x['matched']} ({x['share_right']:.3f})"
                     for x in (f["a"], f["b"])]
            if min(f["a"]["matched"], f["b"]["matched"]) == 0:
                diff = "no claim"
            elif min(f["a"]["matched"], f["b"]["matched"]) < FEW:
                diff = "too few boxes"
            else:
                diff = f"{f['difference']:+.4f} [{f['interval'][0]:+.4f}, {f['interval'][1]:+.4f}]"
            lines.append(f"| {name} | {fam} | {cells[0]} | {cells[1]} | {diff} |")
    for note in notes:
        lines += ["", note]
    return "\n".join(lines + ["", end]) + "\n"


def write_docs(section: str, path: Path, name: str = NAME) -> None:
    start, end = f"<!-- {name}: start -->", f"<!-- {name}: end -->"
    text = path.read_text(encoding="utf-8")
    if start in text and end in text:
        text = text[:text.index(start)] + section.rstrip("\n") + text[text.index(end) + len(end):]
    else:
        text = text.rstrip("\n") + "\n\n" + section
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ontology")
    ap.add_argument("--set", nargs=4, action="append", metavar=("NAME", "GT", "A", "B"))
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", help="only the frames of this list (one per line)")
    ap.add_argument("--cluster-regex", help="resample whole clusters of frames, as evaluation/bootstrap_ci.py "
                    "(for IDD '__(.+)__' is the drive)")
    ap.add_argument("--json")
    ap.add_argument("--results", help="write the section from a stored --json result instead of computing")
    ap.add_argument("--docs", help="results file to write the section into")
    ap.add_argument("--note", action="append", default=[], help="a paragraph below the tables (repeatable)")
    ap.add_argument("--section", default=NAME, help="the name in the section's markers, so that several "
                    "comparisons can stand in one file")
    a = ap.parse_args(argv)
    na, nb = a.names
    if a.results:
        print(f"read from the stored result {a.results}")
        section = render(json.loads(Path(a.results).read_text()), na, nb, tuple(a.note), a.section)
        print(section)
        if a.docs:
            write_docs(section, Path(a.docs), a.section)
        return 0
    if not a.set or not a.ontology:
        ap.error("--set and --ontology are needed to compute")
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name, gt_path, exports_a, exports_b in a.set:
            ga = to_groups(exports_a.split(","), a.ontology, work, f"{name}_a")
            gb = to_groups(exports_b.split(","), a.ontology, work, f"{name}_b")
            if a.frames:
                keep = Path(a.frames).read_text().split()
                ga, gb = ({fr: g.get(fr, []) for fr in keep} for g in (ga, gb))
            gt = json.loads(Path(gt_path).read_text())
            out = {"agreement": agreement(ga, gb), "families": {}}
            ag = out["agreement"]
            print(f"== {name}: {ag['matched']} boxes matched between {na} and {nb}, fine class differs for "
                  f"{ag['differ']} ({ag['differ'] / max(1, ag['matched']):.1%})")
            for group, v in ag["by_group"].items():
                print(f"   {group}: {v['differ']} of {v['matched']} ({v['differ'] / max(1, v['matched']):.1%})")
            print(f"   most frequent changes ({na} -> {nb}):")
            for f, t, count in ag["top_changes"]:
                print(f"     {f} -> {t}: {count}")
            if name == "idd":
                families = {"autorickshaw": (rickshaw_family(gt, ga), rickshaw_family(gt, gb))}
            else:
                import fine_labels as fl
                families = {fam: (fl.match_family(gt, ga, fam)[0], fl.match_family(gt, gb, fam)[0])
                            for fam in fl.FAMILIES}
            for fam, (fa, fb) in families.items():
                r = compare_family(fa, fb, a.n, a.seed, a.cluster_regex)
                out["families"][fam] = r
                print(f"   {fam}: {na} {r['a']['share_right']:.3f} right of {r['a']['matched']}, {nb} "
                      f"{r['b']['share_right']:.3f} of {r['b']['matched']}; {nb} minus {na} {r['difference']:+.4f} "
                      f"[{r['interval'][0]:+.4f}, {r['interval'][1]:+.4f}]")
            results[name] = out
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
