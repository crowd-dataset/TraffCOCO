"""
The table of boxes against human labels, written from stored results of evaluation/score_runs.py.

  python evaluation/score_table.py --vistas vistas.json --idd idd_drives.json [--docs docs/results.md]
         [--more-vistas FILE] [--more-idd FILE] [--rename OLD=NEW] [--precise-pending] [--set "all frames"]
         [--variant "all groups"]

Reads, for Mapillary Vistas and IDD, the result files of score_runs.py (all files scored on the same frames) and
prints one Markdown section: a row per method with F1 at all sizes and precision / recall / F1 for objects of at
least 24 px, the best value of each column in bold, and the paired differences in F1 of the labels against the
detector inside them, the earlier labels and the strongest baselines, each with its 95% bootstrap interval as
stored (IDD resampled by whole drives when the file was made with --cluster-regex), and, with --pr-vistas /
--pr-idd, those of precision and recall from another result on the same files and draws (its F1 intervals must be
the same). With --more-vistas / --more-idd (repeatable) the files and pairs of further results of score_runs.py on
the same frames and draws are added (a file or pair already present must have the same numbers), with --rename
OLD=NEW mapping their names to those of the table. With --precise-pending the high-precision rows are written as
waiting for their gate, without numbers. With --docs the section replaces the
part between its markers in that file (or is added at its end).

The names in the result files are those of the scoring runs: ``labels`` (the labels of the trained-detector
configuration), ``labels_precise``, ``detector_alone`` (its trained detector alone, saved proposals;
``detector_at_0.25`` and ``detector_at_0.40`` keep only its boxes with score at least 0.25 or 0.40), ``reported``
and ``reported_precise`` (the labels of the off-the-shelf-detector configuration) and the baselines.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

NAME = "boxes against human labels, two configurations"
# (key in the result files, method, trained on); the order of the rows
ROWS = (
    ("grounding_dino_b", "Grounding DINO-B", "open vocabulary"),
    ("owlv2_b", "OWLv2-B", "open vocabulary"),
    ("yolo_world_x", "YOLO-World-X", "open vocabulary"),
    ("owlv2_l", "OWLv2-L", "open vocabulary"),
    ("mm_grounding_dino_l", "MM-Grounding-DINO-L", "open vocabulary"),
    ("llmdet_l", "LLMDet-L", "open vocabulary"),
    ("florence2_l", "Florence-2-L", "open vocabulary"),
    ("yoloe_26x", "YOLOE-26x", "open vocabulary"),
    ("yolo11x", "YOLO11x", "COCO"),
    ("yolo26x", "YOLO26x", "COCO"),
    ("mask2former", "Mask2Former Swin-L", "Vistas"),
    ("yolo11x_mask2former", "YOLO11x + Mask2Former (per-group NMS)", "COCO, Vistas"),
    ("yolo26x_mask2former", "YOLO26x + Mask2Former (per-group NMS)", "COCO, Vistas"),
    ("detector_alone", "Trained detector alone (YOLO26m)", "Vistas training labels"),
    ("detector_at_0.25", "Trained detector alone, score >= 0.25", "Vistas training labels"),
    ("detector_at_0.40", "Trained detector alone, score >= 0.40", "Vistas training labels"),
    ("reported", "TraffCOCO, off-the-shelf detectors", "COCO, Vistas (its detectors)"),
    ("reported_precise", "TraffCOCO, off-the-shelf detectors, high precision", "COCO, Vistas (its detectors)"),
    ("labels", "TraffCOCO, trained detector", "Vistas training labels (its detector)"),
    ("labels_precise", "TraffCOCO, trained detector, high precision", "Vistas training labels (its detector)"),
)
PENDING = {"labels_precise"}
FULL, PRECISE = "trained detector", "trained detector, high precision"
# (pair, labels of TraffCOCO on the left, method on the right)
PAIRS = (("labels:detector_alone", FULL, "trained detector alone"),
         ("labels:detector_at_0.25", FULL, "trained detector alone, score >= 0.25"),
         ("labels:reported", FULL, "off-the-shelf-detector labels"),
         ("labels:yoloe_26x", FULL, "YOLOE-26x"), ("labels:yolo26x_mask2former", FULL, "YOLO26x + Mask2Former"),
         ("labels_precise:detector_at_0.40", PRECISE, "trained detector alone, score >= 0.40"),
         ("labels_precise:reported_precise", PRECISE, "off-the-shelf-detector labels, high precision"))
SETS = (("vistas", "Vistas"), ("idd", "IDD"))


def cells(results: dict, key: str, set_name: str, variant: str) -> dict | None:
    """{"all": F1 at all sizes, "24": (P, R, F1) at 24 px} of one file, or None if it was not scored."""

    out = {}
    for side in ("0", "24"):
        files = results["sides"][side]["sets"][set_name]["variants"][variant]["files"]
        if key not in files:
            return None
        f = files[key]
        out[side] = (100 * f["P"], 100 * f["R"], f["F1"])
    return out


def resampled_by(text: str) -> str:
    """'whole clusters (102) by __(.+)__' -> '102 whole drives' (the IDD drive is the part between double
    underscores); 'frames' -> 'images'."""
    m = re.match(r"whole clusters \((\d+)\) by (.*)", text)
    if not m:
        return "images" if text == "frames" else text
    return f"{m.group(1)} whole {'drives' if m.group(2) == '__(.+)__' else 'clusters'}"


def merge_pairs(results: dict, extra: dict) -> None:
    """Add to ``results`` the precision and recall intervals of the pairs in ``extra`` (a result of score_runs.py on
    the same files, frames and draws); their F1 intervals must be the same as those already in ``results``."""
    for side, sd in extra["sides"].items():
        for set_name, st in sd["sets"].items():
            for var, v in st["variants"].items():
                target = results["sides"][side]["sets"][set_name]["variants"][var]["pairs"]
                for pair, d in v["pairs"].items():
                    if pair in target and "P" in d:
                        if [round(x, 10) for x in target[pair]["all"]] != [round(x, 10) for x in d["all"]]:
                            raise SystemExit(f"{pair}, {side} px, {set_name}: F1 interval differs between the files")
                        target[pair]["P"], target[pair]["R"] = d["P"], d["R"]


def _same(a: list | dict, b: list | dict) -> bool:
    if isinstance(a, dict):
        return _same([a[k] for k in ("P", "R", "F1")], [b[k] for k in ("P", "R", "F1")])
    return [round(x, 10) for x in a] == [round(x, 10) for x in b]


def drop(results: dict, names: set[str]) -> None:
    """Remove the files of these names, and their pairs, from ``results``."""
    for sd in results["sides"].values():
        for st in sd["sets"].values():
            for v in st["variants"].values():
                for part in ("files", "pairs"):
                    for k in [k for k in v[part] if any(x in names for x in k.split(":"))]:
                        del v[part][k]


def merge_more(results: dict, extra: dict, rename: dict[str, str] | None = None) -> None:
    """Add to ``results`` the files and pairs of ``extra`` (a result of score_runs.py on the same frames and draws),
    for the sets and variants both hold, names mapped by ``rename``. A file or pair already present must have the
    same numbers; precision and recall intervals missing from a present pair are added. A file of ``extra`` whose
    name ``rename`` maps to (not from) is left out, with its pairs: the renamed file takes its place (call ``drop``
    on ``results`` for those names first)."""
    rename = rename or {}
    replaced = set(rename.values())

    def name(k: str) -> str:
        return ":".join(rename.get(x, x) for x in k.split(":"))

    def stale(k: str) -> bool:
        return any(x in replaced and x not in rename for x in k.split(":"))

    for side, sd in extra["sides"].items():
        for set_name, st in sd["sets"].items():
            here = results["sides"][side]["sets"].get(set_name)
            if here is None:
                continue
            if here["frames"] != st["frames"]:
                raise SystemExit(f"{set_name}, {side} px: {st['frames']} frames, not {here['frames']}")
            for var, v in st["variants"].items():
                if var not in here["variants"]:
                    continue
                target = here["variants"][var]
                for k, f in v["files"].items():
                    if stale(k):
                        continue
                    if name(k) in target["files"] and not _same(target["files"][name(k)], f):
                        raise SystemExit(f"{name(k)}, {side} px, {set_name}: numbers differ between the files")
                    target["files"].setdefault(name(k), f)
                for k, d in v["pairs"].items():
                    if stale(k):
                        continue
                    old = target["pairs"].get(name(k))
                    if old is not None and not _same(old["all"], d["all"]):
                        raise SystemExit(f"{name(k)}, {side} px, {set_name}: F1 interval differs between the files")
                    if old is None:
                        target["pairs"][name(k)] = {x: d[x] for x in ("all", "P", "R") if x in d}
                    else:
                        old.update({x: d[x] for x in ("P", "R") if x in d and x not in old})


def render(results: dict[str, dict], set_name: str = "all frames", variant: str = "all groups",
           precise_pending: bool = False) -> str:
    start, end = f"<!-- {NAME}: start -->", f"<!-- {NAME}: end -->"
    table = {k: {s: cells(results[s], k, set_name, variant) for s, _ in SETS} for k, _, _ in ROWS}
    best: dict[tuple[str, str, int], float] = {}
    for s, _ in SETS:
        for side, idx in (("0", 2), ("24", 0), ("24", 1), ("24", 2)):
            vals = [table[k][s][side][idx] for k, _, _ in ROWS
                    if table[k][s] is not None and not (precise_pending and k in PENDING)]
            best[(s, side, idx)] = max(vals)

    def fmt(s: str, side: str, idx: int, v: float) -> str:
        text = f"{v:.3f}" if idx == 2 else f"{v:.1f}"
        return f"**{text}**" if round(v, 3 if idx == 2 else 1) == round(best[(s, side, idx)], 3 if idx == 2 else 1) \
            else text

    frames = {s: results[s]["sides"]["24"]["sets"][set_name]["frames"] for s, _ in SETS}
    how = {s: resampled_by(results[s]["sides"]["24"]["sets"][set_name].get("resampled", "frames")) for s, _ in SETS}
    lines = [start, "", "### Boxes against human labels", "",
             f"Mapillary Vistas: {frames['vistas']} images; IDD: {frames['idd']} images ({set_name}, {variant}). "
             "Precision and recall in percent. The best value of each column is in bold. Generated by "
             "`evaluation/score_table.py` from the stored results of `evaluation/score_runs.py`.", "",
             "| Method | Trained on | Vistas all sizes F1 | Vistas >= 24 px P / R / F1 | IDD all sizes F1 | "
             "IDD >= 24 px P / R / F1 |", "|---|---|---|---|---|---|"]
    for key, method, trained in ROWS:
        row = [method, trained]
        for s, _ in SETS:
            c = table[key][s]
            if c is None:
                row += ["not scored", "not scored"]
            elif precise_pending and key in PENDING:
                row += ["waiting for the refitted gate", "waiting for the refitted gate"]
            else:
                row += [fmt(s, "0", 2, c["0"][2]), " / ".join(fmt(s, "24", i, c["24"][i]) for i in range(3))]
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "Paired differences, labels of TraffCOCO (the configuration named) minus the method named, with "
              "95% bootstrap intervals (precision and recall in percentage points, from the same draws as F1):", "",
              "| Set | Resampled by | Labels | Against | Measure | >= 24 px | All sizes |",
              "|---|---|---|---|---|---|---|"]
    for s, title in SETS:
        for pair, ours, label in PAIRS:
            for key, measure, scale, digits in (("all", "F1", 1, 3), ("P", "precision", 100, 1),
                                                ("R", "recall", 100, 1)):
                vals = []
                for side in ("24", "0"):
                    p = results[s]["sides"][side]["sets"][set_name]["variants"][variant]["pairs"].get(pair)
                    d = None if p is None or key not in p else [scale * x for x in p[key]]
                    vals.append("not scored" if d is None else
                                f"{d[0]:+.{digits}f} [{d[1]:+.{digits}f}, {d[2]:+.{digits}f}]")
                if vals == ["not scored", "not scored"] and (key != "all" or ours == PRECISE):
                    continue
                lines.append(f"| {title} | {how[s]} | {ours} | {label} | {measure} | {vals[0]} | {vals[1]} |")
    for s, title in SETS:
        for other, st in results[s]["sides"]["24"]["sets"].items():
            if other == set_name:
                continue
            v = st["variants"][variant]
            pair = v["pairs"].get("labels:detector_alone", {}).get("all")
            if "labels" not in v["files"] or pair is None:
                continue
            lines += ["", f"{title}, {other} ({st['frames']} images), objects of at least 24 px: F1 of the labels of "
                      f"the trained-detector configuration {v['files']['labels']['F1']:.3f}, of the trained detector "
                      f"alone {v['files']['detector_alone']['F1']:.3f}, difference {pair[0]:+.3f} "
                      f"[{pair[1]:+.3f}, {pair[2]:+.3f}]."]
    return "\n".join(lines + ["", end]) + "\n"


def write_docs(section: str, path: Path) -> None:
    start, end = f"<!-- {NAME}: start -->", f"<!-- {NAME}: end -->"
    text = path.read_text(encoding="utf-8")
    if start in text and end in text:
        text = text[:text.index(start)] + section.rstrip("\n") + text[text.index(end) + len(end):]
    else:
        text = text.rstrip("\n") + "\n\n" + section
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vistas", required=True, type=Path)
    ap.add_argument("--idd", required=True, type=Path)
    ap.add_argument("--set", default="all frames")
    ap.add_argument("--variant", default="all groups")
    ap.add_argument("--precise-pending", action="store_true", help="high-precision rows without numbers")
    ap.add_argument("--pr-vistas", type=Path, help="a result of score_runs.py on the same files and draws that "
                    "holds precision and recall intervals (pairs with P and R); added to the pair table")
    ap.add_argument("--pr-idd", type=Path)
    ap.add_argument("--more-vistas", type=Path, action="append", default=[],
                    help="a further result of score_runs.py on the same Vistas frames and draws")
    ap.add_argument("--more-idd", type=Path, action="append", default=[])
    ap.add_argument("--rename", action="append", default=[], metavar="OLD=NEW",
                    help="name of a file in the further results -> name in the table")
    ap.add_argument("--docs", type=Path)
    a = ap.parse_args(argv)
    rename = dict(r.split("=", 1) for r in a.rename)
    results = {"vistas": json.loads(a.vistas.read_text()), "idd": json.loads(a.idd.read_text())}
    print(f"read from the stored results {a.vistas} and {a.idd}")
    for s, extra in (("vistas", a.pr_vistas), ("idd", a.pr_idd)):
        if extra:
            merge_pairs(results[s], json.loads(extra.read_text()))
            print(f"precision and recall intervals of {s} read from the stored result {extra}")
    for s, more in (("vistas", a.more_vistas), ("idd", a.more_idd)):
        if more:
            drop(results[s], set(rename.values()))
        for extra in more:
            merge_more(results[s], json.loads(extra.read_text()), rename)
            print(f"files and pairs of {s} read from the stored result {extra}")
    section = render(results, a.set, a.variant, a.precise_pending)
    print(section)
    if a.docs:
        write_docs(section, a.docs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
