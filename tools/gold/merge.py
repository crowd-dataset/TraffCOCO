"""
Merge the answers of the annotation page into a gold file (the format of make_pool.py, read by to_gt.py and
agreement.py), and report the time taken, the catch rate of the planted boxes and the disagreements.

  python tools/gold/merge.py --pool dataset/gold/gold_pilot_v2.json --pack dataset/gold/pilot_pack \
      [--answers A1.json A2.json] --out dataset/gold/gold_pilot_v2_merged.json [--report report.json]

Without ``--answers`` every ``<annotator>.json`` in ``PACK/answers/`` is read. The pack must have been made from this
pool (checked by the pool's checksum).

* Only frames an annotator marked done count for that annotator; ``annotators`` of a frame lists them, ``skipped``
  holds who skipped it as disturbing. Frames nobody finished or skipped are left out of the gold file, so a partly
  done pilot is scored only on finished frames.
* Items the pack did not ask (shorter side under the guideline's minimum) stay without a verdict (``asked: false``).
* One annotator: ``final``, ``kind``, ``attributes`` and ``bbox_final`` are theirs. Several: ``verdicts`` holds each
  one; ``final`` is set where all verdicts agree and left empty otherwise (for adjudication); ``kind`` and each
  attribute are kept where they agree; a fixed box is the mean of the annotators' boxes. Every difference is listed
  in the report. Each annotator's own answer is kept in ``by_annotator``.
* A box on the back of a sign becomes verdict unsure, kind traffic sign, ``attributes.back: true``.
* Added objects become items with ``proposed_by: []`` and ``added_by``; ignore regions go to ``ignore``.

Time: seconds per frame and per item as the page counted them (idle gaps over 60 s left out). The budgets are the
mean minutes per frame of each annotator times 2,000 and 3,000 frames, for one annotator per frame and for two.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from agreement import catch_rate, report as agreement_report  # noqa: E402
from make_pool import iou  # noqa: E402

BUDGETS = (2000, 3000)
KEEP = ("right", "group")


def load_answers(paths: list[Path]) -> dict[str, dict]:
    out = {}
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        who = data.get("annotator") or p.stem
        if who in out:
            raise SystemExit(f"two answer files for annotator {who}")
        out[who] = data
    return out


def clean_attrs(attrs: dict | None) -> dict:
    out = {}
    for k, v in (attrs or {}).items():
        if v in ("", None):
            continue
        if k == "has_text" and isinstance(v, str):
            v = v == "true"
        out[k] = v
    return out


def own_answer(item: dict, a: dict) -> dict:
    """One annotator's answer on a pooled item, in the gold file's terms."""
    verdict = a.get("verdict")
    attrs = clean_attrs(a.get("attributes"))
    kind = a.get("kind")
    if a.get("back"):
        verdict, kind = "unsure", "traffic sign"
        attrs = {"back": True}
    elif verdict in KEEP:
        kind = kind or item["proposed_kind"]
    elif verdict == "unsure":
        kind = kind or item["proposed_kind"]
        attrs = {}
    elif verdict == "wrong" and not kind:
        attrs = {}
    return {"verdict": verdict, "kind": kind, "attributes": attrs, "bbox_final": a.get("bbox_final"),
            "note": a.get("note") or None}


def mean_box(boxes: list[list[float]]) -> list[float]:
    return [round(sum(b[j] for b in boxes) / len(boxes), 1) for j in range(4)]


def combine(item: dict, own: dict[str, dict], disagreements: list) -> None:
    item["verdicts"] = {w: o["verdict"] for w, o in own.items()}
    item["by_annotator"] = own
    names = sorted(own)
    verdicts = {o["verdict"] for o in own.values()}
    kinds = {o["kind"] for o in own.values()}
    item["final"] = verdicts.pop() if len(verdicts) == 1 else None
    item["kind"] = next(iter(kinds)) if len(kinds) == 1 else None
    attrs, diff = {}, {}
    for key in sorted({k for o in own.values() for k in o["attributes"]}):
        values = {json.dumps(o["attributes"].get(key)) for o in own.values()}
        if len(values) == 1:
            attrs[key] = own[names[0]]["attributes"][key]
        else:
            diff[key] = {w: own[w]["attributes"].get(key) for w in names}
    item["attributes"] = attrs
    fixed = [o["bbox_final"] for o in own.values() if o["bbox_final"]]
    boxes = [o["bbox_final"] or item["bbox"] for o in own.values()]
    item["bbox_final"] = mean_box(boxes) if fixed else None
    notes = [f"{w}: {own[w]['note']}" for w in names if own[w]["note"]]
    if notes:
        item["note"] = " | ".join(notes) if len(own) > 1 else own[names[0]]["note"]
    if len(own) > 1:
        row = {"item": item["id"], "frame": item["frame"], "proposed": f"{item['proposed_kind']}: "
               f"{item['proposed_class']}"}
        if item["final"] is None:
            row["verdicts"] = item["verdicts"]
        if item["kind"] is None and len(kinds) > 1:
            row["kinds"] = {w: own[w]["kind"] for w in names}
        if diff:
            row["attributes"] = diff
        if fixed and min(iou(x, y) for x in boxes for y in boxes) < 0.5:
            row["boxes"] = {w: own[w]["bbox_final"] or item["bbox"] for w in names}
        if len(row) > 3:
            disagreements.append(row)


def merge(pool: dict, pack: dict, answers: dict[str, dict]) -> tuple[dict, dict]:
    gold = copy.deepcopy(pool)
    asked = {it["id"] for it in pack["items"]}
    in_pack = {f["frame"] for f in pack["frames"]}
    done = {w: {f for f, s in (a.get("frames") or {}).items() if s.get("done") and f in in_pack}
            for w, a in answers.items()}
    skipped = {w: {f for f, s in (a.get("frames") or {}).items() if s.get("skipped") and f in in_pack}
               for w, a in answers.items()}
    frames = []
    for f in gold["frames"]:
        name = f["frame"]
        f["annotators"] = sorted(w for w in answers if name in done[w])
        f["skipped"] = {w: "disturbing" for w in answers if name in skipped[w]}
        f["seconds"] = {w: round((answers[w].get("timing") or {}).get("frames", {}).get(name, 0.0), 1)
                        for w in f["annotators"]}
        if f["annotators"] or f["skipped"]:
            frames.append(f)
    kept = {f["frame"] for f in frames}
    gold["frames"] = frames
    disagreements: list = []
    items = []
    for it in gold["items"]:
        if it["frame"] not in kept:
            continue
        if it["id"] not in asked:
            it["asked"] = False
            items.append(it)
            continue
        own = {}
        for w, a in answers.items():
            if it["frame"] in done[w] and (a.get("items") or {}).get(str(it["id"]), {}).get("verdict"):
                own[w] = own_answer(it, a["items"][str(it["id"])])
                own[w]["seconds"] = round((a.get("timing") or {}).get("items", {}).get(str(it["id"]), 0.0), 1)
        if own:
            combine(it, own, disagreements)
        items.append(it)
    next_id = max([it["id"] for it in pool["items"]] + [0]) + 1
    gold["ignore"] = list(gold.get("ignore") or [])
    for w in sorted(answers):
        a = answers[w]
        for x in a.get("added") or []:
            if x["frame"] not in done[w]:
                continue
            items.append({"id": next_id, "frame": x["frame"], "bbox": [float(v) for v in x["bbox"]],
                          "proposed_kind": None, "proposed_class": None, "proposed_by": [], "planted": False,
                          "verdicts": {w: "right"}, "final": "right", "kind": x["kind"],
                          "attributes": clean_attrs(x.get("attributes")), "bbox_final": None, "added_by": w,
                          "note": x.get("note")})
            next_id += 1
        for x in a.get("ignore") or []:
            if x["frame"] in done[w]:
                gold["ignore"].append({"frame": x["frame"], "bbox": [float(v) for v in x["bbox"]],
                                       "kind": x.get("kind"), "why": x.get("why"), "by": w})
    gold["items"] = items
    gold["info"]["annotation"] = {"pack": pack.get("name"), "annotators": sorted(answers),
                                  "merged": str(dt.date.today()), "min_side": pack.get("min_side"),
                                  "frames_finished": len(frames)}
    return gold, {"disagreements": disagreements}


def time_report(gold: dict, answers: dict[str, dict]) -> dict:
    out = {}
    for w, a in sorted(answers.items()):
        secs = [f["seconds"][w] for f in gold["frames"] if w in f.get("seconds", {})]
        item_secs = [it["by_annotator"][w]["seconds"] for it in gold["items"] if w in (it.get("by_annotator") or {})]
        mins = [s / 60 for s in secs]
        r = {"frames_done": len(secs), "frames_skipped": sum(w in f.get("skipped", {}) for f in gold["frames"]),
             "boxes_judged": len(item_secs),
             "boxes_added": sum(it.get("added_by") == w for it in gold["items"]),
             "minutes_per_frame_mean": round(statistics.mean(mins), 2) if mins else None,
             "minutes_per_frame_median": round(statistics.median(mins), 2) if mins else None,
             "seconds_per_box_median": round(statistics.median(item_secs), 1) if item_secs else None}
        planted = [it for it in gold["items"] if it.get("planted") and w in it.get("verdicts", {})]
        r["planted_judged"] = len(planted)
        r["planted_caught"] = sum(it["verdicts"][w] == "wrong" for it in planted)
        if mins:
            m = statistics.mean(mins)
            r["budget_hours"] = {f"{n} frames, one annotator": round(m * n / 60, 1) for n in BUDGETS}
            r["budget_hours"].update({f"{n} frames, two annotators": round(2 * m * n / 60, 1) for n in BUDGETS})
        out[w] = r
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", required=True, type=Path)
    ap.add_argument("--pack", required=True, type=Path)
    ap.add_argument("--answers", nargs="*", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--report", type=Path)
    a = ap.parse_args(argv)
    pack = json.loads((a.pack / "pack.json").read_text())
    if pack["pool"]["sha1"] != hashlib.sha1(a.pool.read_bytes()).hexdigest():
        raise SystemExit("the pack was not made from this pool (checksums differ)")
    paths = a.answers if a.answers else sorted(p for p in (a.pack / "answers").glob("*.json")
                                               if not p.name.endswith(".prev.json"))
    if not paths:
        raise SystemExit("no answer files")
    answers = load_answers(paths)
    gold, extra = merge(json.loads(a.pool.read_text()), pack, answers)
    a.out.write_text(json.dumps(gold, indent=1, ensure_ascii=False))
    rep = {"annotators": time_report(gold, answers), "catch_rate": catch_rate(gold["items"]),
           "agreement": agreement_report(gold) if len(answers) > 1 else None,
           "disagreements": extra["disagreements"]}
    if a.report:
        a.report.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(f"gold file: {a.out} ({len(gold['frames'])} frames finished or skipped)")
    for w, r in rep["annotators"].items():
        print(f"{w}: {r['frames_done']} frames done, {r['frames_skipped']} skipped, {r['boxes_judged']} boxes judged, "
              f"{r['boxes_added']} added; minutes per frame mean {r['minutes_per_frame_mean']}, median "
              f"{r['minutes_per_frame_median']}; seconds per box median {r['seconds_per_box_median']}; planted boxes "
              f"caught {r['planted_caught']} of {r['planted_judged']}")
        for k, v in (r.get("budget_hours") or {}).items():
            print(f"   budget, {k}: {v} hours")
    print(f"disagreements: {len(rep['disagreements'])}")
    for row in rep["disagreements"][:50]:
        print("  ", json.dumps(row, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
