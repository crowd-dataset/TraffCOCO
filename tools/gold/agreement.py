"""
Agreement measures of a gold file (plan handbook section 9).

  python tools/gold/agreement.py dataset/gold/gold_pilot_v1.json [--a a1 --b a2] [--by-kind]

1. Verdicts on pooled items both annotators judged (planted and added items
   left out): the share of identical verdicts, and Cohen's kappa for
   right-or-group against wrong (items either called unsure left out).
2. Added objects, on frames both annotators labelled: the share of one
   annotator's added boxes that the other also added (same kind, IoU 0.5 or
   more, matched one to one), in each direction and both together.
3. Planted items: the share judged wrong (the catch rate), per annotator and
   for the final verdicts.

Frames an annotator skipped (``skipped``, for example a frame showing a crash)
are left out of all three.

Prints one JSON object.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_pool import iou  # noqa: E402

ADD_IOU = 0.5


def cohen_kappa(pairs: list[tuple[int, int]]) -> float | None:
    """Kappa of two binary raters; None when undefined (no items, or both raters constant and equal)."""
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe >= 1 else (po - pe) / (1 - pe)


def _pooled(it: dict) -> bool:
    return not it.get("planted") and bool(it.get("proposed_by")) and not it.get("added_by")


def _skipped(gold: dict) -> set[str]:
    """Frames an annotator skipped (for example a frame showing a crash): left out of every measure."""
    return {f["frame"] for f in gold["frames"] if f.get("skipped")}


def verdict_agreement(items: list[dict], a: str, b: str) -> dict:
    both = [it for it in items if _pooled(it) and a in it.get("verdicts", {}) and b in it.get("verdicts", {})]
    same = sum(it["verdicts"][a] == it["verdicts"][b] for it in both)
    binary = []
    for it in both:
        va, vb = it["verdicts"][a], it["verdicts"][b]
        if "unsure" in (va, vb):
            continue
        binary.append((int(va in ("right", "group")), int(vb in ("right", "group"))))
    return {"items": len(both), "identical": same / len(both) if both else None,
            "kappa_items": len(binary), "kappa": cohen_kappa(binary)}


def _match(boxes_a: list[dict], boxes_b: list[dict], thr: float) -> int:
    """Greedy one-to-one matching by IoU within a kind; returns the number of pairs."""
    cand = sorted(((iou(x["box"], y["box"]), i, j) for i, x in enumerate(boxes_a) for j, y in enumerate(boxes_b)
                   if x["kind"] == y["kind"]), reverse=True)
    used_a, used_b, n = set(), set(), 0
    for v, i, j in cand:
        if v < thr:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            n += 1
    return n


def added_agreement(gold: dict, a: str, b: str, thr: float = ADD_IOU) -> dict:
    frames = {f["frame"] for f in gold["frames"]
              if {a, b} <= set(f.get("annotators") or []) and not f.get("skipped")}
    added: dict[str, dict[str, list]] = {a: defaultdict(list), b: defaultdict(list)}
    for it in gold["items"]:
        who = it.get("added_by")
        if who in added and it["frame"] in frames:
            added[who][it["frame"]].append({"kind": it.get("kind"), "box": it.get("bbox_final") or it["bbox"]})
    na = sum(len(v) for v in added[a].values())
    nb = sum(len(v) for v in added[b].values())
    pairs = sum(_match(added[a][f], added[b][f], thr) for f in frames)
    return {"frames": len(frames), f"added_{a}": na, f"added_{b}": nb, "matched": pairs,
            f"share_of_{a}_also_by_{b}": pairs / na if na else None,
            f"share_of_{b}_also_by_{a}": pairs / nb if nb else None,
            "both": 2 * pairs / (na + nb) if na + nb else None}


def catch_rate(items: list[dict]) -> dict:
    planted = [it for it in items if it.get("planted")]
    per: dict[str, list[int]] = defaultdict(list)
    for it in planted:
        for who, v in it.get("verdicts", {}).items():
            per[who].append(int(v == "wrong"))
        if it.get("final"):
            per["final"].append(int(it["final"] == "wrong"))
    out = {"planted": len(planted)}
    for who, xs in sorted(per.items()):
        out[who] = {"judged": len(xs), "caught": sum(xs), "rate": sum(xs) / len(xs)}
    return out


def report(gold: dict, a: str | None = None, b: str | None = None, by_kind: bool = False) -> dict:
    names = sorted({w for it in gold["items"] for w in it.get("verdicts", {})}
                   | {w for f in gold["frames"] for w in f.get("annotators") or []})
    pairs = [(a, b)] if a and b else list(itertools.combinations(names, 2))
    skipped = _skipped(gold)
    gold = dict(gold, items=[it for it in gold["items"] if it["frame"] not in skipped])
    out = {"annotators": names, "frames_skipped": len(skipped), "catch_rate": catch_rate(gold["items"]), "pairs": {}}
    for x, y in pairs:
        r = {"verdicts": verdict_agreement(gold["items"], x, y), "added": added_agreement(gold, x, y)}
        if by_kind:
            kinds = sorted({it["proposed_kind"] for it in gold["items"] if _pooled(it)})
            r["verdicts_by_kind"] = {
                k: verdict_agreement([it for it in gold["items"] if it["proposed_kind"] == k], x, y) for k in kinds
            }
        out["pairs"][f"{x}-{y}"] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gold", type=Path)
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--by-kind", action="store_true")
    args = ap.parse_args()
    print(json.dumps(report(json.loads(args.gold.read_text()), args.a, args.b, args.by_kind), indent=1))


if __name__ == "__main__":
    main()
