"""
Print facts about the ontology and about sets of sampled frames.

Ontology: how many fine classes are global or tied to places, how many
name a traffic standard, and how many each scoring group can receive.
Frame sets: frames per country, continent and time of day, source videos,
and the videos two sets share. No result is stored; everything is counted
from the files.

usage: python evaluation/dataset_facts.py [--ontology FILE] [NAME=manifest.csv ...]
(manifest.csv is what the frame sampler writes next to its frames)
"""

import argparse
import csv
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "vistas"))
from groups import pred_groups  # noqa: E402

ONTOLOGY = ROOT / "annotation_pipeline" / "models" / "ontology" / "traffic_ontology_v2.json"


def ontology_facts(classes):
    """Counts over the fine classes of an ontology file."""
    facts = Counter()
    groups = Counter()
    for c in classes:
        facts["fine classes"] += 1
        # "Global" may carry a remark in brackets or a list of places after it.
        is_global = "global" in [p.split("(")[0].strip().lower() for p in c["country"].split(",")]
        facts["valid worldwide" if is_global else "tied to countries or regions"] += 1
        standard = c.get("traffic_standard")
        if standard and standard.lower() != "global":
            facts["name a traffic standard"] += 1
        if c.get("common_confusions"):
            facts["list confusable classes"] += 1
        scored = pred_groups(c["class_name"], c["super_category"])
        facts["fall in a scoring group" if scored else "fall in no scoring group"] += 1
        groups.update(scored or [])
    return facts, groups


def frame_facts(rows):
    """Counts over the rows of a frame manifest."""
    return {
        "frames": len(rows),
        "videos": len({r["video"] for r in rows}),
        "country": Counter(r["country"] for r in rows),
        "continent": Counter(r["continent"] for r in rows),
        "time_of_day": Counter(r["time_of_day"] for r in rows),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ontology", type=Path, default=ONTOLOGY)
    ap.add_argument("sets", nargs="*", metavar="NAME=manifest.csv")
    a = ap.parse_args()
    facts, groups = ontology_facts(json.loads(a.ontology.read_text(encoding="utf-8"))["classes"])
    for k, n in facts.items():
        print(f"ontology: {k}: {n}")
    print("ontology: fine classes per scoring group: " + ", ".join(f"{g} {n}" for g, n in groups.most_common()))
    videos = {}
    for s in a.sets:
        name, path = s.split("=", 1)
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        videos[name] = {r["video"] for r in rows}
        for k, v in frame_facts(rows).items():
            if isinstance(v, Counter):
                print(f"{name}: {k} ({len(v)}): " + ", ".join(f"{x} {n}" for x, n in sorted(v.items())))
            else:
                print(f"{name}: {k}: {v}")
    for x, y in combinations(videos, 2):
        print(f"videos in both {x} and {y}: {len(videos[x] & videos[y])}")


if __name__ == "__main__":
    main()
