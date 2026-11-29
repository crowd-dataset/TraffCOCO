"""
Convert a TraffCOCO COCO export (fine v2 class names as categories) to the
v3 box classes of ``traffic_ontology_v3.json``.

Each box gets its box class as the COCO category and keeps its fine class
as ``attributes.fine_type``; boxes of ground areas and line markings,
which the surface masks label, are dropped. Works on the full export and
on the gated one (run tools/quality_gate.py first, it reads fine classes).

usage:
  python tools/to_ontology_v3.py --instances outputs/COCO_FORMAT/annotations/instances_final.json
  (writes instances_final_v3.json next to it unless --out is given)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from annotation_pipeline.models.ontology.ontology_v3 import load_ontology_v3  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instances", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--ontology", type=Path, help="v3 ontology file (default: the one in the repo)")
    args = parser.parse_args()

    out = args.out or args.instances.with_name(f"{args.instances.stem}_v3.json")
    coco = json.loads(args.instances.read_text(encoding="utf-8"))
    converted, stats = load_ontology_v3(args.ontology).convert_coco(coco)
    out.write_text(json.dumps(converted, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{stats['boxes_out']} of {stats['boxes_in']} boxes -> {out} "
        f"({sum(stats['surface_dropped'].values())} surface-only dropped, "
        f"{sum(stats['unknown_dropped'].values())} unknown dropped)"
    )
    if stats["unknown_dropped"]:
        print(f"unknown class names: {stats['unknown_dropped']}")


if __name__ == "__main__":
    main()
