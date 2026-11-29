"""
Map fine (v2) class names to the v3 box classes and convert COCO exports.

The pipeline names a box with a fine ontology class (``traffic_light_red``,
``jeepney``, ``speed_limit_sign``). The v3 ontology
(``traffic_ontology_v3.json``, built by ``tools/make_ontology_v3.py``)
groups those into 60 box classes with fixed ids. ``convert_coco`` turns an
export with fine categories into one with the box classes as categories,
keeps the fine class as the ``fine_type`` attribute and drops boxes of
ground areas and line markings, which the surface masks label.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

V3_PATH = Path(__file__).resolve().parent / "traffic_ontology_v3.json"


def _key(name: Any) -> str:
    return str(name or "").strip().lower().replace(" ", "_")


class OntologyV3:
    """Fine class -> box class lookup built from ``traffic_ontology_v3.json``."""

    def __init__(self, ontology: dict[str, Any]):
        self.box_classes: list[dict[str, Any]] = ontology["box_classes"]
        self.aliases: dict[str, str] = {_key(a): _key(k) for a, k in ontology.get("aliases", {}).items()}
        self.box_of: dict[str, str | None] = {
            _key(c["class_name"]): c.get("box_class") for c in ontology["classes"]
        }
        for box in self.box_classes:
            # A box class name is also accepted as a fine name of itself.
            self.box_of.setdefault(_key(box["name"]), box["name"])
        self.box_id = {b["name"]: b["id"] for b in self.box_classes}

    def fine_type(self, name: Any) -> str:
        """Canonical fine name (a removed duplicate becomes the kept name)."""
        key = _key(name)
        return self.aliases.get(key, key)

    def is_known(self, name: Any) -> bool:
        return self.fine_type(name) in self.box_of

    def box_class(self, name: Any) -> str | None:
        """Box class of a fine name; None for surface-only or unknown names."""
        return self.box_of.get(self.fine_type(name))

    def categories(self) -> list[dict[str, Any]]:
        return [
            {"id": b["id"], "name": b["name"], "supercategory": b["supercategory"]}
            for b in self.box_classes
        ]

    def convert_coco(self, coco: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return (v3 COCO dict, stats). The input is not changed.

        Stats: boxes in/out, surface-only boxes dropped, unknown class names
        dropped (with counts).
        """
        fine_by_cat = {c["id"]: _key(c["name"]) for c in coco.get("categories", [])}
        out = {k: copy.deepcopy(v) for k, v in coco.items() if k not in ("annotations", "categories")}
        info = dict(out.get("info") or {})
        info["ontology"] = "traffic_ontology_v3 box classes (fine class in attributes.fine_type)"
        out["info"] = info
        out["categories"] = self.categories()
        annotations = []
        surface, unknown = Counter(), Counter()
        for ann in coco.get("annotations", []):
            raw = fine_by_cat.get(ann.get("category_id"), "")
            fine = self.fine_type(raw)
            if not self.is_known(fine):
                unknown[raw] += 1
                continue
            box = self.box_class(fine)
            if box is None:
                surface[fine] += 1
                continue
            new = copy.deepcopy(ann)
            new["category_id"] = self.box_id[box]
            attributes = dict(new.get("attributes") or {})
            attributes["fine_type"] = fine
            new["attributes"] = attributes
            annotations.append(new)
        out["annotations"] = annotations
        stats = {
            "boxes_in": len(coco.get("annotations", [])),
            "boxes_out": len(annotations),
            "surface_dropped": dict(surface),
            "unknown_dropped": dict(unknown),
        }
        return out, stats


@lru_cache(maxsize=4)
def _load(path: str) -> OntologyV3:
    return OntologyV3(json.loads(Path(path).read_text(encoding="utf-8")))


def load_ontology_v3(path: Path | str | None = None) -> OntologyV3:
    return _load(str(path or V3_PATH))
