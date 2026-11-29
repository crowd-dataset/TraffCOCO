"""Convert a TraffCOCO COCO export to {frame: [{group, bbox, cls}]} using groups.pred_groups.

usage: coco2groups.py instances.json traffic_ontology_v2.json out.json
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from groups import pred_groups, primary_group  # noqa: E402

c = json.load(open(sys.argv[1]))
sup = {e["class_name"]: e.get("super_category") for e in json.load(open(sys.argv[2]))["classes"]}
cat = {x["id"]: x["name"].replace(" ", "_") for x in c["categories"]}
img = {x["id"]: os.path.splitext(x["file_name"])[0] for x in c["images"]}
out = {v: [] for v in img.values()}
for a in c["annotations"]:
    cls = cat[a["category_id"]]
    g = pred_groups(cls, sup.get(cls))
    if not g:
        continue
    g = primary_group(g)
    x, y, w, h = a["bbox"]
    out[img[a["image_id"]]].append(dict(group=g, cls=cls, bbox=[x, y, x + w, y + h]))
json.dump(out, open(sys.argv[3], "w"))
