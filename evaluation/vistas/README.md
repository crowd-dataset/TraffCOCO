# Vistas evaluation

Scores TraffCOCO exports against the human labels of the Mapillary Vistas v2.0 validation set.
The labels are coarser than the ontology, so both sides are mapped to about 25 shared groups
(car, traffic sign, person, traffic light, crosswalk, ...; `groups.py`).

| Script | What it does |
|---|---|
| `prepare.py VISTAS_ROOT OUT_DIR [N] [MAX_W]` | Samples validation images, resizes them to video-frame width (1920 px) and writes `gt.json`: per image, the boxes of every Vistas instance with its group and Vistas name. Crowd-like regions (vehicle groups, sign backs) become `ignore`. |
| `coco2groups.py instances.json traffic_ontology_v2.json out.json` | Turns a TraffCOCO COCO export (full or gated) into `{frame: [{group, cls, bbox}]}`. |
| `score_groups.py gt.json pred.json [MIN_SIDE] [groups]` | Precision, recall and F1 at IoU 0.5, overall and per group. Boxes under `MIN_SIDE` px on their short side are left out on both sides; a box at least half inside an `ignore` region is not counted as false. |
| `fine_labels.py gt.json out.json pred.json ...` | Checks fine types against the finer Vistas names: pedestrian vs cyclist vs motorcyclist, vehicle vs pedestrian vs bicycle signal, arrow direction, direction / parking / temporary sign vs other sign fronts, billboard vs shop sign, truck vs trailer. |

The pipeline's high-precision gate (`tools/quality_gate.py`) was fitted on 200 of these images
(the 2026-11-21 sample); results on the other images are reported as unseen.
