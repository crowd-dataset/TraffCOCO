# Vistas evaluation

Scores TraffCOCO exports against the human labels of the Mapillary Vistas v2.0 validation set.
The labels are coarser than the ontology, so both sides are mapped to about 25 shared groups
(car, traffic sign, person, traffic light, crosswalk, ...; `groups.py`).

| Script | What it does |
|---|---|
| `prepare.py VISTAS_ROOT OUT_DIR [N] [MAX_W]` | Samples validation images, resizes them to video-frame width (1920 px) and writes `gt.json`: per image, the boxes of every Vistas instance with its group and Vistas name. Crowd-like regions (vehicle groups, sign backs) become `ignore`. |
| `coco2groups.py instances.json traffic_ontology_v2.json out.json` | Turns a TraffCOCO COCO export (full or gated) into `{frame: [{group, cls, bbox}]}`. |
| `score_groups.py gt.json pred.json [MIN_SIDE] [groups]` | Precision, recall and F1 at IoU 0.5, overall and per group. Boxes under `MIN_SIDE` px on their short side are left out on both sides; a box at least half inside an `ignore` region is not counted as false. |
| `../score_sweep.py gt.json pred.json [--min-side 24] [--frames ids.txt] [--sweep]` | Scores a group file on a frame list; `--sweep` picks a baseline's best score threshold. |
| `../bootstrap_ci.py gt.json ours.json base.json@T ... [--min-side 24] [--frames ids.txt]` | Paired bootstrap over images: 95% intervals of each method's F1 and of its gap to the first. |
| `order_ablation.py REPO gt.json "RUN/outputs/conflict_check/*.json" traffic_ontology_v2.json` | Replays the stored two-order verification answers and judges the box's group under no verification, one order, agreement only and the pipeline's rule. |
| `fine_labels.py gt.json out.json pred.json ...` | Checks fine types against the finer Vistas names: pedestrian vs cyclist vs motorcyclist, vehicle vs pedestrian vs bicycle signal, arrow direction, direction / parking / temporary sign vs other sign fronts, billboard vs shop sign, truck vs trailer. |

The pipeline's high-precision gate (`tools/quality_gate.py`), the detector thresholds and the
signal-type thresholds were fitted on 200 of these images (the 2026-11-21 sample); results on the
other images are reported as unseen. `heldout_frames.txt` lists the 1,397 images of the full run
(1,540 labelled) that are not in that sample; pass it as `--frames`.
