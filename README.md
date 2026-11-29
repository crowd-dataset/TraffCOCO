# TraffCOCO

**A worldwide, multilingual traffic-scene dataset built from dashcam video in 238 countries.**

TraffCOCO labels everything on and beside the road in frames from the
[CROWD](https://github.com/crowd-dataset/crowd) dashcam dataset:
- **Road users and vehicles:** cars, buses, auto rickshaws, cyclists, pedestrians and others.
- **The road surface and its structure:** road, sidewalk, curb, bike lane, crossings, lane markings and terrain.
- **Traffic control:** each traffic light's state, and each sign's text with its language and English meaning, in any script.

Every annotation is COCO-compatible.

CROWD has 84,038 videos from 10,735 localities in 238 countries. Sampling one frame every 20 seconds gives roughly 15 to 18 million frames.

**The plan has two parts:**
1. Label 2 to 3 million of these frames with a slow, high-quality *teacher* pipeline built from open foundation models.
2. Check that teacher against human labels, distil it into a fast *student* model, and use the student to annotate the full set.

> All figures are clickable: each one opens an interactive version (zoom, hover for labels).

[![examples](figures/examples.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/TraffCOCO/blob/main/figures/examples.html)

*Left: original CROWD frames from Japan, India and the Netherlands, by day and at night. Right: the teacher pipeline's output.*
- **Boxes and instance masks** are the objects.
- **Tinted regions** are the road surface classes.
- **Sign labels** show the sign's meaning. The Toyokawa sign 次の信号 左折 is exported with `text`, `language: Japanese` and `meaning: next signal: turn left`.

These are raw pilot outputs, not curated results; their known errors are listed under [Current status](#current-status).

## Why TraffCOCO

Existing driving datasets do one of two things:
- they cover one or a few countries in detail (Cityscapes, KITTI, BDD100K, nuScenes);
- they cover many countries with a fixed label set and no sign text (Mapillary Vistas).

Three things are missing at scale:

1. **Geographic and cultural breadth.**
   - Road layouts, vehicles (auto rickshaws, jeepneys, kei trucks), markings and signs differ strongly between regions.
   - CROWD covers 238 countries, day and night, in naturalistic driving by many different drivers and cameras.
2. **Fine-grained traffic semantics.**
   - Downstream questions need more than "car / person / sign": what a sign says, what state a light is in, whether there is a bike lane or a sidewalk.
   - TraffCOCO uses a traffic ontology with country-specific sign and vehicle classes, plus per-pixel surface classes. Boxes are exported in 60 box classes (v3), and each box keeps its fine class (one of about 380, such as `speed_limit_sign`, `traffic_light_red` or `matatu`) as an attribute; see [Ontology v3](#ontology-v3).
3. **Text in the scene, in any language.**
   - Guide and warning signs are often written, not drawn.
   - TraffCOCO keeps the text in its original script, names the language, and gives an English meaning, so a sign keeps what it says in any language. So far this has been tested on Japanese.

## Research plan

| Phase | What | Output |
|---|---|---|
| 1. Teacher labelling | Run the pipeline below on 2–3 M frames, stratified by continent, country, day/night and vehicle type. | Objects, instance masks, surface masks, light states, sign text |
| 2. Quality assurance | Hand-label a gold set stratified the same way, measure the teacher's per-class precision and recall, calibrate its scores, and filter by agreement between models. | Measured label quality per class and per region |
| 3. Student distillation | Train detectors and segmenters (YOLO26 n to x, `training/`) on the teacher labels. Use active learning to send the student's least certain and most novel frames back for teacher or human relabelling. | Fast models that label a frame in milliseconds |
| 4. Full-scale annotation | Label the remaining ~15 M frames with the best student, with the same quality checks on a held-out sample. | TraffCOCO, ~17 M frames |
| 5. Benchmarks and release | Define tasks and baselines (below), release labels, code and models. | Dataset, leaderboard splits, baselines |

**Planned benchmark tasks:**
- **Object detection and instance segmentation** over the long-tailed ontology.
- **Surface segmentation** of road, sidewalk, curb, bike lane, crossings and markings.
- **Traffic-light state** recognition.
- **Sign reading:** OCR plus meaning, scored per script and language.
- **Cross-region generalisation:** train on some continents and test on others, to measure the geographic bias of current models.

**Leakage control:** train, validation and test splits are assigned per *video*, by hashing the video ID (80 / 10 / 10). Frames from one drive, which look nearly the same, never end up on both sides of a split.

## Pipeline

The teacher is a chain of open models, run per frame from `main.py`:

```mermaid
flowchart LR
    F[CROWD frame<br/>every 20 s] --> S[Scene understanding<br/>VLM lists every object,<br/>light state, sign text,<br/>language and meaning]
    S --> O[Ontology reasoning<br/>BGE + FAISS over<br/>fine ontology classes]
    O --> G[Grounding<br/>LocateAnything-3B<br/>boxes per class]
    G --> A[Annotation<br/>ID reconciliation,<br/>geometry checks,<br/>de-duplication]
    A --> D[Detector proposals<br/>YOLO11x + panoptic<br/>Mask2Former, fusion,<br/>conflict check]
    D --> M[SAM 2.1<br/>instance masks]
    F --> R[Surface segmentation<br/>Mask2Former,<br/>Mapillary Vistas]
    M --> E[Export<br/>COCO, COCO-Stuff,<br/>YOLO]
    R --> E
    E --> T[Student training<br/>YOLO26]
```

| Stage | Model | What it does |
|---|---|---|
| Frame sampling | – | Downloads CROWD videos and takes frames every `interval_seconds` (20), filtered by place, time of day, vehicle and video ID. |
| Scene understanding | Gemma 3 12B (default), Gemma 4, Qwen3-VL-8B or SmolVLM2 | Lists every traffic-relevant object with a description, light state and, for signs, the exact text in its original script, its language and English meaning. The prompt is chosen in the config. An answer that repeats itself or is cut off by the token limit loses its repeats and gets one short follow-up question for the vehicles and road users in the frame; the follow-ups of a batch are asked in one call. With `scene_understanding_backend: "vllm"` the frames go to a [vLLM](https://github.com/vllm-project/vllm) server running Qwen3-VL-8B, all at once, each as its own request; this is several times faster than the 4-bit Hugging Face backend. `scene_compact.txt` asks for one compact JSON object per line (35-38% fewer answer tokens), and an answer with one broken object keeps all its other lines. |
| Ontology reasoning | `BAAI/bge-base-en-v1.5` + FAISS | Maps each object to one of the fine ontology classes (416 in `annotation_pipeline/models/ontology/traffic_ontology_v2.json`, 369 in v3) and the prompt used for grounding. A sign whose words the chosen class cannot represent becomes `guide_information_sign`, and the replaced class is kept for review. |
| Grounding | `nvidia/LocateAnything-3B` | Finds boxes for each class prompt. Names with leaked coordinate tokens (`traffic<799>`) are dropped, and fused names (`carUV` from "car" and "SUV") are matched back to the prompt name they start with. |
| Annotation | – | Links boxes to scene objects and removes slivers (under 6 px or 64 px²), implausible sizes and duplicates of the same object, keeping distant small objects such as traffic lights. Lane lines and hatched areas are taken from the surface masks instead of boxes; compact painted symbols (arrows, crossings, stop lines) stay objects. |
| Detector proposals | YOLO11x (COCO) and `facebook/mask2former-swin-large-mapillary-vistas-panoptic` | Boxes from two street-scene detectors: YOLO11x for cars, people, vehicle traffic lights and motorcycles; the Vistas panoptic model (run at up to 1920 px, not its 384 px default) for traffic signs, trucks, buses, billboards, riders, crosswalks and manholes. Each grounding box of these groups that a detector box matches (IoU 0.5) keeps its finer label and takes the detector's box; detector boxes no grounding box matched are added with a general class, and grounding boxes of these groups that no detector confirms are dropped. Person boxes lying inside a billboard (printed people) are dropped, and so are traffic-sign, shop-sign and billboard boxes that sit in a frame corner (top or bottom 20%, reaching the outer 5% at the side, at least 3% of the frame tall), where videos carry channel logos, watermarks and titles. Proposals are cached in `outputs/detector_proposals/`; `detector_proposals.enabled` in the config turns the stage off. |
| Conflict check | Scene VLM | When two labels claim one box (merged duplicates, or a box of another class nested in it), the VLM sees a crop with the box drawn in red and picks the label; the box is kept, relabelled or dropped as a duplicate. Every other vehicle and road-user box is asked its class among the common ones (car, SUV, van, pickup, truck, bus, motorcycle, bicycle, pedestrian; for people also cyclist and motorcyclist), "two or more separate objects" and "not a vehicle or person"; boxes of a description that was grounded to more than one box also get every vehicle and road-user label in the frame. Every cyclist or motorcyclist box is also asked its rider type, and a rider then takes the class of the motorcycle or bicycle under it; a pedestrian box standing on a detected bicycle or motorcycle (at least 15% of the person on the vehicle, 30% of the vehicle under the person, the vehicle starting below the person's upper third) becomes its rider. An answer that would change a box is asked again with the options reversed and used only if both agree (small VLMs favour options by position); vehicle and person boxes are always asked in both orders, a rare subtype such as "kei car" picked in one order only gives way to the common class picked in the other, and they are dropped only when both orders reject them. A relabel is also skipped when the chosen label belongs to a neighbour lying inside the box. Sign, road-marking, roadside and temporary-object boxes are verified one by one against their own label, the classes the ontology lists as confusable with it, "several objects" and "none of these"; sign boxes are also offered shop sign, billboard, the general traffic-sign class (`unreadable_traffic_sign`, named as any other or unreadable sign) and "not a sign" (dropped), on a crop at least 200 frame pixels across; streetlight boxes are also offered "a pole without a lamp" (dropped). Every vehicle traffic-light box is asked which lamp is lit (red, yellow, green, or none visible, which gives the stateless traffic-light class), since the scene model's state was shared by every box of a described light. About 1.2 s per question. A detector box keeps its detector group (the VLM may only pick a finer class of the same group, such as taxi for a car or a light's state), and it is not dropped on a "not seen" answer when the detector was at least 0.7 sure. |
| Signal type | ResNet-18 trained on Mapillary Vistas training signal heads | Decides who each signal head is for: vehicles, pedestrians or cyclists. The VLM cannot tell at this size (median 26 px) and called most pedestrian heads vehicle lights. When the classifier is sure of another type (p >= 0.7; 0.9 for bicycle) the box moves to it and keeps the lamp the VLM read (`traffic_light_red` on a pedestrian head becomes `traffic_light_pedestrian_red`). Trained with `tools/train_signal_type.py`; the checkpoint `annotation_pipeline/models/signal_type/signal_type.pt` is not in git, and without it the step is skipped. |
| Instance masks | SAM 2.1 Hiera Large | One mask per final box. Cones, posts and bollards are checked against their mask: boxes wider than tall are dropped, and a "cone" that does not narrow becomes `flexible_post`. Of two boxes in the same ontology group whose masks share at least 60% of the smaller mask, the smaller is dropped as a duplicate or fragment. |
| Surface segmentation | `facebook/mask2former-swin-large-mapillary-vistas-semantic` | Per-pixel labels for 26 road and roadside classes: road, sidewalk, curb, bike lane, crossings, lane markings, terrain, vegetation, barriers, bridges and more. Also checks boxes: line markings come from these masks, and a guardrail or barrier whose SAM mask lies mostly on road, sidewalk or curb is dropped. Road, sidewalk and curb boxes are dropped (these areas come from the masks), and roadside boxes need support in the masks: a bollard box is dropped when half of it is Wall or Fence or 90% is Road, a guardrail box when under 10% is Guard Rail, Barrier or Fence, a median box when under 8% is Barrier or Curb; a flexible-post box reaching the top 30% of the frame or wider than 15% of it is a pole, not a post. |
| Road perception (optional) | YOLOPv2 | Drivable area and lane lines. |
| Export | – | COCO instances, COCO-Stuff surfaces and YOLO labels from one source of truth, split by video. |
| Student | YOLO26 | Training and inference in `training/`. |

### Output format

Per run, under `outputs/`:

```text
outputs/
├── COCO_FORMAT/
│   ├── images/{train,val,test}/
│   └── annotations/
│       ├── instances_{train,val,test,final}.json   objects + instance masks (fine classes)
│       ├── instances_{train,val,test,final}_v3.json  the same boxes in the 60 v3 box classes
│       └── surfaces_final.json                     road surface masks (COCO-Stuff style)
├── YOLO_FORMAT/                                     images, labels, data.yaml
├── FINAL/visualizations/<frame>_FINAL.png           combined view as in the figure
├── surface_segmentation/masks/<frame>_surface.png   uint8 label map + classes.json
├── scene_cache/{raw,parsed}/                        VLM answers per frame
├── pipeline_cache/                                  per-object scene, ontology and grounding record
└── dropped/                                         boxes removed by post-processing, for review
```

An object annotation carries the usual COCO fields plus its provenance. Signs with readable text also carry their text:

```json
{
  "category_id": 7,
  "bbox": [0, 70, 200, 114],
  "area": 22029,
  "segmentation": {"size": [720, 1280], "counts": [...]},
  "object_id": 2,
  "scene_confidence": 1.0,
  "ontology_score": 0.67,
  "sam_score": 0.98,
  "attributes": {"text": "次の信号 左折", "language": "Japanese", "meaning": "next signal: turn left"},
  "alternative_labels": ["parking_sign"]
}
```

In the `_v3` files the category is the v3 box class and `attributes.fine_type` holds the fine class (here `direction_sign` and `guide_information_sign`). Each image of a CROWD frame (`<video_id>_<second>.png`) also has a `location` read from `mapping.csv`: `video_id`, `second`, `city`, `state`, `country`, `iso3`, `continent` and `time_of_day` (the second picks the city when a video passes through several); frames of other datasets have none.

### Ontology v3

The v2 ontology (`traffic_ontology_v2.json`) has 416 fine classes. On 1,160 Mapillary Vistas and 200 CROWD frames, 204 of them were never predicted and 130 had fewer than 10 boxes. 47 were the same object under another name or with its text in another language (`guardrail` and `guard_rail`, `bakkie` and `pickup_truck`, `stop_sign_cn` and `stop_sign`, `traffic_light_bus` and `bus_signal`, ...), signal classes mixed the device with its light state (`traffic_light_3_phase` next to `traffic_light_red`), several vehicle classes were one vehicle under local names (`matatu`, `danfo`, `dala_dala`), and some were ground areas the surface masks already label. `traffic_ontology_v3.json` keeps the fine classes and adds a level above them:

- **60 box classes** with fixed COCO ids: people (4), vehicles (13: car, van, pickup truck, minibus, bus, truck, emergency vehicle, motorcycle, bicycle, three-wheeler, pedal rickshaw, tram, cart), signs by function (12: stop, yield, speed limit, prohibitory, mandatory, priority, warning, information, direction, variable message, temporary, unreadable), signals (7: vehicle light, pedestrian, bicycle, public transport, railway, beacon, countdown), compact markings (6), roadside objects (15), temporary objects (2) and animals.
- **369 fine classes**: v2 minus the 47 duplicates, whose names, synonyms and keywords move to the kept class (and into its search text, so the search still finds it). Two kept classes that now cover several countries got a general name: `minibus` (matatu, danfo, dala dala, angkot, ...) and `bus_lane_sign`. Only classes that look the same are merged; signs that look different keep their own class even when they mean the same (Japan's triangular `stop_sign_jp`, the Korean and Japanese road-closed signs). The country is not lost: it is on the image (below). Each names its box class; the 24 ground areas, line markings and road structures (road, sidewalk, curb, lane lines, hatched areas, bridge, tunnel, ...) have none and come only from the surface masks.

The pipeline still reasons with the fine classes, and the export writes both label sets. The mapping lives in `tools/make_ontology_v3.py`, which writes the JSON (`--check` tests that the file is up to date); `tools/to_ontology_v3.py --instances <export>` converts an existing export, the full or the gated one. To let the ontology search use the v3 fine list (without the duplicates), set `ontology_reasoning.ontology_file` to `traffic_ontology_v3.json`; its search index is cached under its own name.

## Current status

**Pilot stage.** The full chain runs end to end on an NVIDIA DGX Spark (GB10). On the six frames in the figure, a box-by-box check by eye found 60 of 69 decidable boxes correct (87%; 17 more boxes were too small or blurred to judge, 86 in all). An earlier run without the mask and VLM conflict checks scored 56 of 74 (76%).

| Frame | Boxes | Correct | Wrong | Undecidable |
|---|---|---|---|---|
| Tokyo, Japan | 11 | 7 | 1 | 3 |
| Toyokawa, Japan | 11 | 10 | 1 | 0 |
| Bengaluru, India | 26 | 18 | 2 | 6 |
| Amsterdam, Netherlands | 9 | 5 | 2 | 2 |
| Eindhoven, Netherlands | 25 | 16 | 3 | 6 |
| Tilburg, Netherlands | 4 | 4 | 0 | 0 |
| **Total** | **86** | **60** | **9** | **17** |

Vehicles, people, riders, flexible posts, streetlights, traffic lights and the Japanese guide sign were right. The nine errors are mostly signs and infrastructure: a sign box on foliage, a "zebra crossing" on a canal edge, a "construction ahead sign" on an excavator, a shop sign labelled `billboard`, boxes on empty sky or bare wall, a road-arrow box reaching down to the dashboard, a sliver beside a car, and one box over two parked vehicles. Some objects get no box at all (a cyclist on a median, a person standing behind a rider, a shipping container, bollards). This is a small pilot sample, not a benchmark.

**Global check, 100 random frames.** To see how the pipeline holds up outside these six frames, 100 frames were cut at random times from CROWD videos covering 38 countries (Europe 43, Asia 26, North America 14, Africa 9, Oceania 5, South America 3; 87 by day, 13 by night) and every box was checked by eye in the same way. Of 779 decidable boxes, 543 were correct (70%); 61 more could not be judged, and 179 clearly visible objects had no box. Two frames showed no traffic object the scene model could name.

| Object group | Correct | Wrong | Accuracy |
|---|---|---|---|
| Road users | 30 | 2 | 94% |
| Vehicles | 260 | 63 | 81% |
| Road infrastructure | 159 | 49 | 76% |
| Traffic lights | 19 | 18 | 51% |
| Traffic signs | 53 | 69 | 43% |
| Road markings | 6 | 15 | 29% |

Smaller groups (temporary objects, animals and labels outside the ontology) are left out of the table.

By continent: Asia 80%, Africa 73%, Europe 69%, South America 67%, North America 54%, Oceania 53%; night frames (75%) were no worse than day frames (69%). The largest causes were fixed afterwards and checked again on the worst frames of this run:

| Fix | Frames | Before | After |
|---|---|---|---|
| Scene model looped (28 of 98 frames) and never named the cars: follow-up question for vehicles and road users | 8 looping frames | 30 boxes correct, 42 objects missed | 72 correct, 13 missed |
| Shop boards, adverts and backs of signs labelled as traffic signs; garbled grounding names: sign choices in the conflict check, name filter | 10 frames with the most wrong sign boxes | 60% of boxes correct, 42 wrong sign boxes | 71%, 15 wrong sign boxes |
| One light state shared by every box of a light; second boxes and fragments of one object: lamp question per light box, mask duplicate check (with the fixes above) | 10 frames with the most wrong light and duplicate boxes | 53% of boxes correct; lights 6 right, 17 wrong; 15 duplicates | 84%; lights 15 right, 5 wrong; 3 duplicates |
| Wrong vehicle and person classes (ordinary cars as "kei car" or "van", laundry as pedestrians), boxes over several objects, poles as streetlights: class question for every vehicle and person box in both option orders, "several objects" and "pole without a lamp" answers (with the fixes above) | 10 frames with the most wrong-class and multi-object boxes | 56% of boxes correct; 12 wrong vehicle types; 12 wrong streetlight boxes; about 13 boxes over several objects | 76%; 5; 1; 5 |

**Human-labelled check, Mapillary Vistas.** On 200 Mapillary Vistas v2.0 validation images with human instance labels, the pipeline's boxes were compared with the labels by coarse group (car, person, rider, traffic light, traffic sign, shop sign or billboard, crosswalk, truck, bus, ...) at IoU 0.5; regions Vistas labels only as a group (rows of parked cars, sign backs) excuse a box at least half inside them, as COCO's crowd regions do. The first 40 images (sorted by name) were used for tuning and the other 160 held out.

| Pipeline (held-out 160 images) | Precision | Recall | F1 |
|---|---|---|---|
| VLM and grounding only | 75.2% | 23.9% | 0.363 |
| With detector proposals | 77.9% | 39.9% | 0.528 |
| With the conflict-check rule for detector boxes and the billboard filter | 77.1% | 44.1% | 0.561 |

Many labelled Vistas objects are tiny (a few pixels); for objects at least 24 px across the last row reaches 80.5% precision and 69.0% recall (all 200 images).

**Against open-vocabulary detectors (1,540 Vistas validation images).** Three zero-shot detectors were run on the same images with a plain name per group as prompt (`tools/baseline_detectors.py`) and scored the same way, each at its best score threshold (which favours them):

| Method | All sizes P / R / F1 | At least 24 px P / R / F1 |
|---|---|---|
| Grounding DINO-B | 47.2% / 26.2% / 0.337 | 65.1% / 38.7% / 0.486 |
| OWLv2-B | 52.2% / 28.8% / 0.371 | 53.8% / 52.7% / 0.533 |
| YOLO-World-X | 56.6% / 42.0% / 0.483 | 67.7% / 55.7% / 0.611 |
| **TraffCOCO, full export** | **77.3% / 43.4% / 0.556** | **80.7% / 69.2% / 0.745** |
| TraffCOCO, high precision | 91.0% / 31.9% / 0.472 | 89.9% / 56.4% / 0.693 |

The panoptic detector of the pipeline was trained on Vistas, so these numbers favour the pipeline; the same comparison on 500 IDD validation images (India, no model of the pipeline trained on them) is running.

**Fine labels against Vistas.** The Vistas names are finer than the groups: who a signal head is for, pedestrian or rider type, the kind of sign front, truck or trailer. Matching boxes at IoU 0.5 (`evaluation/vistas/fine_labels.py`), before and after the signal-type step and the rider rule:

| Check | Boxes | Before | After |
|---|---|---|---|
| Signal for vehicles, pedestrians or cyclists | 3,007 | 81.7% | 92.4% |
| Pedestrian, cyclist or motorcyclist | 3,297 | 92.9% | 94.8% |
| Direction, parking, temporary or other sign | 1,967 | 90.4% | 90.4% |
| Truck or trailer | 258 | 99.2% | 99.2% |

Pedestrian heads found went from 11 to 103 of 134 on the 300 images not used to set the classifier's thresholds. Both steps raise the coarse scores by about a point: full export at 24 px or more from 79.8% / 68.3% to 80.7% / 69.2% precision / recall, high-precision export from 88.9% / 55.8% to 89.9% / 56.4% (`tools/apply_post_steps.py` brings an older export up to date). Light states are being checked on 300 Bosch Small Traffic Lights test frames.

**High-precision export.** `tools/quality_gate.py` writes `instances_precise.json` next to the full export. It keeps only the boxes that pass a confidence cut-off for their group and source (a detector box that grounding also found, a detector box alone, or a grounding box alone) and a minimum size. The cut-offs (`tools/quality_gate_vistas.json`) were fitted on the 200 Vistas images and checked by 5-fold cross-validation over images:

| Objects | Precision | Recall |
|---|---|---|
| All sizes (default) | 90.9% | 32.8% |
| At least 16 px | 91.0% | 51.8% |
| At least 24 px | 90.1% | 59.1% |
| At least 32 px | 90.5% | 63.5% |

The gate drops rare classes found by grounding alone (arrows, pedestrian signals, cones, bicycles) and keeps only confident detector-only shop signs, traffic signs, crosswalks and manholes. With a minimum size it also drops streetlights, which Vistas labels as the lamp head only (under 24 px), so they cannot be measured there. In a by-eye look at 48 of the 174 boxes the gate keeps that Vistas counts as false (at least 24 px), about half were real objects Vistas does not label (route and street-name signs, parking signs, cars behind fences, posters), so the true precision is likely higher. The remaining errors include cyclists called pedestrians, LED speed signs called traffic lights and boxes over two objects. The Vistas panoptic model was trained on Vistas, so these numbers are optimistic for CROWD frames.

A veto then drops the boxes that a small gradient-boosted model (`tools/quality_gate_veto_vistas.json`, fitted with `tools/fit_quality_gate.py`) scores below 0.2 (`--veto 0` turns it off). The model reads only what the export keeps: group, source and detector, the detector, SAM, scene and ontology scores, the box size and place in the image, and how the box overlaps the others. Under cross-validation on a newer run of the 200 Vistas images, the veto raised precision by 0.3 to 0.7 points at every minimum size and lost no real objects. On the CROWD frames below it raised precision from 89.5% to 90.9%, mostly by dropping wrong posts and barriers and some shop signs. Used alone with its own cut-offs, the model gained 2 to 4 recall points at about 90% precision on Vistas, but on CROWD it kept only half as many real objects as the cut-offs. It drops classes Vistas does not label (bollards, guardrails) and was stricter on CROWD frames for every group, so it is used only as a veto.

Most of the recall still missing on Vistas is a detection limit, not a gate limit: 44% of the labelled Vistas objects are under 16 px (mostly distant street lamps, signs and lights) and the full export finds only 18% of those. Two ways to raise that ceiling were tested and not kept. On 80 of the images, running both detectors on 2x2 upscaled tiles found 7 points more objects, but its extra boxes were only about half right, so the gate kept 1 to 2 points more recall for four times the detector time. The panoptic model's street-light boxes were only 52-60% right on Vistas itself.

**CROWD check.** On the 100 global frames above, three runs were reviewed box by box with one rubric (by Claude from crops, not by people): the run before the detector stage, the first run with detector proposals and the current pipeline. Each box is scored for the right kind of object, exactly right including the fine class, and relative recall (the share of all real objects that any of the runs found). Unsure boxes are left out.

| 100 CROWD frames | Boxes | Right kind | Exactly right | Relative recall |
|---|---|---|---|---|
| Before the detector stage | 841 | 81.6% | 76.2% | 56.7% |
| With detector proposals, full export | 1180 | 84.9% | 79.2% | 82.5% |
| Current pipeline before the streetlight check, full export | 1238 | 83.3% | 77.9% | 88.0% |
| Current pipeline before the streetlight check, cut-offs only | 801 | 89.5% | 84.1% | 63.6% |
| Current pipeline before the streetlight check, cut-offs and veto | 755 | 90.9% | 85.2% | 60.8% |
| With the streetlight check, full export | 1177 | 85.2% | 79.6% | 85.6% |
| With the streetlight check, `instances_precise.json` (cut-offs and veto) | 695 | 94.8% | 88.6% | 58.5% |
| With the streetlight check, `--target 0.85` | 844 | 92.5% | 86.8% | 68.1% |

The streetlight check (in `detector_fusion.py`) keeps a grounding streetlight box only if the panoptic model finds a lamp head (Vistas "Street Light") inside it and the box is not wider than tall. Before it, 32 of 103 streetlight boxes were wrong (part of a pole with the lamp outside the box, trees, several poles in one box, a lamp head alone). It dropped 31 of them and 26 of the 67 real lamps, mostly distant ones whose heads the panoptic model missed. The 42 streetlight boxes left were 98% right. (These rows apply the check, with lamp heads from the panoptic model at the pipeline's resolution, to the reviewed boxes of the run above; the full pipeline was not run again.) Since the high-precision export then lies well above 90% on CROWD, a lower target keeps more objects there: `--target 0.85` kept 68% of the real objects at 92.5% (cut-off table at 0.85 on Vistas: 83% precision, 40% recall). These targets were read off this review, so they are a guide for CROWD runs, not a measured result; the default stays 0.92.

**Held-out CROWD check.** The current pipeline (main at the streetlight check) was then run in full on 100 new CROWD frames from 37 countries (89 by day, 11 at night), from videos not in the frames above, so nothing was tuned on them. Every box was reviewed with the same rubric. Recall here is the share of the real objects in the full export that a gated export keeps; on the first 100 frames the full export held 86% of the real objects any run found, so multiply these recall numbers by about 0.86 to compare them with the ones above (about 58% and 67%).

| 100 held-out CROWD frames | Boxes | Right kind | Exactly right | Recall of the full export's real objects |
|---|---|---|---|---|
| Full export | 1320 | 85.0% | 78.1% | 100% |
| `instances_precise.json` (default, target 0.92) | 777 | 94.3% | 89.1% | 67.9% |
| `--target 0.85` | 907 | 93.5% | 88.3% | 77.6% |

The precision of both gated exports held on the new frames (94.8% and 92.5% before). Streetlights were 94% right (60 of 64 judged). The exact class stays just under 90%; most remaining errors in the full export are video watermarks, logos and captions taken for billboards or shop signs (shop signs and billboards 74% right kind), and roadside infrastructure (57%): boulders or trees as bollards, walls as guardrails, large boxes over road or verge, and second boxes on part of an object.

**Video overlays.** Channel logos, watermarks and titles burned into the video were taken for billboards or signs, almost all by the panoptic model (34 of 38 such boxes in the two reviewed sets). The overlay check in `detector_fusion.py` drops sign-like boxes in a frame corner. Applied to the reviewed boxes of both sets, it dropped 29 of the 38 overlay boxes, one box judged unsure and no real object; on the 200 Vistas images, which have no overlays, it would drop 1 of 1,093 right sign boxes. On the held-out frames the full export rose from 85.0% to 85.9% right kind (78.1% to 79.0% exactly right; shop signs and billboards from 74% to 78%). The gated exports hardly change (94.6% and 89.3% at the default target, 93.8% and 88.5% at 0.85) because the cut-offs had already removed every overlay box. Captions across the middle of the picture are not caught.

**Roadside infrastructure.** Grounding boxes for bollards, guardrails, medians, curbs, sidewalks and flexible posts were often wrong (on the held-out frames 57% right kind): rectangles over road, verge and wall called curb, median or guardrail; boulders, trees, fences and bare road called bollards; utility poles and masts called flexible posts. The surface masks now decide (see the pipeline table). Applied to the reviewed boxes of both sets, with the surface maps of those runs:

| | Development frames | Held-out frames |
|---|---|---|
| Roadside boxes removed (wrong / right) | 18 (13 / 5) | 21 (17 / 4) |
| Roadside group, full export, right kind | 73.3% -> 92.9% | 57.4% -> 74.5% |
| Full export, right kind / exactly right | 86.5 / 80.7% -> 87.5 / 81.6% | 85.9 / 79.0% -> 87.1 / 80.1% |
| `instances_precise.json`, right kind / exactly right | 94.8 / 88.6% -> 95.4 / 89.1% | 94.6 / 89.3% -> 95.6 / 90.3% |
| `instances_precise.json`, recall | 68.3% -> 68.1% | 67.9% -> 67.7% |
| `--target 0.85`, right kind / exactly right | 92.5 / 86.8% -> 93.0 / 87.2% | 93.8 / 88.5% -> 94.7 / 89.3% |

(Both columns start from the export with the overlay check; recall as in the held-out table.) Most real boxes removed were curbs, sidewalks and roads, whose areas stay in the surface masks. The thresholds were chosen on these same two sets, so they are not yet measured on unseen frames. Vistas does not score these classes, so it cannot check them.

The detector stage finds about half again as many real objects with fewer errors per box; shop signs and traffic signs gained most. CROWD frames are smaller than Vistas images, so a 24 px minimum kept far fewer real objects at the same precision (38% relative recall in the first check), which is why the gate keeps every size by default. Before the streetlight check, most remaining errors in `instances_precise.json` were streetlight boxes; the others are video logos and titles taken for signs or billboards, chevron posts taken for signs, riders called pedestrians and pedestrian signals called vehicle lights.

Known issues that phase 2 must measure and fix:

- **Scene-model reliability.** Qwen3-VL-8B loops in about a quarter of frames, repeating one object until its token limit. The repeats are dropped and a follow-up question recovers most vehicles and road users, but signs and markings it never reached stay missing. Gemma models are the default.
- **Grounding.** LocateAnything sometimes boxes the wrong thing (a pillar as a "flexible post", tail lights as traffic lights, a curb as a guardrail). The mask checks after SAM 2 and surface segmentation catch some of these. It returned no boxes for a low-resolution (640×360) frame in some runs. It also samples at temperature 0.7, so runs are not deterministic.
- **One description, several boxes.** A light's state, or a sign's text, is decided once per described object. When that object's query returns several boxes, the state is shared by all of them, and the sign text is attached to none (it is unknown which box says it).
- **Fine-grained confusions.** A real sign often gets the wrong sign class (a keep-right sign as `roundabout_sign`, a speed limit as `guide_information_sign`); the conflict check cannot yet find the right class, which needs the sign's meaning mapped back to the ontology. Small real signs (under about 45 px) with a wrong class are often answered "not a sign" and dropped, with Qwen3-VL-8B and 32B alike: 6 of 31 drops in the last test removed a real object (direction, parking and warning signs, street lamps on utility poles, a small car), and pedal bicycles are still called "motorcycle". Traffic-light states are now checked box by box (who a signal is for comes from the signal-type classifier), but the VLM still reads some small red lamps as green, and the duplicate check sometimes keeps the larger of two boxes when the smaller one was the right box or a separate, partly hidden object. Utility poles called `streetlight` are now mostly dropped as "a pole without a lamp", but so is the odd lamp mounted on a utility pole. Small or blurred night lights are hard to tell apart (headlight, streetlight or traffic light). Some boxes still span a row of parked cars or two neighbouring objects. Flexible posts called "traffic cone" by the scene model are now caught by a shape check on the SAM mask (a cone narrows towards the top, a post does not).
- **Throughput.** Measured on the DGX Spark: the VLM is the bottleneck. With the vLLM backend the first pass of scene answers for 100 Vistas frames took 34 minutes on a shared GPU, where the 4-bit Hugging Face backend took 3.4 hours for 100 CROWD frames (different frames; follow-up questions come on top). LocateAnything then takes about 40 minutes per 100 frames and the per-box questions about an hour, which are the next things to speed up. SAM 2 and Mask2Former take under two seconds per frame.

## Getting started

[![Python Version](https://img.shields.io/badge/python-3.12.13-blue.svg)](https://www.python.org/downloads/release/python-31213/)
[![Package Manager: uv](https://img.shields.io/badge/package%20manager-uv-green)](https://docs.astral.sh/uv/)

Tested with **Python 3.12.13** and [`uv`](https://docs.astral.sh/uv/). A CUDA GPU is needed for the models. On aarch64 (e.g. DGX Spark) `flash-attn` and `decord` have no wheels: install with `uv sync --frozen --no-install-package flash-attn --no-install-package decord`. LocateAnything then falls back to SDPA attention.

1. Install `uv`:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   On Windows (PowerShell): `irm https://astral.sh/uv/install.ps1 | iex`. If `uv` reports `Permission denied` under `~/.local/share/uv`, make sure you own that folder (`chown -R "$(id -un)" ~/.local/share/uv`).
2. Clone the repository and install the locked environment:
   ```bash
   git clone https://github.com/crowd-dataset/TraffCOCO
   cd TraffCOCO
   uv python install 3.12.13
   uv sync --frozen
   ```
3. Create your configuration and secrets from the defaults. Both files are required:
   ```bash
   cp default.config config
   cp default.secret secret
   ```
   `secret` holds the file-server credentials used to download CROWD videos (leave them empty for public access).
4. Run the pipeline on a few frames:
   ```bash
   uv run python main.py --images 5
   ```
5. Optional: build the signal-type checkpoint from the Mapillary Vistas v2.0 training split (without it the step is skipped):
   ```bash
   uv run python tools/train_signal_type.py extract --vistas ~/datasets/mapillary-vistas --out signal_crops.npz
   uv run python tools/train_signal_type.py train --crops signal_crops.npz --out annotation_pipeline/models/signal_type/signal_type.pt
   ```

### Command-line options

| Option | Meaning |
|---|---|
| `--images N` | Number of frames to process (0 = all in the input folder). |
| `--start-stage STAGE` | Resume from a stage using the cached results of the earlier ones: `scene_understanding`, `ontology_reasoning`, `grounding`, `yolopv2`, `annotation`, `semantic_verification`, `sam2`, `surface_segmentation`, `final_output`, `dataset_export`, `yolo_training`, `yolo_inference`. |
| `--no-sam-segmentation` | Skip SAM 2 instance masks. |
| `--no-yolopv2` | Skip YOLOPv2 road perception. |

### Configuration

`config` is a JSON file with the same keys as `default.config`; `main.py` stops with a list of any keys missing from it. The main groups:

- **Stages:** `run_scene_understanding`, `run_ontology_reasoning`, `run_grounding`, `run_annotation`, `run_segmentation` (SAM 2), `run_surface_segmentation`, `run_conflict_check`, `run_signal_type`, `run_semantic_verification`, `run_yolo_training`, `run_yolo_inference`.
- **Models:** `scene_understanding_backend` (`gemma`, `gemma4`, `qwen`, `smolvlm`, or `vllm` for Qwen served by a running vLLM server at `scene_understanding.vllm_url`) with its model ID under `scene_understanding`, `scene_understanding_prompt` (a file in `annotation_pipeline/prompts/`; `scene_compact.txt` for compact answers), `signal_type.checkpoint` (optional; default `annotation_pipeline/models/signal_type/signal_type.pt`), `ontology_reasoning.embedding`, `ontology_reasoning.ontology_file` (optional; default `traffic_ontology_v2.json`), `grounding.locate_anything_model_id`, `segmentation.sam2_model_id`, and `surface_segmentation` (`model_id`, `max_side`, and `classes`; an empty list keeps the 26 default classes).
- **Frame sampling:** `download_random_frames`, `num_images`, `interval_seconds` (20), `base_url`, `mapping` (`mapping.csv`), `local_output_root`, `delete_downloaded_videos`, and the filters `DAY_NIGHTS`, `VEHICLES`, `VIDEO_IDS` and `LOCATION_TREE` (continent → country → state → cities; use `unknown` when a country has no states):
  ```json
  "LOCATION_TREE": {
    "Asia": {"India": {"KA": ["Bengaluru"]}, "Japan": {"Tokyo": ["Tokyo"]}},
    "Europe": {"Netherlands": {"unknown": ["Eindhoven", "Tilburg", "Amsterdam"]}}
  }
  ```
  `mapping.csv` lists every CROWD locality with its videos, time of day and vehicle type; it comes from [crowd-dataset/crowd](https://github.com/crowd-dataset/crowd).
- **Limits and output:** `confidence_threshold`, `max_objects_per_image`, `locate_anything_batch_size`, `gemma_batch_size`, `save_raw_outputs`, `save_visualizations`, `save_intermediate_cache`, `benchmark`, `logger_level`.

### Repository layout

```text
main.py                         pipeline entry point (all stages)
annotation_pipeline/
  pipeline/                     scene understanding, ontology, grounding, annotation,
                                de-duplication, sign text, frame sampler
  models/                       VLM backends, ontology index, LocateAnything, SAM 2,
                                surface segmentation, YOLOPv2
  prompts/                      scene-understanding prompts
  configs/settings.py           config loading
locateanything_runtime/         LocateAnything batch runtime
training/                       YOLO26 student training, validation and inference
evaluation/vistas/              scoring against Mapillary Vistas human labels (groups, fine labels)
evaluation/idd/                 the same on IDD Detection (India)
evaluation/bosch/               traffic-light states against Bosch Small Traffic Lights
evaluation/student/             teacher- vs human-label detector experiment
tools/make_readme_examples.py   builds figures/examples.{png,html} from a run
tools/quality_gate.py           high-precision export (fit: tools/fit_quality_gate.py)
tools/make_ontology_v3.py       builds the v3 ontology; tools/to_ontology_v3.py converts an export
tools/train_signal_type.py      trains the signal-type classifier
tools/apply_post_steps.py       applies the signal-type step and rider rule to an older export
tools/baseline_detectors.py     zero-shot Grounding DINO, OWLv2 and YOLO-World baselines
mapping.csv                     CROWD localities and videos
```

The README figure is rebuilt from a finished run with
`uv run --with plotly python tools/make_readme_examples.py --frames random_frames --outputs outputs`.

## License

MIT, see [LICENSE](LICENSE).
