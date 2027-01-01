# TraffCOCO

**A worldwide, multilingual traffic-scene dataset built from dashcam video in 238 countries.**

TraffCOCO labels everything on and beside the road in frames from the
[CROWD](https://github.com/crowd-dataset/crowd) dashcam dataset:
- **Road users and vehicles:** cars, buses, auto rickshaws, scooters, cyclists, pedestrians and others.
- **The road surface and its structure:** road, sidewalk, curb, bike lane, crossings, lane markings and terrain.
- **Traffic control:** each traffic light's lit lamp, who each signal is for, and each sign's text with its language and English meaning, in any script.

> **All figures are clickable:** each one opens an interactive version (zoom, hover for exact numbers).

[![examples](figures/examples.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/TraffCOCO/blob/main/figures/examples.html)

*Left: CROWD frames from Japan, India and the Netherlands, by day and at night. Right: TraffCOCO's labels. Boxes and instance masks are objects, tinted regions are road-surface classes, and sign labels show the sign's meaning: the Toyokawa sign 次の信号 左折 is exported with `text`, `language: Japanese` and `meaning: next signal: turn left`.*

## In short

- **What.** A dataset of labelled traffic scenes from all over the world. [CROWD](https://github.com/crowd-dataset/crowd) has 84,626 dashcam videos from 10,791 places in 238 countries (its mapping of 24 November 2026, from which the frame lists are drawn); one frame every 20 seconds gives 15 to 18 million frames. Labels are COCO-compatible boxes and masks over a 416-class traffic ontology, plus light states and sign text.
- **How.** Nobody can hand-label millions of frames, so the labels are made by a *teacher*: a chain of open AI models that look at each frame, find and box every traffic object, check their own answers and fix what they get wrong. The teacher is slow (about 1.5 minutes per frame), so a fast *student* detector is trained on its labels to label the full set.
- **How good.** Against labels drawn by people, with detectors trained by others, the teacher's boxes are right 81% of the time on worldwide street images (Mapillary Vistas) and 77% on Indian roads (IDD), and it finds 69% and 63% of the objects; it beats every detector it was compared with, including the ones it is built from. With a detector trained on Vistas labels it scores higher still, but not higher than that detector alone: what it adds there is a fine class and a mask for each box (see [Results](#results)). Its fine labels (light state, who a signal is for, scooter or motorcycle, ...) are 92-99% right where people have labelled them.
- **Where it stands.** The teacher works end to end and is measured. A first student, trained on teacher labels, matches the teacher on Vistas and comes within 0.03–0.04 F1 of the same detector trained on human labels. Labelling CROWD at full scale, checks by people on CROWD frames, and the public release are still to come; see [Project status](#project-status).
- **Where to start.** Read [Key terms](#key-terms) and [How it works](#how-it-works), then [Results](#results). To run it, see [Getting started](#getting-started).

## Contents

- [Key terms](#key-terms)
- [How it works](#how-it-works)
- [Results](#results)
- [Project status](#project-status)
- [Why TraffCOCO](#why-traffcoco) and [Research plan](#research-plan)
- [Getting started](#getting-started)
- [Reference](#reference): pipeline stages in detail, output format, ontology, command line, configuration, repository layout
- [Known issues](#known-issues)
- [Further reading](#further-reading)

## Key terms

| Term | Meaning here |
|---|---|
| **Teacher** | The slow, careful labelling pipeline in this repository (`main.py`). It makes the labels. |
| **Student** | A fast detector (YOLO26) trained on the teacher's labels, to label millions of frames quickly (`training/`). |
| **VLM** | Vision-language model: an AI model that looks at an image and answers in text. Here Qwen3-VL-8B or Gemma. It lists the objects in a frame and answers check questions about single boxes. |
| **Grounding** | Turning a name ("red octagonal stop sign") into a box in the image. Done by MM-Grounding-DINO large in the trained-detector configuration, by LocateAnything-3B in the off-the-shelf one. |
| **Ontology** | The list of 416 *fine classes* the teacher can use (`traffic_ontology_v2.json`), from `car` and `matatu` to `traffic_light_pedestrian_red` and `speed_limit_sign`. The export also groups them into 60 *box classes* (v3) for training detectors. |
| **Coarse group** | What the scores compare: about 25 broad groups such as car, person, rider, traffic light, traffic sign. Public datasets label these, but not the fine classes. |
| **Detector proposals** | Boxes from a street-scene detector that the teacher fuses with its own: a YOLO26m trained on the Mapillary Vistas training labels (trained-detector configuration), or YOLO11x and Mask2Former trained by others (off-the-shelf configuration; its rerun used YOLO26x). |
| **Verification** | After boxing, the VLM is asked about each box again on a cropped view ("is this a car, a van, a truck, or not a vehicle?"). Every question is asked twice with the answer options in opposite orders, and a box is changed only when both answers agree, because small VLMs tend to favour an option by its position. |
| **Specialists** | Three small image classifiers that settle what the VLM cannot see at dashcam resolution: who a signal head is for, which lamp is lit, and motorcycle or scooter. Plus two rules: a person on a two-wheeler is its rider, and a person inside a vehicle is not a pedestrian. |
| **Full / high-precision export** | Every run writes all its boxes (*full export*), and a second copy that keeps only boxes the teacher is confident about (*high-precision export*, aimed at about 90% right, fewer objects). |
| **IoU** | Intersection over union: how much two boxes overlap, from 0 (not at all) to 1 (identical). 0.5 is the usual bar for "same object". |
| **Precision, recall, F1** | Precision: share of the teacher's boxes that match a human box. Recall: share of human boxes the teacher found. F1: their harmonic mean. |
| **Held-out** | Images that were not used to build or tune anything they are tested with, so the score is fair. |
| **Baseline** | Another method run on the same images for comparison. |
| **>= 24 px** | Only objects at least 24 pixels across (on their shorter side) are scored. Many human-labelled objects are only a few pixels, which no method finds; both numbers are reported. |

## How it works

Each frame goes through these steps (`main.py`):

1. **Describe.** A VLM lists every traffic-related object in the frame, with a short description, the light state of traffic lights, and for signs the exact text, its language and its English meaning.
2. **Name.** Each object is matched to the closest of the 416 ontology classes (a text search with BGE embeddings and FAISS).
3. **Box.** MM-Grounding-DINO large draws a box for each named object.
4. **Fuse with detectors.** A YOLO26m trained on Vistas labels proposes boxes for its 24 groups. Where a detector agrees with the teacher, the detector's tighter box is kept with the teacher's finer label; detector boxes the teacher missed are added; teacher boxes of these groups that no detector confirms are dropped.
5. **Verify.** The VLM is asked about each box on a crop, in two option orders (see [Key terms](#key-terms)), and may relabel or drop it.
6. **Specialists.** Classifiers decide who each signal head is for (Vistas-trained), which lamp is lit (Bosch-trained) and motorcycle or scooter (FGVD-trained); rules turn people on two-wheelers into riders and drop people seen inside vehicles.
7. **Masks and surfaces.** SAM 2.1 draws a mask for every box, and a Mask2Former model labels the road surface per pixel (road, sidewalk, curb, bike lane, crossings, markings, ...). Both are also used to drop implausible boxes.
8. **Export.** COCO and YOLO files, split by video, in a full and a high-precision copy.

```mermaid
flowchart LR
    F[CROWD frame<br/>every 20 s] --> S[1 Describe<br/>scene VLM]
    S --> O[2 Name<br/>416-class ontology]
    O --> G[3 Box<br/>MM-Grounding-DINO-L]
    G --> D["4 Fuse<br/>YOLO26m, Vistas-trained"]
    D --> V[5 Verify<br/>VLM per box,<br/>two option orders]
    V --> X[6 Specialists<br/>signal type, lamp state,<br/>two-wheeler, riders, occupants]
    X --> M[7 SAM 2.1 masks]
    F --> R[7 Surface<br/>segmentation]
    M --> E[8 Export<br/>full + high precision]
    R --> E
    E --> T[Student<br/>YOLO26]
```

The off-the-shelf configuration uses LocateAnything-3B in step 3 and YOLO11x with Mask2Former in step 4.

The teacher is then checked against human labels on four public datasets (next section; how in [evaluation/README.md](evaluation/README.md)). Each step is described in detail under [Reference](#pipeline-stages-in-detail).

## Results

*Two configurations are reported; every number below, with how it was made and its history, is in
[docs/results.md](docs/results.md).*

- **Off-the-shelf detectors:** the pipeline takes its proposals from detectors trained by others (YOLO11x on COCO,
  Mask2Former on Mapillary Vistas) and its boxes from LocateAnything-3B. No detector is trained by us; human labels
  are used only to fit thresholds and the high-precision gate (200 Vistas images). Its numbers are those of the
  YOLO11x run (a full rerun with YOLO26x is in docs/results.md). The ablations, the student and the robustness tests
  were made with it.
- **Trained detector:** the proposals come from a YOLO26m that we trained on the human labels of the Vistas training
  split, and the boxes from MM-Grounding-DINO large; the scene stage was run again with the code frozen in December.
  This version labels the dataset. Its test sets were scored once; 200 of the test images had been used before to
  compare the two grounders, and the scores without them are under the table.

**How to read the numbers.** The teacher's boxes are compared with boxes that **people drew** on public datasets. A box counts as right when it has the same coarse group (car, person, rider, traffic light, traffic sign, billboard, crosswalk, ...) as a human box and overlaps it by IoU 0.5 or more. *Precision* is the share of the teacher's boxes that are right, *recall* the share of the human boxes the teacher found, and *F1* combines both (higher is better; 1.0 is perfect). Thirteen other detectors are scored the same way, and the trained detector alone. Each baseline is given the score threshold that gives its best F1 on the test images themselves, which favours it; the pipeline and the trained detector alone get no such help (the trained detector alone is also shown at two score thresholds fixed beforehand on development images). See [Key terms](#key-terms) for the words used here.

<!-- boxes against human labels, two configurations: start -->

### Boxes against human labels

Mapillary Vistas: 1361 images; IDD: 500 images (all frames, all groups). Precision and recall in percent. The best value of each column is in bold. Generated by `evaluation/score_table.py` from the stored results of `evaluation/score_runs.py`.

| Method | Trained on | Vistas all sizes F1 | Vistas >= 24 px P / R / F1 | IDD all sizes F1 | IDD >= 24 px P / R / F1 |
|---|---|---|---|---|---|
| Grounding DINO-B | open vocabulary | 0.337 | 65.3 / 39.0 / 0.488 | 0.397 | 45.8 / 47.3 / 0.465 |
| OWLv2-B | open vocabulary | 0.394 | 54.3 / 56.6 / 0.554 | 0.480 | 64.0 / 52.6 / 0.577 |
| YOLO-World-X | open vocabulary | 0.487 | 68.9 / 58.3 / 0.632 | 0.452 | 50.7 / 55.0 / 0.528 |
| OWLv2-L | open vocabulary | 0.356 | 37.6 / 51.2 / 0.433 | 0.511 | 66.5 / 60.3 / 0.632 |
| MM-Grounding-DINO-L | open vocabulary | 0.400 | 45.4 / 53.6 / 0.491 | 0.392 | 45.3 / 45.6 / 0.455 |
| LLMDet-L | open vocabulary | 0.382 | 44.2 / 56.5 / 0.496 | 0.355 | 30.7 / 58.8 / 0.404 |
| Florence-2-L | open vocabulary | 0.185 | 17.2 / 35.4 / 0.231 | 0.238 | 20.1 / 42.7 / 0.274 |
| YOLOE-26x | open vocabulary | 0.437 | 67.6 / 55.2 / 0.608 | 0.533 | 69.7 / 61.1 / 0.651 |
| YOLO11x | COCO | 0.415 | 80.1 / 46.5 / 0.588 | 0.462 | 58.0 / 48.9 / 0.531 |
| YOLO26x | COCO | 0.425 | 78.7 / 47.4 / 0.592 | 0.477 | 59.2 / 50.2 / 0.544 |
| Mask2Former Swin-L | Vistas | 0.530 | 73.2 / 68.2 / 0.706 | 0.541 | 71.5 / 58.4 / 0.643 |
| YOLO11x + Mask2Former (per-group NMS) | COCO, Vistas | 0.553 | 71.6 / 73.9 / 0.727 | 0.545 | 69.4 / 59.7 / 0.642 |
| YOLO26x + Mask2Former (per-group NMS) | COCO, Vistas | 0.556 | 73.2 / 72.2 / 0.727 | 0.546 | 69.9 / 59.3 / 0.641 |
| Trained detector alone (YOLO26m) | Vistas training labels | 0.634 | 83.2 / **80.4** / 0.818 | 0.618 | 80.8 / **66.3** / 0.729 |
| Trained detector alone, score >= 0.25 | Vistas training labels | **0.636** | 84.7 / 79.8 / **0.822** | 0.617 | 81.7 / 65.7 / 0.728 |
| Trained detector alone, score >= 0.40 | Vistas training labels | 0.622 | 88.3 / 76.5 / 0.820 | 0.604 | 86.0 / 62.2 / 0.722 |
| TraffCOCO, off-the-shelf detectors | COCO, Vistas (its detectors) | 0.557 | 81.1 / 69.3 / 0.747 | 0.594 | 77.3 / 63.3 / 0.696 |
| TraffCOCO, off-the-shelf detectors, high precision | COCO, Vistas (its detectors) | 0.472 | **89.9** / 56.4 / 0.693 | 0.510 | 85.8 / 46.8 / 0.605 |
| TraffCOCO, trained detector | Vistas training labels (its detector) | 0.618 | 84.6 / 76.9 / 0.806 | **0.621** | 82.7 / 65.9 / **0.734** |
| TraffCOCO, trained detector, high precision | Vistas training labels (its detector) | 0.596 | 89.1 / 70.9 / 0.790 | 0.575 | **86.8** / 59.1 / 0.703 |

Paired differences, labels of TraffCOCO (the configuration named) minus the method named, with 95% bootstrap intervals (precision and recall in percentage points, from the same draws as F1):

| Set | Resampled by | Labels | Against | Measure | >= 24 px | All sizes |
|---|---|---|---|---|---|---|
| Vistas | images | trained detector | trained detector alone | F1 | -0.012 [-0.015, -0.009] | -0.015 [-0.019, -0.012] |
| Vistas | images | trained detector | trained detector alone | precision | +1.4 [+1.1, +1.8] | +7.6 [+7.1, +8.0] |
| Vistas | images | trained detector | trained detector alone | recall | -3.5 [-3.8, -3.2] | -5.5 [-5.9, -5.2] |
| Vistas | images | trained detector | trained detector alone, score >= 0.25 | F1 | -0.016 [-0.019, -0.013] | -0.018 [-0.022, -0.015] |
| Vistas | images | trained detector | trained detector alone, score >= 0.25 | precision | -0.1 [-0.5, +0.2] | +5.1 [+4.6, +5.6] |
| Vistas | images | trained detector | trained detector alone, score >= 0.25 | recall | -2.9 [-3.2, -2.6] | -4.7 [-5.0, -4.3] |
| Vistas | images | trained detector | off-the-shelf-detector labels | F1 | +0.058 [+0.052, +0.065] | +0.062 [+0.057, +0.066] |
| Vistas | images | trained detector | YOLOE-26x | F1 | +0.198 [+0.190, +0.206] | +0.182 [+0.175, +0.188] |
| Vistas | images | trained detector | YOLO26x + Mask2Former | F1 | +0.079 [+0.072, +0.085] | +0.063 [+0.058, +0.068] |
| Vistas | images | trained detector, high precision | trained detector alone, score >= 0.40 | F1 | -0.030 [-0.034, -0.027] | -0.026 [-0.030, -0.022] |
| Vistas | images | trained detector, high precision | trained detector alone, score >= 0.40 | precision | +0.8 [+0.4, +1.2] | +6.5 [+6.0, +7.0] |
| Vistas | images | trained detector, high precision | trained detector alone, score >= 0.40 | recall | -5.6 [-6.0, -5.1] | -5.1 [-5.5, -4.7] |
| Vistas | images | trained detector, high precision | off-the-shelf-detector labels, high precision | F1 | +0.097 [+0.089, +0.104] | +0.125 [+0.119, +0.131] |
| Vistas | images | trained detector, high precision | off-the-shelf-detector labels, high precision | precision | -0.8 [-1.5, -0.1] | -1.8 [-2.4, -1.2] |
| Vistas | images | trained detector, high precision | off-the-shelf-detector labels, high precision | recall | +14.5 [+13.7, +15.4] | +13.0 [+12.4, +13.5] |
| IDD | 102 whole drives | trained detector | trained detector alone | F1 | +0.005 [-0.002, +0.015] | +0.003 [-0.003, +0.011] |
| IDD | 102 whole drives | trained detector | trained detector alone | precision | +1.9 [+0.9, +2.9] | +1.8 [+0.9, +2.6] |
| IDD | 102 whole drives | trained detector | trained detector alone | recall | -0.4 [-1.3, +0.8] | -0.3 [-1.0, +0.6] |
| IDD | 102 whole drives | trained detector | trained detector alone, score >= 0.25 | F1 | +0.006 [-0.002, +0.016] | +0.004 [-0.002, +0.012] |
| IDD | 102 whole drives | trained detector | trained detector alone, score >= 0.25 | precision | +1.0 [-0.0, +2.1] | +0.8 [-0.1, +1.8] |
| IDD | 102 whole drives | trained detector | trained detector alone, score >= 0.25 | recall | +0.3 [-0.6, +1.5] | +0.2 [-0.4, +1.1] |
| IDD | 102 whole drives | trained detector | off-the-shelf-detector labels | F1 | +0.037 [+0.017, +0.056] | +0.027 [+0.010, +0.043] |
| IDD | 102 whole drives | trained detector | YOLOE-26x | F1 | +0.083 [+0.064, +0.099] | +0.088 [+0.071, +0.103] |
| IDD | 102 whole drives | trained detector | YOLO26x + Mask2Former | F1 | +0.092 [+0.064, +0.118] | +0.075 [+0.056, +0.093] |
| IDD | 102 whole drives | trained detector, high precision | trained detector alone, score >= 0.40 | F1 | -0.019 [-0.027, -0.009] | -0.029 [-0.037, -0.020] |
| IDD | 102 whole drives | trained detector, high precision | trained detector alone, score >= 0.40 | precision | +0.8 [-0.1, +1.8] | +0.9 [-0.0, +2.0] |
| IDD | 102 whole drives | trained detector, high precision | trained detector alone, score >= 0.40 | recall | -3.1 [-4.0, -2.0] | -3.7 [-4.4, -2.7] |
| IDD | 102 whole drives | trained detector, high precision | off-the-shelf-detector labels, high precision | F1 | +0.098 [+0.074, +0.120] | +0.064 [+0.046, +0.083] |
| IDD | 102 whole drives | trained detector, high precision | off-the-shelf-detector labels, high precision | precision | +1.0 [-1.6, +3.3] | +0.2 [-2.1, +2.5] |
| IDD | 102 whole drives | trained detector, high precision | off-the-shelf-detector labels, high precision | recall | +12.3 [+10.1, +14.5] | +6.8 [+5.1, +8.7] |

Vistas, without the 100 left-out frames (1261 images), objects of at least 24 px: F1 of the labels of the trained-detector configuration 0.805, of the trained detector alone 0.817, difference -0.013 [-0.016, -0.010].

IDD, without the 100 left-out frames (400 images), objects of at least 24 px: F1 of the labels of the trained-detector configuration 0.736, of the trained detector alone 0.736, difference +0.000 [-0.006, +0.007].

<!-- boxes against human labels, two configurations: end -->

- **Best of the methods compared on both sets, but not better than its own detector at finding boxes.** Vistas is
  the trained detector's own domain, so its row there is in domain. No part of the pipeline was trained on IDD; IDD
  development frames, separate from the test frames, were used to choose between configurations, so IDD is the
  test of transfer. On Vistas the trained detector alone has the higher F1; on IDD the pipeline's gain over it lies
  within the interval. The off-the-shelf configuration is behind the trained one on both sets, and ahead of every
  baseline that saw no Vistas labels.
- **At equal precision its detector alone finds as many boxes or more.** The pipeline's labels are more precise
  than its detector with all its boxes, but the detector alone with one raised score threshold, chosen on
  development images and then scored once on the test sets, reaches the same precision for objects of at least 24 px.
  At that precision it has higher recall than the pipeline's labels on Vistas and than its high-precision labels on
  both sets; on IDD it is level with the full labels (the intervals hold zero). Higher precision is therefore not an
  advantage of the pipeline.
- **What the pipeline adds is content, not boxes:** a fine class from the 416-class ontology for each box, where the
  detector has one default class per group, and an instance mask for every box. The fine classes are not better
  everywhere: on the signal type the detector's default class is right more often. The fine-class and mask
  comparisons are in [docs/results.md](docs/results.md).
- **High-precision export:** a stricter gate, refitted on this configuration and aimed at 90% precision for objects
  of at least 24 px, keeps fewer boxes. It misses that aim on both test sets. Against the off-the-shelf
  configuration's high-precision export it has about the same precision and much higher recall.
- **With off-the-shelf detectors** (the earlier configuration; its rows are in the table above, every other number of it in [docs/results.md](docs/results.md), sections marked "off-the-shelf detectors"):
  - **It beats the detectors it is built on**, on their own training domain (Vistas) and by more out of domain (IDD), in every one of 2,000 paired bootstrap resamples.
  - **Where the gain comes from:** verification removes many of the detectors' wrong boxes while losing few right ones, and some right boxes come from the VLM path alone; the VLM adds little where the detectors were trained (Vistas) and much where they were not (IDD).
  - **Without the detectors** (detector-off ablation) the VLM path alone comes close to the detector proposals on IDD, at higher precision, and stays well behind them on Vistas; the two together are best on both sets.
  - **Student:** a YOLO26m trained on the teacher's labels of 2,000 Vistas training images matches the teacher on Vistas and stays behind the same detector trained on human labels, mostly in recall on groups the teacher labels sparsely (streetlights, pedestrian signals, other vehicles).
  - **Detector version:** a full rerun with YOLO26x in place of YOLO11x scores the same and finds traffic lights on IDD better.
  - **The VLM reads the object, not the setting:** a wrong country in the prompt changes nothing, swapped lamp colours and redrawn speed limits are read as drawn, blurring only the object removes most real objects it kept, and a driving VLM (Qwen-Drive-1.0-4B) is the weaker verifier.

[![F1 of both configurations and the baselines](figures/boxes_f1.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/TraffCOCO/blob/main/figures/boxes_f1.html)

[![precision and recall of both configurations and the baselines](figures/boxes_operating_points.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/TraffCOCO/blob/main/figures/boxes_operating_points.html)

Both figures are drawn by `tools/make_result_figures.py --table-only` from the generated table above.

**Fine labels**, which no baseline detector gives, checked where a dataset labels them:

| Fine label | Test set | Right |
|---|---|---|
| Who a signal head is for (vehicles, pedestrians, cyclists) | Vistas, 2,696 heads | **92.1%** (VLM alone 81.5%) |
| Pedestrian, cyclist or motorcyclist | Vistas, 2,971 people | **95.2%** (92.6%) |
| Kind of sign (direction, parking, temporary, other) | Vistas, 1,751 signs | **90.3%** |
| Lit lamp (red, yellow, green, off) | Bosch, 326 lights | **99.4%** when given, 97.5% given (VLM alone 79.4%, 86%) |
| Vehicle type (car, motorcycle, scooter, auto-rickshaw, truck, bus) | FGVD India, 804 found vehicles | **92.0%** (81.7%); scooters 80.9% (31.5%) |

[![fine labels](figures/fine_labels.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/TraffCOCO/blob/main/figures/fine_labels.html)

**Where it is strong and weak**, by group on Vistas: ahead on cars, people, traffic lights, motorcycles and trucks; behind on recall for streetlights, bicycles, buses and rare vehicles. Sign text and most of the 416 fine classes have no human labels to check against yet.

[![per-group F1](figures/per_group.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/TraffCOCO/blob/main/figures/per_group.html)

**Side by side** with the merged supervised detectors (green: matches a labelled object, red: false, yellow: missed). The first two rows are random frames, the last the frame where the teacher is furthest behind; on IDD most of its "false" boxes there are people behind a fence that IDD did not label.

[![IDD comparison](figures/idd_compare.jpg)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/TraffCOCO/blob/main/figures/idd_compare.html)

The same on held-out Vistas images:

[![Vistas comparison](figures/vistas_compare.jpg)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/TraffCOCO/blob/main/figures/vistas_compare.html)

**On CROWD frames** there are no human labels yet. In box-by-box reviews of 100 random frames and 100 held-out frames from 38 and 37 countries, about 85% of the full export's boxes were on the right kind of object and about 95% of the high-precision export's; these reviews were made by an LLM from crops, not by people, so they are a guide until people check them (see [Project status](#project-status)).

## Project status

*As of 31 December 2026.*

| Part | State |
|---|---|
| Teacher pipeline, end to end | **Done.** Runs on an NVIDIA DGX Spark (GB10), about 2.5 h per 100 frames with the scene VLM served by vLLM. |
| Checks against human labels (Vistas, IDD, Bosch, FGVD), six baselines, bootstrap intervals | **Done** (results above). |
| Specialist steps (signal type, lamp state, two-wheeler type, riders, occupants) | **Done**, each measured against human labels (the three classifiers on data they were not fitted on). |
| Student experiment (off-the-shelf detectors): YOLO26m trained on teacher labels vs on human labels, same 2,000 Vistas training images | **Done** (4 December): F1 0.747 vs 0.777 on Vistas, 0.635 vs 0.671 on IDD; the teacher itself 0.747 and 0.696. Details in [docs/results.md](docs/results.md). |
| Trained-detector configuration (YOLO26m trained on Vistas labels, MM-Grounding-DINO large) | **Test sets scored once** (31 December; 200 of the test images had been used to compare the grounders). High-precision gate refitted and applied once; its aim of 90% precision was missed on both test sets. Its code defaults and detector weights are not in the repository yet. |
| People checking the CROWD numbers that an LLM reviewed | **Waiting for reviewers.** A review page is ready; no answers yet. |
| Labelling CROWD at scale (2–3 M frames) | **Not started**; needs a larger compute allocation. |
| Release: licence, face and plate blurring, datasheet, benchmark splits | **Not started.** |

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

## Getting started

[![Python Version](https://img.shields.io/badge/python-3.12.13-blue.svg)](https://www.python.org/downloads/release/python-31213/)
[![Package Manager: uv](https://img.shields.io/badge/package%20manager-uv-green)](https://docs.astral.sh/uv/)

**You need** a Linux machine with an NVIDIA GPU, Python 3.12.13 and [`uv`](https://docs.astral.sh/uv/). The pipeline was developed and run on an NVIDIA DGX Spark (GB10, 128 GB of memory shared by CPU and GPU); the models are loaded one stage at a time, but smaller GPUs have not been tested. Model weights are downloaded from Hugging Face on first use.

1. **Install `uv`:**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   On Windows (PowerShell): `irm https://astral.sh/uv/install.ps1 | iex`. If `uv` reports `Permission denied` under `~/.local/share/uv`, make sure you own that folder (`chown -R "$(id -un)" ~/.local/share/uv`).
2. **Clone and install** the locked environment:
   ```bash
   git clone https://github.com/crowd-dataset/TraffCOCO
   cd TraffCOCO
   uv python install 3.12.13
   uv sync --frozen
   ```
   On aarch64 (e.g. DGX Spark) `flash-attn` and `decord` have no wheels: use `uv sync --frozen --no-install-package flash-attn --no-install-package decord`. LocateAnything then falls back to SDPA attention.
3. **Create your configuration** from the defaults. Both files are required:
   ```bash
   cp default.config config
   cp default.secret secret
   ```
   `secret` holds the file-server credentials used to download CROWD videos (leave them empty for public access).
   The defaults are the trained-detector configuration, the one that labels the dataset. It needs two model files that are not in git, at the paths `default.config` names: the trained YOLO26m weights (`annotation_pipeline/models/detector/yolo26m_vistas_human_labels.pt`; not published yet) and the MM-Grounding-DINO large folder (`annotation_pipeline/models/grounding/mm_grounding_dino_large_all`, revision 0445d0a0ae5f). The run checks both, with their SHA-256, at its start and stops with a message if one is missing or different. To run the off-the-shelf configuration instead (detectors trained by others, LocateAnything-3B), use `cp annotation_pipeline/configs/off_the_shelf.config config`.
4. **Choose the input frames.** The pipeline labels the images in `random_frames/`.
   - *CROWD frames:* with `"download_random_frames": true` (the default) and `random_frames/` empty, it downloads CROWD videos and cuts frames, filtered by the place, time-of-day and vehicle settings in `config` (see [Configuration](#configuration)).
   - *Your own images:* put `.jpg` or `.png` files in `random_frames/`; existing images are never overwritten or re-downloaded.
5. **Optional, much faster: serve the scene VLM with vLLM.** In a separate environment with [vLLM](https://github.com/vllm-project/vllm) installed:
   ```bash
   vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8011 --max-model-len 16384 --limit-mm-per-prompt '{"image": 1}' --gpu-memory-utilization 0.3
   ```
   and set `"scene_understanding_backend": "vllm"` and `"scene_understanding_prompt": "scene_compact.txt"` in `config` (the server address is `scene_understanding.vllm_url`). Verification and the occupant check then also go through the server, several questions at a time.
6. **Optional: build the three classifier checkpoints.** They are not in git; without them their steps are skipped and the VLM's answer stands. The signal-type classifier is trained on the Mapillary Vistas v2.0 training split, the lamp-state classifier on the Bosch Small Traffic Lights training split (`dataset_train_rgb.zip`, [Zenodo record 12706046](https://zenodo.org/records/12706046)), the two-wheeler classifier on the FGVD training split. Cutting the crops takes minutes to an hour; training takes minutes on a GPU:
   ```bash
   uv run python tools/train_signal_type.py extract --vistas ~/datasets/mapillary-vistas --out signal_crops.npz
   uv run python tools/train_signal_type.py train --crops signal_crops.npz --out annotation_pipeline/models/signal_type/signal_type.pt
   uv run python tools/train_light_state.py extract --zip ~/datasets/bstld/dataset_train_rgb.zip --out light_crops.npz
   uv run python tools/train_light_state.py train --crops light_crops.npz --out annotation_pipeline/models/light_state/light_state.pt
   uv run python tools/train_two_wheeler.py extract --fgvd ~/datasets/idd/IDD_FGVD --out two_wheeler_crops.npz
   uv run python tools/train_two_wheeler.py train --crops two_wheeler_crops.npz --out annotation_pipeline/models/two_wheeler/two_wheeler.pt
   ```
7. **Run** the pipeline, here on 5 frames:
   ```bash
   uv run python main.py --images 5
   ```
8. **Look at the result.** `outputs/FINAL/visualizations/` has one picture per frame like the figure above; the labels are in `outputs/COCO_FORMAT/annotations/instances_final.json` (see [Output format](#output-format)). For the high-precision copy:
   ```bash
   uv run python -m tools.quality_gate --instances outputs/COCO_FORMAT/annotations/instances_final.json
   ```
9. **Run the tests:**
   ```bash
   uv run --with pytest pytest annotation_pipeline/tests
   ```

To score your own run against human labels, or to rerun the baselines, follow [evaluation/README.md](evaluation/README.md).

## Reference

### Pipeline stages in detail

| Stage | Model | What it does |
|---|---|---|
| Frame sampling | – | Downloads CROWD videos and takes frames every `interval_seconds` (20), filtered by place, time of day, vehicle and video ID. |
| Scene understanding | Qwen3-VL-8B served by vLLM (default), Gemma 3 12B, Gemma 4 or SmolVLM2 | Lists every traffic-relevant object with a description, light state and, for signs, the exact text in its original script, its language and English meaning. The prompt is chosen in the config. An answer that repeats itself or is cut off by the token limit loses its repeats and gets one short follow-up question for the vehicles and road users in the frame; the follow-ups of a batch are asked in one call. With `scene_understanding_backend: "vllm"` the frames go to a [vLLM](https://github.com/vllm-project/vllm) server running Qwen3-VL-8B, all at once, each as its own request; this is several times faster than the 4-bit Hugging Face backend. `scene_compact.txt` asks for one compact JSON object per line (35-38% fewer answer tokens), and an answer with one broken object keeps all its other lines. |
| Ontology reasoning | `BAAI/bge-base-en-v1.5` + FAISS | Maps each object to one of the fine ontology classes (416 in `annotation_pipeline/models/ontology/traffic_ontology_v2.json`, 369 in v3) and the prompt used for grounding. A sign whose words the chosen class cannot represent becomes `guide_information_sign`, and the replaced class is kept for review. |
| Grounding | MM-Grounding-DINO large (pinned revision 0445d0a0ae5f; box threshold 0.4, text threshold 0.25); `nvidia/LocateAnything-3B` in the off-the-shelf configuration | Finds boxes for each class prompt. For LocateAnything: Names with leaked coordinate tokens (`traffic<799>`) are dropped, and fused names (`carUV` from "car" and "SUV") are matched back to the prompt name they start with. |
| Annotation | – | Links boxes to scene objects and removes slivers (under 6 px or 64 px²), implausible sizes and duplicates of the same object, keeping distant small objects such as traffic lights. Lane lines and hatched areas are taken from the surface masks instead of boxes; compact painted symbols (arrows, crossings, stop lines) stay objects. |
| Detector proposals | A YOLO26m trained on the Mapillary Vistas training labels (1,280 px; trained-detector configuration; where its weights are released is still open); in the off-the-shelf configuration YOLO11x (COCO; its rerun used YOLO26x) and `facebook/mask2former-swin-large-mapillary-vistas-panoptic` | The trained YOLO26m proposes its 24 groups, each at a threshold chosen on development images. In the off-the-shelf configuration, boxes from two street-scene detectors: YOLO26x for cars, people, vehicle traffic lights and motorcycles; the Vistas panoptic model (run at up to 1920 px, not its 384 px default) for traffic signs, trucks, buses, billboards, riders, crosswalks and manholes. Each grounding box of these groups that a detector box matches (IoU 0.5) keeps its finer label and takes the detector's box; detector boxes no grounding box matched are added with a general class, and grounding boxes of these groups that no detector confirms are dropped. Person boxes lying inside a billboard (printed people) are dropped, and so are traffic-sign, shop-sign and billboard boxes that sit in a frame corner (top or bottom 20%, reaching the outer 5% at the side, at least 3% of the frame tall), where videos carry channel logos, watermarks and titles. Proposals are cached in `outputs/detector_proposals/`; `detector_proposals.enabled` in the config turns the stage off. With `detector_proposals.extra_groups` (off by default until tested in a full run) the detectors also propose bicycles, animals and other vehicles (rickshaws, carts); these groups are add-only (a grounding box no detector confirms is kept), and verification offers an added box its group's fine classes (auto-rickshaw, cycle rickshaw, cart, ...; cow, sheep, elephant, ...). |
| Conflict check (verification) | Scene VLM | When two labels claim one box (merged duplicates, or a box of another class nested in it), the VLM sees a crop with the box drawn in red and picks the label; the box is kept, relabelled or dropped as a duplicate. Every other vehicle and road-user box is asked its class among the common ones (car, SUV, van, pickup, truck, bus, motorcycle, bicycle, pedestrian; for people also cyclist and motorcyclist), "two or more separate objects" and "not a vehicle or person"; boxes of a description that was grounded to more than one box also get every vehicle and road-user label in the frame. Every cyclist or motorcyclist box is also asked its rider type, and a rider then takes the class of the motorcycle or bicycle under it; a pedestrian box standing on a detected bicycle or motorcycle (at least 15% of the person on the vehicle, 20% of the vehicle under the person, the vehicle's top more than a fifth of the way down the person box) becomes its rider. An answer that would change a box is asked again with the options reversed and used only if both agree (small VLMs favour options by position); vehicle and person boxes are always asked in both orders, a rare subtype such as "kei car" picked in one order only gives way to the common class picked in the other, and they are dropped only when both orders reject them. A relabel is also skipped when the chosen label belongs to a neighbour lying inside the box. Sign, road-marking, roadside and temporary-object boxes are verified one by one against their own label, the classes the ontology lists as confusable with it, "several objects" and "none of these"; sign boxes are also offered shop sign, billboard, the general traffic-sign class (`unreadable_traffic_sign`, named as any other or unreadable sign) and "not a sign" (dropped), on a crop at least 200 frame pixels across; streetlight boxes are also offered "a pole without a lamp" (dropped). Every vehicle traffic-light box is asked which lamp is lit (red, yellow, green, or none visible, which gives the stateless traffic-light class), since the scene model's state was shared by every box of a described light. About 1.2 s per question. A detector box keeps its detector group (the VLM may only pick a finer class of the same group, such as taxi for a car or a light's state), and it is not dropped on a "not seen" answer when the detector was at least 0.7 sure. |
| Signal type | ResNet-18 trained on Mapillary Vistas training signal heads | Decides who each signal head is for: vehicles, pedestrians or cyclists. The VLM cannot tell at this size (median 26 px) and called most pedestrian heads vehicle lights. When the classifier is sure of another type (p >= 0.7; 0.9 for bicycle) the box moves to it and keeps the lamp the VLM read (`traffic_light_red` on a pedestrian head becomes `traffic_light_pedestrian_red`). Trained with `tools/train_signal_type.py`; the checkpoint `annotation_pipeline/models/signal_type/signal_type.pt` is not in git, and without it the step is skipped. |
| Lamp state | ResNet-18 trained on the Bosch Small Traffic Lights training split | Reads which lamp of an upright vehicle light is lit (red, yellow, green or off). The VLM called most red lamps yellow, since lit red lamps on dashcam video are often blown out to orange or white. When the classifier is at least as sure as its threshold (p >= 0.88, fitted on a held-out Bosch sequence) of another state, the box takes it (`traffic_light_yellow` -> `traffic_light_red`). Horizontal heads keep the VLM's state, since their lamp order differs between countries. Trained with `tools/train_light_state.py`; the checkpoint `annotation_pipeline/models/light_state/light_state.pt` is not in git, and without it the step is skipped. |
| Two-wheeler type | ResNet-18 trained on the FGVD training split (Indian roads) | Tells motorcycles from scooters; the VLM called most scooters motorcycles. A motorcycle or scooter box takes the other type when the classifier is at least as sure as its threshold (p >= 0.79, fitted on the FGVD validation split), before riders take their vehicle's class. Trained with `tools/train_two_wheeler.py`; the checkpoint `annotation_pipeline/models/two_wheeler/two_wheeler.pt` is not in git, and without it the step is skipped. |
| Occupant check | Scene VLM | Drivers and passengers seen through a window are boxed as pedestrians. A pedestrian box lying at least 80% inside the box of a vehicle with a cabin (car, bus, truck, auto-rickshaw, ...) is asked "a person inside a vehicle or outside?" in both option orders and dropped when both say inside (`annotation_pipeline/pipeline/occupants.py`). |
| Instance masks | SAM 2.1 Hiera Large | One mask per final box. Cones, posts and bollards are checked against their mask: boxes wider than tall are dropped, and a "cone" that does not narrow becomes `flexible_post`. Of two boxes in the same ontology group whose masks share at least 60% of the smaller mask, the smaller is dropped as a duplicate or fragment. |
| Surface segmentation | `facebook/mask2former-swin-large-mapillary-vistas-semantic` | Per-pixel labels for 26 road and roadside classes: road, sidewalk, curb, bike lane, crossings, lane markings, terrain, vegetation, barriers, bridges and more. Also checks boxes: line markings come from these masks, and a guardrail or barrier whose SAM mask lies mostly on road, sidewalk or curb is dropped. Road, sidewalk and curb boxes are dropped (these areas come from the masks), and roadside boxes need support in the masks: a bollard box is dropped when half of it is Wall or Fence or 90% is Road, a guardrail box when under 10% is Guard Rail, Barrier or Fence, a median box when under 8% is Barrier or Curb; a flexible-post box reaching the top 30% of the frame or wider than 15% of it is a pole, not a post. |
| Road perception (optional) | YOLOPv2 | Drivable area and lane lines. |
| Export | – | COCO instances, COCO-Stuff surfaces and YOLO labels from one source of truth, split by video. |
| High-precision export | `tools/quality_gate.py` | A second copy (`instances_precise.json`) keeps only boxes that pass a confidence cut-off for their group and source (a detector box grounding also found, a detector box alone, or a grounding box alone), fitted on 200 Vistas images, then a small gradient-boosted veto. The table, veto model and target come from the `quality_gate` section of the configuration: by default the gate refitted on the trained-detector configuration (`tools/*_trained_detector.json`, target 0.92), in `off_the_shelf.config` the earlier one. |
| Student | YOLO26 | Training and inference in `training/`. |

#### Output format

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

#### Ontology v3

The v2 ontology (`traffic_ontology_v2.json`) has 416 fine classes. On 1,160 Mapillary Vistas and 200 CROWD frames, 204 of them were never predicted and 130 had fewer than 10 boxes. 47 were the same object under another name or with its text in another language (`guardrail` and `guard_rail`, `bakkie` and `pickup_truck`, `stop_sign_cn` and `stop_sign`, `traffic_light_bus` and `bus_signal`, ...), signal classes mixed the device with its light state (`traffic_light_3_phase` next to `traffic_light_red`), several vehicle classes were one vehicle under local names (`matatu`, `danfo`, `dala_dala`), and some were ground areas the surface masks already label. `traffic_ontology_v3.json` keeps the fine classes and adds a level above them:

- **60 box classes** with fixed COCO ids: people (4), vehicles (13: car, van, pickup truck, minibus, bus, truck, emergency vehicle, motorcycle, bicycle, three-wheeler, pedal rickshaw, tram, cart), signs by function (12: stop, yield, speed limit, prohibitory, mandatory, priority, warning, information, direction, variable message, temporary, unreadable), signals (7: vehicle light, pedestrian, bicycle, public transport, railway, beacon, countdown), compact markings (6), roadside objects (15), temporary objects (2) and animals.
- **369 fine classes**: v2 minus the 47 duplicates, whose names, synonyms and keywords move to the kept class (and into its search text, so the search still finds it). Two kept classes that now cover several countries got a general name: `minibus` (matatu, danfo, dala dala, angkot, ...) and `bus_lane_sign`. Only classes that look the same are merged; signs that look different keep their own class even when they mean the same (Japan's triangular `stop_sign_jp`, the Korean and Japanese road-closed signs). The country is not lost: it is on the image (below). Each names its box class; the 24 ground areas, line markings and road structures (road, sidewalk, curb, lane lines, hatched areas, bridge, tunnel, ...) have none and come only from the surface masks.

The pipeline still reasons with the fine classes, and the export writes both label sets. The mapping lives in `tools/make_ontology_v3.py`, which writes the JSON (`--check` tests that the file is up to date); `tools/to_ontology_v3.py --instances <export>` converts an existing export, the full or the gated one. To let the ontology search use the v3 fine list (without the duplicates), set `ontology_reasoning.ontology_file` to `traffic_ontology_v3.json`; its search index is cached under its own name.

#### Command-line options

| Option | Meaning |
|---|---|
| `--images N` | Number of frames to process (0 = all in the input folder). |
| `--start-stage STAGE` | Resume from a stage using the cached results of the earlier ones: `scene_understanding`, `ontology_reasoning`, `grounding`, `yolopv2`, `annotation`, `semantic_verification`, `sam2`, `surface_segmentation`, `final_output`, `dataset_export`, `yolo_training`, `yolo_inference`. |
| `--no-sam-segmentation` | Skip SAM 2 instance masks. |
| `--no-yolopv2` | Skip YOLOPv2 road perception. |

#### Configuration

`config` is a JSON file with the same keys as `default.config`; `main.py` stops with a list of any keys missing from it. The main groups:

- **Stages:** `run_scene_understanding`, `run_ontology_reasoning`, `run_grounding`, `run_annotation`, `run_segmentation` (SAM 2), `run_surface_segmentation`, `run_conflict_check`, `run_signal_type`, `run_light_state`, `run_two_wheeler`, `run_occupant_check`, `run_semantic_verification`, `run_yolo_training`, `run_yolo_inference`.
- **Models:** `scene_understanding_backend` (`gemma`, `gemma4`, `qwen`, `smolvlm`, or `vllm` for Qwen served by a running vLLM server at `scene_understanding.vllm_url`) with its model ID under `scene_understanding`, `scene_understanding_prompt` (a file in `annotation_pipeline/prompts/`; `scene_compact.txt` for compact answers), `signal_type.checkpoint`, `light_state.checkpoint` and `two_wheeler.checkpoint` (optional; defaults are the `.pt` files in their folders under `annotation_pipeline/models/`), `ontology_reasoning.embedding`, `ontology_reasoning.ontology_file` (optional; default `traffic_ontology_v2.json`), `grounding.locate_anything_model_id`, `segmentation.sam2_model_id`, `surface_segmentation` (`model_id`, `max_side`, and `classes`; an empty list keeps the 26 default classes), and `detector_proposals` (`enabled`, `mode`, the detector class tables, and `extra_groups` for bicycles, animals and other vehicles).
- **Frame sampling:** `download_random_frames`, `num_images`, `interval_seconds` (20), `base_url`, `mapping` (`mapping.csv`), `local_output_root`, `delete_downloaded_videos`, and the filters `DAY_NIGHTS`, `VEHICLES`, `VIDEO_IDS` and `LOCATION_TREE` (continent → country → state → cities; use `unknown` when a country has no states):
  ```json
  "LOCATION_TREE": {
    "Asia": {"India": {"KA": ["Bengaluru"]}, "Japan": {"Tokyo": ["Tokyo"]}},
    "Europe": {"Netherlands": {"unknown": ["Eindhoven", "Tilburg", "Amsterdam"]}}
  }
  ```
  `mapping.csv` lists every CROWD locality with its videos, time of day and vehicle type; it comes from [crowd-dataset/crowd](https://github.com/crowd-dataset/crowd).
- **Pinned models and the gate:** `detector_proposals.detectors` (`trained` by default), `trained_weights` with `trained_weights_sha256`, `trained_image_size` and `trained_classes` (group -> class and score threshold); `grounding_backend` (`grounding_dino` by default) with `grounding_dino.model_id`, `revision`, `model_sha256`, `box_threshold` and `text_threshold`; `verification_skip_detector_added`; `read_sign_text` (off); `quality_gate` (table, veto model and target of the high-precision export).
- **Limits and output:** `confidence_threshold`, `max_objects_per_image`, `locate_anything_batch_size`, `gemma_batch_size`, `save_raw_outputs`, `save_visualizations`, `save_intermediate_cache`, `benchmark`, `logger_level`.

#### Repository layout

```text
main.py                         pipeline entry point (all stages)
annotation_pipeline/
  pipeline/                     scene understanding, ontology, grounding, annotation, de-duplication,
                                detector fusion, conflict check (verification), signal type, lamp state,
                                two-wheeler type, occupants, sign text, frame sampler
  models/                       VLM backends (incl. vLLM), ontology index, LocateAnything, SAM 2,
                                detector proposals, surface segmentation, crop classifiers (signal type, lamp state, two-wheeler)
  prompts/                      scene-understanding prompts
  configs/settings.py           config loading
  tests/                        unit tests (pytest)
locateanything_runtime/         LocateAnything batch runtime
training/                       YOLO26 student training, validation and inference
evaluation/                     checks against human labels; see evaluation/README.md
  vistas/ idd/ bosch/ fgvd/     ground truth and scorers per dataset
  student/                      teacher- vs human-label detector experiment
docs/results.md                 every measured result, newest first, with history
figures/                        README figures (PNG + interactive HTML) and figures/results.json
tools/
  quality_gate.py               high-precision export (fit: fit_quality_gate.py)
  quality_gate_*vistas.json     gate of the off-the-shelf configuration (the default)
  quality_gate_*_trained_detector.json
                                gate refitted on the trained-detector configuration (target 0.92)
  apply_post_steps.py           brings an older export up to date (signal type, lamp state, two-wheeler, riders, occupants)
  baseline_detectors.py         zero-shot open-vocabulary baselines (eight models)
  supervised_baselines.py       YOLO11x / YOLO26x, Mask2Former and their union as baselines
  train_signal_type.py          trains the signal-type classifier
  train_light_state.py          trains the lamp-state classifier
  train_two_wheeler.py          trains the motorcycle / scooter classifier
  crop_training.py              training loop shared by the crop classifiers
  make_ontology_v3.py           builds the v3 ontology; to_ontology_v3.py converts an export
  make_readme_examples.py       builds figures/examples.{png,html} from a run
  make_result_figures.py        builds the result figures from figures/results.json and the generated box table
  make_summary_figures.py       draws the summary figures (source map, operating points, groups) as vector files
mapping.csv                     CROWD localities and videos
```

#### Rebuilding the figures

```bash
uv run --with plotly python tools/make_readme_examples.py --frames random_frames --outputs outputs
uv run --with plotly==5.24.1 --with kaleido==0.2.1 python tools/make_result_figures.py
```

The second reads `figures/results.json`, which holds the numbers printed by the commands in [evaluation/README.md](evaluation/README.md).

## Known issues

- **Recall.** About 69% of Vistas objects of at least 24 px are found (63% on IDD). Distant streetlights, bicycles, buses and rare vehicles are missed most. By default bicycles, animals and "other vehicles" are not taken from the detectors, so only the scene VLM finds them; `detector_proposals.extra_groups` adds them (simulated on held-out Vistas: animals F1 0.23 -> 0.61, other vehicles 0.13 -> 0.42, bicycles 0.58 -> 0.68), but it is off until a full run has tested it.
- **Two-wheelers.** The two-wheeler classifier brought scooters from 31.5% to 80.9% right on FGVD, but it was trained on Indian roads only; on 100 CROWD frames from 37 countries it changed 1 of 26 two-wheelers.
- **Signs.** Shop and information boards are sometimes kept as traffic signs (IDD sign precision 35%), small real signs with a wrong class are sometimes dropped, and a real sign often gets the wrong sign class; sign text is not yet checked against human labels.
- **Grounding.** LocateAnything sometimes boxes the wrong thing (a pillar as a "flexible post", tail lights as traffic lights) and samples at temperature 0.7, so runs are not deterministic. On a machine short of memory one grounding batch once took 34 hours; the teacher runner now has a stall watchdog.
- **Scene VLM.** Qwen3-VL-8B loops in about a quarter of frames; the repeats are dropped and a follow-up question recovers most vehicles and road users, but signs and markings it never reached stay missing.
- **One description, several boxes.** A sign's text is decided once per described object; when that object's query returns several boxes, the text is attached to none of them.
- **Video overlays.** Channel logos and titles in frame corners are dropped; captions across the middle of the picture are not caught.

Older known issues and the fixes already made are listed in [docs/results.md](docs/results.md#history).

## Further reading

| Document | What is in it |
|---|---|
| [docs/results.md](docs/results.md) | Every measured result, current first, then the history of earlier checks and fixes |
| [evaluation/README.md](evaluation/README.md) | The test sets, the matching rules, and the commands behind every number |
| [evaluation/vistas/README.md](evaluation/vistas/README.md) | The Mapillary Vistas scripts (ground truth, scorer, fine labels, order ablation) |
| [evaluation/student/README.md](evaluation/student/README.md) | The teacher- vs human-label detector experiment |
| [training/README.md](training/README.md) | Training and running the YOLO26 student |

## License

MIT, see [LICENSE](LICENSE).
