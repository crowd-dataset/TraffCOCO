# TraffCOCO results

This page holds every measured result of the teacher pipeline, newest first.
The [README](../README.md) shows the headline numbers and figures;
[evaluation/README.md](../evaluation/README.md) says how each number is
reproduced. All figures are clickable: each opens an interactive version.

Unless a section says otherwise, boxes are matched to human labels by coarse
group (car, person, rider, traffic light, traffic sign, shop sign or
billboard, crosswalk, truck, bus, ...) at IoU 0.5, and regions a dataset
labels only as a group (rows of parked cars, sign backs) excuse a box lying
at least half inside them, as COCO's crowd regions do. Baselines are scored
at the score threshold that gives their best F1 on the test images
themselves, which favours them; the pipeline has no such threshold.

## Current results (2026-12-05)

Test sets:

| Set | Images | Labels | Why |
|---|---|---|---|
| Mapillary Vistas v2.0 validation, held out | 1,397 | human instance labels, about 25 groups | worldwide street images; the 1,397 of the 1,540 the full run labelled that were **not** in the 200-image sample used to fit the pipeline's detector, gate and signal thresholds (`evaluation/vistas/heldout_frames.txt`). The panoptic detector inside the pipeline was trained on Vistas, so this set is in domain for it. |
| IDD Detection validation (India) | 500 | human boxes, twelve groups | out of domain: no model of the pipeline, and none of the supervised baselines, was trained on it. IDD does not tell pedestrian and bicycle signals from vehicle lights, so they count as traffic lights. |
| Bosch Small Traffic Lights test | 300 | light boxes with the lit lamp | lamp state (red, yellow, green, off). |
| FGVD test (India) | 200 | 948 vehicles with fine type | vehicle type: car, motorcycle, scooter, auto-rickshaw, truck, bus. |
| GTSRB (speed-limit signs) | 431 | sign class | whether the VLM reads the number (robustness tests). |

The three thresholds of the rider rule and the occupant check's 80% were set
on all Vistas validation images; together they move about 300 boxes.

### Boxes against human labels

| Method | Trained on | Vistas all sizes F1 | Vistas >= 24 px P / R / F1 | IDD all sizes F1 | IDD >= 24 px P / R / F1 |
|---|---|---|---|---|---|
| Grounding DINO-B | open vocabulary | 0.337 | 65.2 / 39.0 / 0.488 | 0.397 | 45.8 / 47.3 / 0.465 |
| OWLv2-B | open vocabulary | 0.394 | 54.3 / 56.7 / 0.555 | 0.480 | 64.0 / 52.6 / 0.577 |
| YOLO-World-X | open vocabulary | 0.487 | 69.0 / 58.4 / 0.633 | 0.452 | 50.7 / 55.0 / 0.528 |
| YOLO11x | COCO | 0.414 | 80.2 / 46.5 / 0.589 | 0.462 | 58.0 / 48.9 / 0.531 |
| YOLO26x | COCO | 0.424 | 78.7 / 47.4 / 0.592 | 0.477 | 59.2 / 50.2 / 0.544 |
| Mask2Former Swin-L | Vistas | 0.529 | 73.2 / 68.2 / 0.706 | 0.541 | 71.5 / 58.4 / 0.643 |
| YOLO11x + Mask2Former (per-group NMS) | COCO, Vistas | 0.552 | 71.6 / 73.9 / 0.727 | 0.545 | 69.4 / 59.7 / 0.642 |
| YOLO26x + Mask2Former (per-group NMS) | COCO, Vistas | 0.555 | 71.5 / 74.0 / 0.727 | 0.546 | 69.9 / 59.3 / 0.641 |
| **TraffCOCO, full export** | – | **0.556** | **81.1 / 69.2 / 0.747** | **0.594** | **77.3 / 63.3 / 0.696** |
| TraffCOCO, high precision | – | 0.471 | 90.0 / 56.4 / 0.693 | 0.510 | 85.8 / 46.8 / 0.605 |

The zero-shot detectors are prompted with a few plain names per group
(`tools/baseline_detectors.py`); the two supervised ones are the detectors
the pipeline takes proposals from, run alone over every class they know
(`tools/supervised_baselines.py`). At the threshold where the merged
detectors reach the pipeline's recall, their precision is 75.6% on Vistas
(pipeline 81.1%) and 64.1% on IDD (pipeline 77.3%). The pipeline results
above were made with YOLO11x. Since 2026-12-02 the pipeline uses YOLO26x,
the newest Ultralytics detector: alone it is slightly ahead of YOLO11x,
merged with Mask2Former the two are the same, and the pipeline's proposals
built with it score F1 0.730 on held-out Vistas (YOLO11x 0.731) and 0.619
on IDD (0.611).

**The full pipeline with YOLO26x** (2026-12-05). The run changed nothing but the
detector proposals. It started from the annotation stage on the saved scene answers
and grounding, on the same 1,361 held-out Vistas images and 500 IDD frames as the
detector-off ablation. Scores against the reported (YOLO11x) output, paired
bootstrap:

| | Vistas all sizes F1 | Vistas >= 24 px P / R / F1 | IDD all sizes F1 | IDD >= 24 px P / R / F1 |
|---|---|---|---|---|
| Reported (YOLO11x) | 0.557 | 81.1 / 69.3 / 0.747 | 0.594 | 77.3 / 63.3 / 0.696 |
| Rerun with YOLO26x | 0.561 | 80.8 / 69.6 / 0.748 | 0.599 | 77.9 / 63.7 / 0.701 |

- **Size of the differences:** +0.000 [-0.002, +0.003] on Vistas and +0.005
  [-0.003, +0.012] on IDD for objects >= 24 px. Two runs with the same detector
  differ by about as much (0.003 F1 on 95 Vistas images).
- **The one clear change** is IDD traffic lights: precision goes from 21% to 32%
  and recall from 47% to 60%.
- **Where the reported numbers stand:** they hold for the released pipeline.

**Where the boxes come from** (`evaluation/provenance.py`, objects >= 24 px).
The detector proposals alone (as the reported runs made them) already reach
most of the pipeline's boxes; what fusion and verification add is larger
where the detectors are outside their training data:

| | Vistas held-out | IDD |
|---|---|---|
| Detector proposals alone, P / R / F1 | 79.6 / 67.5 / 0.731 | 62.8 / 59.5 / 0.611 |
| Pipeline, P / R / F1 | 81.1 / 69.2 / 0.747 | 77.3 / 63.3 / 0.696 |
| Wrong proposals removed by fusion and verification | 25% | 61% |
| Right proposals removed | 3.3% | 5.5% |
| Right pipeline boxes that no proposal has (VLM path) | 5.6% | 11.2% |
| Labelled objects that neither finds | 28% | 33% |

**Box tightness** (2026-12-05, `evaluation/box_tightness.py`; scorer option `IOU_THR`). Objects >= 24 px, 1,361 Vistas held-out and 500 IDD frames, baselines at their best-F1 threshold at IoU 0.5 (re-picking it at 0.75 changes their F1 by at most 0.010):

| Method | Vistas F1 @0.5 / @0.75 / mean IoU | IDD F1 @0.5 / @0.75 / mean IoU |
|---|---|---|
| TraffCOCO teacher | 0.747 / 0.663 / 0.879 | 0.696 / 0.521 / 0.825 |
| YOLO11x + Mask2Former | 0.727 / 0.633 / 0.857 | 0.642 / 0.459 / 0.810 |
| Mask2Former | 0.706 / 0.590 / 0.851 | 0.643 / 0.431 / 0.799 |
| YOLO11x | 0.588 / 0.539 / 0.896 | 0.531 / 0.412 / 0.832 |
| YOLO-World | 0.632 / 0.578 / 0.892 | 0.528 / 0.425 / 0.844 |
| OWLv2 | 0.554 / 0.438 / 0.829 | 0.577 / 0.410 / 0.808 |

The teacher stays ahead at the stricter IoU. Mean IoU counts only pairs matched at 0.5 (streetlights left out), so models that match fewer, easier objects score higher on it; read it with F1. Teacher boxes from detector proposals have mean IoU 0.882 on Vistas and 0.823 on IDD, boxes from the VLM path 0.817 and 0.837.

**Without the detectors** (detector-off ablation, 2026-12-03). The pipeline
was run again on the same frames from the annotation stage with
`detector_proposals.enabled` set to false. It reused the saved scene answers
and grounding, so only the scene VLM and LocateAnything propose boxes;
verification and the specialist steps are unchanged. The same rerun with the
detectors on reproduces the reported output: F1 0.752 against 0.755 on 95
Vistas images (1,047 against 1,050 matched boxes), and 35 of the 37 boxes on
10 IDD frames (the occupant check removes the other two). Vistas uses 1,361 of
the 1,397 held-out images; the other 36 have no saved grounding.

| Boxes from | Vistas all sizes F1 | Vistas >= 24 px P / R / F1 | IDD all sizes F1 | IDD >= 24 px P / R / F1 |
|---|---|---|---|---|
| Detector proposals alone | 0.538 | 79.6 / 67.6 / 0.731 | 0.529 | 62.8 / 59.5 / 0.611 |
| VLM path alone (detectors off) | 0.365 | 78.1 / 46.0 / 0.579 | 0.475 | 76.4 / 49.2 / 0.598 |
| Both (the pipeline) | 0.557 | 81.1 / 69.3 / 0.747 | 0.594 | 77.3 / 63.3 / 0.696 |

Paired bootstrap, 2,000 resamples, objects >= 24 px. Over the proposals, the
pipeline gains +0.017 [+0.013, +0.020] on Vistas and +0.085 [+0.074, +0.097]
on IDD. Over the VLM path it gains +0.168 [+0.159, +0.177] and +0.098
[+0.082, +0.114]. It is ahead in every resample. Over all sizes the gains are
+0.019, +0.065, +0.192 and +0.119, again ahead in every resample.

- **On IDD**, the VLM path alone is about as good as the detector proposals,
  at far higher precision (76% against 63%; persons 80% against 32%). It is
  ahead of all three zero-shot detectors and YOLO11x, and behind only
  Mask2Former.
- **On Vistas**, where Mask2Former is in domain, the detectors carry most of
  the score. The VLM path is ahead of Grounding DINO and OWLv2, and behind
  YOLO-World and YOLO11x. It loses most recall on shop signs (10% against 62%)
  and crosswalks (3% against 57%), which Mask2Former segments and the VLM
  rarely names.
- **Only the VLM path finds** bicycles, animals and "other vehicles" (IDD),
  and streetlights and pedestrian and bicycle signals (Vistas). It finds them
  about as often as the full pipeline.
- **In short**, the two paths find different objects, and the VLM path is
  worth most where the detectors are out of domain, as on the CROWD frames.

[![precision and recall](../figures/precision_recall.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/TraffCOCO/blob/main/figures/precision_recall.html)

**Confidence intervals.** Resampling the test images 2,000 times and scoring
every method on the same resamples (`evaluation/bootstrap_ci.py`): the full
export's F1 for objects of at least 24 px is 0.747 [0.740, 0.754] on Vistas
and 0.696 [0.681, 0.712] on IDD (95% intervals). Its lead over the merged
detectors is +0.020 [+0.015, +0.025] on Vistas and +0.054 [+0.039, +0.068]
on IDD, and it is ahead in every resample. Over all sizes the lead on Vistas
shrinks to +0.004 [+0.000, +0.007] (ahead in 97.5% of resamples) and stays
+0.049 on IDD.

**Per group.** The pipeline is most ahead where the VLM check removes
confusions the detectors make (cars, people, motorcycles, traffic lights)
and on the signal types no detector has. It is behind on recall for
streetlights (its boxes cover the whole lamp post, and the lamp check drops
posts whose distant heads the panoptic model missed), bicycles, buses and
rare vehicles: bicycles, animals and "other vehicles" are not taken from the
detectors, so only the scene VLM finds them. On IDD it is behind on traffic
signs (precision 35%) and lights (21%), which IDD labels sparsely (43 lights
and 199 signs in 500 frames); about a third of the unmatched light boxes are
real lights IDD did not label, and most unmatched sign boxes are shop and
information boards.

[![per group](../figures/per_group.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/TraffCOCO/blob/main/figures/per_group.html)

### Mask quality against human masks (2026-12-05)

Every exported mask is compared with the human instance mask of Mapillary Vistas, for all boxes the scorer matches to a labelled object on the 1,361 held-out images of the reported run (`evaluation/vistas/mask_quality.py`; Spark `~/traffcoco-c1-masks-2026-12-05/`, `run.sh`). Streetlights are left out of the totals: Vistas outlines only the lamp head. Intervals are 95%, from 2,000 resamples of images.

| Objects | Pairs | Mean mask IoU | Median | At least 0.5 | At least 0.75 | Mean box IoU |
|---|---|---|---|---|---|---|
| At least 24 px | 13,530 | 0.831 [0.828, 0.834] | 0.879 | 95.8% | 81.1% | 0.878 |
| All sizes | 20,705 | 0.784 [0.781, 0.787] | 0.828 | 93.1% | 68.3% | 0.845 |

- **Per group, at least 24 px:** bus 0.889, traffic sign 0.881, truck 0.868, manhole 0.862, car 0.861, traffic light 0.836, shop sign 0.832, person 0.779, motorcycle 0.728, bicycle 0.675, rider 0.661, crosswalk 0.463.
- **Masks follow their boxes:** mean 0.881 where the box IoU is at least 0.9, 0.594 where it is 0.5 to 0.6. Only 32% of masks beat their own box IoU; 97.3% of the human mask lies inside the pipeline's box on average.
- **By box source:** grounded object with a detector's box 0.864; detector-only boxes 0.791 (Mask2Former) and 0.786 (YOLO26x); grounding only 0.791. Every mask is SAM 2.1's.
- **Crosswalks measure a labelling difference:** the human mask is the whole crossing, the exported mask covers the painted bands (90% of it lies inside the human mask and covers 54% of it). Without crosswalks the means are 0.841 and 0.792.
- **Open:** rider masks are larger than the human ones (they seem to take in part of the vehicle), and exported masks sit about 0.4 px lower and 0.25 px further right than the human ones (aligning them would add at most 0.01).
- **Checks:** the pairs equal the scorer's true positives (13,730 and 21,514, streetlights included); a human mask compared with itself through the same resize and mask format gives exactly 1.000; a second count from `pairs.csv` gives the same means.
- **Still to run (GPU, about an hour):** SAM 2.1 prompted with the human box as an upper bound, and Mask2Former's own masks, on the same objects (`--objects pairs.csv`).


### Student: teacher labels against human labels (2026-12-04)

The same detector, YOLO26m at 1,280 px (up to 80 epochs, batch 8, early stop
after 25 epochs without improvement, seed 0), was trained twice on the same
2,000 Vistas **training** images. One copy learned from the teacher's labels
(45,724 boxes) and one from the human Vistas labels. Both were scored like the
baselines, at their best-F1 score threshold
(`evaluation/student/`, `evaluation/bootstrap_ci.py`):

| Trained on | Vistas all sizes F1 | Vistas >= 24 px P / R / F1 | IDD all sizes F1 | IDD >= 24 px P / R / F1 |
|---|---|---|---|---|
| Human labels | 0.590 | 81.6 / 74.2 / 0.777 | 0.570 | 72.5 / 62.4 / 0.671 |
| Teacher labels | 0.562 | 81.0 / 69.3 / 0.747 | 0.543 | 73.2 / 56.1 / 0.635 |
| The teacher itself | 0.556 | 81.1 / 69.2 / 0.747 | 0.594 | 77.3 / 63.3 / 0.696 |

- **On Vistas, the teacher-label student scores as well as the teacher:** F1
  0.747 for objects >= 24 px (difference -0.000 [-0.006, +0.005]), and
  slightly better over all sizes (+0.006 [+0.002, +0.010]). It reaches 96% of
  the human-label student's F1 (-0.030 [-0.035, -0.025]), even though the
  human labels come from the same dataset as the test images.
- **On IDD**, where neither student is in domain, it reaches 95% of the
  human-label student (-0.036 [-0.047, -0.023]) and stays below the teacher
  (-0.061 [-0.076, -0.046]).
- **The gap is mostly recall** in groups that the teacher labels sparsely on
  the training images:
  - other vehicles on IDD: recall 2% against 25%;
  - streetlights on Vistas: 29% against 61%;
  - pedestrian signals on Vistas: 43% against 69%.

  On Vistas the two students are within three points on cars, people and
  traffic signs.
- **Training:** the teacher-label student stopped early at epoch 66 (best
  epoch 41); the human-label student ran all 80 epochs.

### Qualitative comparison

The pipeline (left) and the merged supervised detectors (right) on the same
frames, every box coloured by its verdict: green matches a labelled object,
red is false, thin yellow is a labelled object the method missed (objects of
at least 24 px). The first two rows of each are drawn at random; the last
row is the frame where the pipeline is furthest behind
(`evaluation/compare_figure.py`). In the IDD failure case most "false"
boxes are people behind a fence that IDD did not label; in the Vistas one
both methods keep one box over the whole frame (a panoptic segment in
several pieces; 22 of the pipeline's 3,257 false boxes on the held-out
images are such boxes).

[![IDD comparison](../figures/idd_compare.jpg)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/TraffCOCO/blob/main/figures/idd_compare.html)

[![Vistas comparison](../figures/vistas_compare.jpg)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/TraffCOCO/blob/main/figures/vistas_compare.html)

### Fine labels

| Check (test set, matched boxes) | Scene VLM alone | With the specialist step |
|---|---|---|
| Signal for vehicles, pedestrians or cyclists (Vistas, 2,696) | 81.5% | 92.1% (signal-type classifier) |
| Pedestrian, cyclist or motorcyclist (Vistas, 2,971) | 92.6% | 95.2% (rider rule, occupant check) |
| Direction, parking, temporary or other sign (Vistas, 1,751) | 90.3% | 90.3% (no specialist) |
| Billboard or shop sign (Vistas, 2,559; Vistas itself is loose here) | 77.2% | 77.2% |
| Truck or trailer (Vistas, 229) | 99.1% | 99.1% |
| Lit lamp: red, yellow, green or off (Bosch, lights given a state) | 79.4% of 281 | 99.4% of 318 (lamp-state classifier) |
| Vehicle type (FGVD, 804 found vehicles) | 81.7% | 92.0% (two-wheeler classifier) |

Of the 518 Vistas pedestrian heads matched by a signal box, the pipeline
called 73 pedestrian signals before the signal-type classifier and 415 (80%)
after; 85% of the 490 boxes it now calls pedestrian signals are pedestrian
heads. The occupant check raises person precision from 84.9% to 89.2% at the
same recall.

[![fine labels](../figures/fine_labels.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/TraffCOCO/blob/main/figures/fine_labels.html)

**Lamp state (Bosch).** The pipeline's vehicle-light boxes are matched to
the Bosch lights at IoU 0.5 (`evaluation/bosch/light_state.py`, 326
matched). The scene VLM read green lamps well but called most red lamps
yellow or gave no state: lit red lamps on dashcam video are often blown out
to orange or white. The lamp-state classifier (trained on the Bosch
*training* split) fixes this:

| Bosch state | Lights | VLM: right / wrong / none | With the classifier: right / wrong / none |
|---|---|---|---|
| Red | 136 | 39 / 58 / 39 | 128 / 2 / 6 |
| Green | 180 | 176 / 0 / 4 | 178 / 0 / 2 |
| Yellow | 8 | 8 / 0 / 0 | 8 / 0 / 0 |
| Off | 2 | 0 / 0 / 2 | 2 / 0 / 0 |

Training and test frames come from the same cameras and roads (California),
so this is an in-domain number. On 100 held-out CROWD frames from 37
countries the classifier changed 2 of 50 upright light boxes (an unlit head
to "off" and an unread red head to "red"), both right. Bosch labels only
lights facing the camera, so detection is scored loosely here: 60% of the
Bosch lights are boxed, and most unmatched boxes are heads seen from the
side or back.

**Vehicle type (FGVD).** Each of the 948 FGVD vehicles is matched to the
pipeline's vehicle box of highest IoU (at least 0.5), whatever its class
(`evaluation/fgvd/vehicle_type.py`). 85% are found. The scene VLM called most
scooters motorcycles; the two-wheeler classifier (a ResNet-18 trained on the
FGVD *training* split, threshold fitted on its validation split) raises the
share of found vehicles with the right type from 81.7% to 92.0%:

| FGVD type | Found | VLM alone | With the two-wheeler classifier |
|---|---|---|---|
| Car | 248 | 99.6% | 99.6% |
| Motorcycle | 187 | 95.7% | 93.0% |
| Scooter | 178 | 31.5% (119 called motorcycle) | 80.9% (31 called motorcycle) |
| Auto-rickshaw | 118 | 93.2% | 93.2% |
| Truck | 38 | 94.7% | 94.7% |
| Bus | 29 | 100% | 100% |

Training and test frames are both from Indian roads. On the 100 held-out
CROWD frames from 37 countries it changed 1 of 26 two-wheelers (a
step-through scooter that had been called a motorcycle).

### Verification: does asking twice help?

Every change the VLM makes to a box is asked in both option orders. Replaying
the stored answers of 5,392 two-order questions on 1,000 Vistas validation
images (boxes of at least 24 px, `evaluation/vistas/order_ablation.py`): the
two orders disagree on 13% of questions, and where they disagree between two
listed classes the answer is the option shown *later* 67% of the time. Acting
on one order alone leaves the share of right boxes where it was with no
verification (77.1% vs 77.2%); changing a box only when both orders agree
gives 77.4%; combining agreement with the detector's evidence (a box keeps
its detector group and is not dropped when the detector was confident)
gives 80.6%, with 83% of the 1,775 changes right.

| Question kind (questions) | No verification | First order | Reversed | Both agree | Pipeline rule |
|---|---|---|---|---|---|
| Vehicle or person (1,703) | 83.0 | 83.8 | 82.3 | 83.6 | 84.4 |
| Sign or streetlight (1,598) | 56.4 | 56.8 | 58.1 | 56.7 | 63.6 |
| Detector-only box (1,554) | 95.5 | 93.7 | 93.8 | 94.7 | 95.6 |
| Traffic light (537) | 68.0 | 68.3 | 68.9 | 69.6 | 76.0 |
| **All (5,392)** | **77.2** | **77.1** | **77.1** | **77.4** | **80.6** |

### Does the VLM look at the object? (robustness tests, 2026-12-02)

A reviewer may ask whether the scene VLM reads the pixels or answers from
what a street usually holds. `evaluation/verifier_replay.py` asks the logged
verification questions of the held-out runs again (same crop, options, both
orders and decision rule as the pipeline), with the image or prompt changed,
and scores the answers against the human labels: a real object is right when
kept in its group, a box with no human label is right when dropped (on IDD
some of those are real objects IDD does not label). Without a change the
replay gives the run's answers (Bosch lamp state: 79.4% right, as in the
run). Qwen3-VL-8B, 400 questions of each kind at most:

| Change | Vistas: real kept / false dropped | IDD: real kept / false dropped | Answers as in the run (IDD) |
|---|---|---|---|
| none | 86.2% / 19.9% | 81.8% / 40.3% | 100% |
| prompt says "taken in India" | – | 82.1% / 39.4% | 96% |
| prompt says "taken in Germany" | – | 82.1% / 39.0% | 93% |
| prompt says "taken in the United States" | – | 81.6% / 41.5% | 94% |
| box content mirrored | 85.7% / 18.7% | 82.5% / 40.1% | 86% |
| box content blurred | 32.3% / 66.9% | 21.8% / 71.0% | 20% |
| whole frame grey | 84.0% / 22.1% | – | – |

- **A stated country changes nothing:** the VLM is not told where a frame is
  from, and telling it a wrong country moves no score by more than 1.5
  points. Its answers come from the image, not from a regional prior.
- **Blurring only the object breaks it:** with the surroundings sharp and
  the object blurred, real objects are kept 22-32% of the time instead of
  82-86%. The answers depend on the object's own pixels, not on context.

**Colour** (Bosch, 374 labelled vehicle lights): with red and green swapped
in the image, 95% of red and green lamps are read as the swapped colour
(right for the original label 0.6%). In grey the VLM gives a state for 38%
of lights instead of 88%, and those are 93% right (from the lit lamp's
position).

**Text** (`evaluation/text_probe.py`, 431 GTSRB speed-limit signs, number
erased and drawn again): the limit is read in both option orders for 93.7%
of the photographed signs, 100% when the same number is redrawn, and 100%
when another limit is drawn; the erased limit is never named. Mirrored signs
are still read 73% of the time. (Redrawn digits are sharper than the
photographed ones.)

**Driving VLM.** Qwen-Drive-1.0-4B (Qwen's driving VLM, September 2026, VQA
mode) in place of Qwen3-VL-8B on the same questions and images:

| Test | Qwen3-VL-8B | Qwen-Drive-1.0-4B |
|---|---|---|
| Vistas: real kept / false dropped / right | 86.2% / 19.9% / 69.2% | 89.3% / 12.9% / 69.7% |
| IDD: real kept / false dropped / right | 81.8% / 40.3% / 62.8% | 84.6% / 20.4% / 55.2% |
| IDD, prompt says "taken in Germany": right | 62.4% | 55.4% |
| Bosch lamp state: right of given (state given) | 79.4% (88.2%) | 67.0% (94.9%) |
| Bosch, red and green swapped: read as the swapped colour | 95.0% | 79.1% |
| GTSRB limit read: original / other number drawn / mirrored | 93.7% / 100% / 73.3% | 94.7% / 100% / 67.3% |

The driving model keeps more real objects but rejects half as many wrong
boxes on IDD, and reads lamp states worse; on Vistas the two are level. It
is the weaker verifier for the pipeline. It shows the same behaviour in the
robustness tests: a stated country changes nothing, swapped colours are
read as shown, and a redrawn limit is read, never the erased one.

### Tested and not adopted

- **Mask2Former lamp heads as streetlights.** Adding the panoptic model's
  lamp heads that no streetlight box holds lifts streetlight recall on Vistas
  from 25% to 61%, but F1 only from 0.748 to 0.754 at lower precision, and
  the boxes would be heads only while the pipeline boxes whole lamp posts.
- **Splitting huge panoptic boxes.** Only 22 of the 3,257 false boxes on the
  held-out Vistas images cover more than a quarter of the frame.
- **Detector proposals for bicycles, animals and other vehicles**
  (implemented 2026-12-02 behind `detector_proposals.extra_groups`, off by
  default until a full run has tested it). The pipeline takes no detector boxes for these
  groups, so only the scene VLM finds them. Simulated on the existing runs
  by adding Mask2Former and YOLO11x boxes of these groups (confidence >= 0.7)
  that no teacher box covers, without the verification step (so precision
  is a lower bound), objects of at least 24 px:

  | Group | Vistas F1 now -> with proposals | IDD F1 now -> with proposals |
  |---|---|---|
  | Bicycle | 0.576 -> 0.679 (recall 46% -> 69%) | 0.600 -> 0.625 |
  | Animal | 0.231 -> 0.605 (recall 16% -> 68%) | 0.267 -> 0.500 |
  | Other vehicle | 0.134 -> 0.418 (recall 7.5% -> 35%) | 0.562 -> 0.639 |
  | All groups | 0.747 -> 0.749 | 0.696 -> 0.701 |

  As implemented, these groups are fused add-only (a teacher box no detector
  confirms is kept, unlike the groups in replace mode). An added box gets a
  general class ("Other Vehicle" -> auto-rickshaw, "Ground Animal" -> other
  animal, "Wheeled Slow" -> handcart), and verification offers it its
  group's fine classes (auto-rickshaw, cycle rickshaw, electric tempo,
  handcart, bullock or donkey cart; cow, sheep, camel, elephant, kangaroo,
  other animal) plus a few common movers. The confidence threshold (0.7)
  is the one the pipeline uses for trucks and buses.

## History

Earlier checks, kept as they were measured. Numbers here describe the
pipeline version of their date; the section above supersedes them where they
overlap (in particular, the Vistas tables below used the 1,540 or 200 images
before the tuning images were taken out).

**Pilot.** The full chain runs end to end on an NVIDIA DGX Spark (GB10). On the six frames in the figure, a box-by-box check by eye found 60 of 69 decidable boxes correct (87%; 17 more boxes were too small or blurred to judge, 86 in all). An earlier run without the mask and VLM conflict checks scored 56 of 74 (76%).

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
