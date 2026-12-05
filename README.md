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

- **What.** A dataset of labelled traffic scenes from all over the world. [CROWD](https://github.com/crowd-dataset/crowd) has 84,038 dashcam videos from 10,735 places in 238 countries; one frame every 20 seconds gives 15 to 18 million frames. Labels are COCO-compatible boxes and masks over a 416-class traffic ontology, plus light states and sign text.
- **How.** Nobody can hand-label millions of frames, so the labels are made by a *teacher*: a chain of open AI models that look at each frame, find and box every traffic object, check their own answers and fix what they get wrong. The teacher is slow (about 1.5 minutes per frame), so a fast *student* detector is trained on its labels to label the full set.
- **How good.** Against labels drawn by people, the teacher's boxes are right 81% of the time on worldwide street images (Mapillary Vistas) and 77% on Indian roads (IDD), and it finds 69% and 63% of the objects. It beats every detector it was compared with, including the ones it is built from. Its fine labels (light state, who a signal is for, scooter or motorcycle, ...) are 92-99% right where people have labelled them.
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
| **Grounding** | Turning a name ("red octagonal stop sign") into a box in the image. Done by LocateAnything-3B. |
| **Ontology** | The list of 416 *fine classes* the teacher can use (`traffic_ontology_v2.json`), from `car` and `matatu` to `traffic_light_pedestrian_red` and `speed_limit_sign`. The export also groups them into 60 *box classes* (v3) for training detectors. |
| **Coarse group** | What the scores compare: about 25 broad groups such as car, person, rider, traffic light, traffic sign. Public datasets label these, but not the fine classes. |
| **Detector proposals** | Boxes from two ordinary street-scene detectors (YOLO26x, Mask2Former trained on Mapillary Vistas) that the teacher fuses with its own. |
| **Verification** | After boxing, the VLM is asked about each box again on a cropped view ("is this a car, a van, a truck, or not a vehicle?"). Every question is asked twice with the answer options in opposite orders, and a box is changed only when both answers agree, because small VLMs tend to favour an option by its position. |
| **Specialists** | Three small image classifiers that settle what the VLM cannot see at dashcam resolution: who a signal head is for, which lamp is lit, and motorcycle or scooter. Plus two rules: a person on a two-wheeler is its rider, and a person inside a vehicle is not a pedestrian. |
| **Full / high-precision export** | Every run writes all its boxes (*full export*), and a second copy that keeps only boxes the teacher is confident about (*high-precision export*, about 90% right, fewer objects). |
| **IoU** | Intersection over union: how much two boxes overlap, from 0 (not at all) to 1 (identical). 0.5 is the usual bar for "same object". |
| **Precision, recall, F1** | Precision: share of the teacher's boxes that match a human box. Recall: share of human boxes the teacher found. F1: their harmonic mean. |
| **Held-out** | Images that were not used to build or tune anything they are tested with, so the score is fair. |
| **Baseline** | Another method run on the same images for comparison. |
| **>= 24 px** | Only objects at least 24 pixels across (on their shorter side) are scored. Many human-labelled objects are only a few pixels, which no method finds; both numbers are reported. |

## How it works

Each frame goes through these steps (`main.py`):

1. **Describe.** A VLM lists every traffic-related object in the frame, with a short description, the light state of traffic lights, and for signs the exact text, its language and its English meaning.
2. **Name.** Each object is matched to the closest of the 416 ontology classes (a text search with BGE embeddings and FAISS).
3. **Box.** LocateAnything-3B draws a box for each named object.
4. **Fuse with detectors.** YOLO26x and a Mask2Former model trained on Mapillary Vistas propose boxes for cars, people, signs, lights, trucks, buses and a few more. Where a detector agrees with the teacher, the detector's tighter box is kept with the teacher's finer label; detector boxes the teacher missed are added; teacher boxes of these groups that no detector confirms are dropped.
5. **Verify.** The VLM is asked about each box on a crop, in two option orders (see [Key terms](#key-terms)), and may relabel or drop it.
6. **Specialists.** Classifiers decide who each signal head is for (Vistas-trained), which lamp is lit (Bosch-trained) and motorcycle or scooter (FGVD-trained); rules turn people on two-wheelers into riders and drop people seen inside vehicles.
7. **Masks and surfaces.** SAM 2.1 draws a mask for every box, and a Mask2Former model labels the road surface per pixel (road, sidewalk, curb, bike lane, crossings, markings, ...). Both are also used to drop implausible boxes.
8. **Export.** COCO and YOLO files, split by video, in a full and a high-precision copy.

```mermaid
flowchart LR
    F[CROWD frame<br/>every 20 s] --> S[1 Describe<br/>scene VLM]
    S --> O[2 Name<br/>416-class ontology]
    O --> G[3 Box<br/>LocateAnything-3B]
    G --> D[4 Fuse<br/>YOLO26x +<br/>Mask2Former]
    D --> V[5 Verify<br/>VLM per box,<br/>two option orders]
    V --> X[6 Specialists<br/>signal type, lamp state,<br/>two-wheeler, riders, occupants]
    X --> M[7 SAM 2.1 masks]
    F --> R[7 Surface<br/>segmentation]
    M --> E[8 Export<br/>full + high precision]
    R --> E
    E --> T[Student<br/>YOLO26]
```

The teacher is then checked against human labels on four public datasets (next section; how in [evaluation/README.md](evaluation/README.md)). Each step is described in detail under [Reference](#pipeline-stages-in-detail).

## Results

*Measured 29 November to 5 December 2026. Every number below, with how it was made and its history, is in [docs/results.md](docs/results.md).*

**How to read the numbers.** The teacher's boxes are compared with boxes that **people drew** on public datasets. A box counts as right when it has the same coarse group (car, person, rider, traffic light, traffic sign, billboard, crosswalk, ...) as a human box and overlaps it by IoU 0.5 or more. *Precision* is the share of the teacher's boxes that are right, *recall* the share of the human boxes the teacher found, and *F1* combines both (higher is better; 1.0 is perfect). Six other detectors are scored the same way. Each of them is given the score threshold that gives its best F1 on the test images themselves, which favours them; the teacher gets no such help. See [Key terms](#key-terms) for the words used here.

| Test set | What it tests | Precision | Recall | F1 | Best baseline F1 |
|---|---|---|---|---|---|
| Mapillary Vistas, 1,397 held-out images (worldwide) | boxes, objects >= 24 px | **81.1%** | **69.2%** | **0.747** | 0.727 (YOLO11x + Mask2Former, trained on Vistas) |
| IDD, 500 frames (India; no part of the pipeline trained on it) | boxes, objects >= 24 px | **77.3%** | **63.3%** | **0.696** | 0.643 (Mask2Former) |
| Same, high-precision export | boxes, objects >= 24 px | 90.0% / 85.8% | 56.4% / 46.8% | 0.693 / 0.605 | – |

- **The teacher beats the detectors it is built on**, on their own training domain (Vistas, +0.020 F1) and by more out of domain (IDD, +0.054 F1). Both leads hold in every one of 2,000 paired bootstrap resamples of the images (95% intervals: +0.015 to +0.025 and +0.039 to +0.068).
- **At the same recall it is far more precise:** where the merged detectors reach the teacher's recall, their precision is 75.6% on Vistas (teacher 81.1%) and 64.1% on IDD (teacher 77.3%).
- **Where the gain comes from:** the detector proposals alone reach F1 0.731 on Vistas and 0.611 on IDD. Verification removes 25% (Vistas) and 61% (IDD) of the wrong detector boxes while losing 3–6% of the right ones, and 6–11% of the teacher's right boxes come from the VLM path alone. So the VLM adds little where the detector was trained (Vistas) and much where it was not (IDD). Details in [docs/results.md](docs/results.md).
- **Without the detectors** (detector-off ablation), the VLM path alone:
  - **IDD:** F1 0.598, close to the detector proposals (0.611) and at much higher precision (76% against 63%).
  - **Vistas:** F1 0.579, well behind the proposals (0.731); Mask2Former was trained on Vistas.
  - **Together:** the two are best on both sets (0.747 and 0.696), ahead in every bootstrap resample. The VLM path matters most where the detectors are out of domain. Details in [docs/results.md](docs/results.md).
- **Student:**
  - **Setup:** YOLO26m trained on the teacher's labels of 2,000 Vistas training images.
  - **Vistas:** F1 0.747, the same as the teacher, against 0.777 for the same detector trained on human labels.
  - **IDD:** 0.635 against 0.671.
  - **Where it falls short:** mostly recall on groups the teacher labels sparsely (streetlights, pedestrian signals, other vehicles).
- **Detector version:**
  - These results were made with YOLO11x; the pipeline now uses YOLO26x.
  - A full rerun with YOLO26x scores the same: F1 0.748 on Vistas and 0.701 on IDD, against 0.747 and 0.696.
  - It finds traffic lights on IDD better: precision 32% against 21%, recall 60% against 47%.
- **The VLM reads the object, not the setting:** telling it a wrong country changes nothing; swapping red and green in the image makes it read 95% of lamps as the swapped colour; a speed-limit sign with another number drawn on it is read as the new number every time; and blurring only the object drops real objects kept from 82–86% to 22–32%. Qwen-Drive-1.0-4B, a driving VLM, is the weaker verifier (it rejects half as many wrong boxes). Details in [docs/results.md](docs/results.md).
- **All object sizes:** many labelled Vistas objects are a few pixels across, so recall over all sizes is lower: F1 0.556 on Vistas (precision 77.6%, recall 43.3%) and 0.594 on IDD.

[![F1 of the pipeline and baselines](figures/baselines_f1.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/TraffCOCO/blob/main/figures/baselines_f1.html)

[![precision and recall](figures/precision_recall.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/TraffCOCO/blob/main/figures/precision_recall.html)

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

*As of 5 December 2026.*

| Part | State |
|---|---|
| Teacher pipeline, end to end | **Done.** Runs on an NVIDIA DGX Spark (GB10), about 2.5 h per 100 frames with the scene VLM served by vLLM. |
| Checks against human labels (Vistas, IDD, Bosch, FGVD), six baselines, bootstrap intervals | **Done** (results above). |
| Specialist steps (signal type, lamp state, two-wheeler type, riders, occupants) | **Done**, each measured against human labels (the three classifiers on data they were not fitted on). |
| Student experiment: YOLO26m trained on teacher labels vs on human labels, same 2,000 Vistas training images | **Done** (4 December): F1 0.747 vs 0.777 on Vistas, 0.635 vs 0.671 on IDD; the teacher itself 0.747 and 0.696. Details in [docs/results.md](docs/results.md). |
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
| Scene understanding | Gemma 3 12B (default), Gemma 4, Qwen3-VL-8B or SmolVLM2 | Lists every traffic-relevant object with a description, light state and, for signs, the exact text in its original script, its language and English meaning. The prompt is chosen in the config. An answer that repeats itself or is cut off by the token limit loses its repeats and gets one short follow-up question for the vehicles and road users in the frame; the follow-ups of a batch are asked in one call. With `scene_understanding_backend: "vllm"` the frames go to a [vLLM](https://github.com/vllm-project/vllm) server running Qwen3-VL-8B, all at once, each as its own request; this is several times faster than the 4-bit Hugging Face backend. `scene_compact.txt` asks for one compact JSON object per line (35-38% fewer answer tokens), and an answer with one broken object keeps all its other lines. |
| Ontology reasoning | `BAAI/bge-base-en-v1.5` + FAISS | Maps each object to one of the fine ontology classes (416 in `annotation_pipeline/models/ontology/traffic_ontology_v2.json`, 369 in v3) and the prompt used for grounding. A sign whose words the chosen class cannot represent becomes `guide_information_sign`, and the replaced class is kept for review. |
| Grounding | `nvidia/LocateAnything-3B` | Finds boxes for each class prompt. Names with leaked coordinate tokens (`traffic<799>`) are dropped, and fused names (`carUV` from "car" and "SUV") are matched back to the prompt name they start with. |
| Annotation | – | Links boxes to scene objects and removes slivers (under 6 px or 64 px²), implausible sizes and duplicates of the same object, keeping distant small objects such as traffic lights. Lane lines and hatched areas are taken from the surface masks instead of boxes; compact painted symbols (arrows, crossings, stop lines) stay objects. |
| Detector proposals | YOLO26x (COCO; YOLO11x until 2026-12-02) and `facebook/mask2former-swin-large-mapillary-vistas-panoptic` | Boxes from two street-scene detectors: YOLO26x for cars, people, vehicle traffic lights and motorcycles; the Vistas panoptic model (run at up to 1920 px, not its 384 px default) for traffic signs, trucks, buses, billboards, riders, crosswalks and manholes. Each grounding box of these groups that a detector box matches (IoU 0.5) keeps its finer label and takes the detector's box; detector boxes no grounding box matched are added with a general class, and grounding boxes of these groups that no detector confirms are dropped. Person boxes lying inside a billboard (printed people) are dropped, and so are traffic-sign, shop-sign and billboard boxes that sit in a frame corner (top or bottom 20%, reaching the outer 5% at the side, at least 3% of the frame tall), where videos carry channel logos, watermarks and titles. Proposals are cached in `outputs/detector_proposals/`; `detector_proposals.enabled` in the config turns the stage off. With `detector_proposals.extra_groups` (off by default until tested in a full run) the detectors also propose bicycles, animals and other vehicles (rickshaws, carts); these groups are add-only (a grounding box no detector confirms is kept), and verification offers an added box its group's fine classes (auto-rickshaw, cycle rickshaw, cart, ...; cow, sheep, elephant, ...). |
| Conflict check (verification) | Scene VLM | When two labels claim one box (merged duplicates, or a box of another class nested in it), the VLM sees a crop with the box drawn in red and picks the label; the box is kept, relabelled or dropped as a duplicate. Every other vehicle and road-user box is asked its class among the common ones (car, SUV, van, pickup, truck, bus, motorcycle, bicycle, pedestrian; for people also cyclist and motorcyclist), "two or more separate objects" and "not a vehicle or person"; boxes of a description that was grounded to more than one box also get every vehicle and road-user label in the frame. Every cyclist or motorcyclist box is also asked its rider type, and a rider then takes the class of the motorcycle or bicycle under it; a pedestrian box standing on a detected bicycle or motorcycle (at least 15% of the person on the vehicle, 20% of the vehicle under the person, the vehicle's top more than a fifth of the way down the person box) becomes its rider. An answer that would change a box is asked again with the options reversed and used only if both agree (small VLMs favour options by position); vehicle and person boxes are always asked in both orders, a rare subtype such as "kei car" picked in one order only gives way to the common class picked in the other, and they are dropped only when both orders reject them. A relabel is also skipped when the chosen label belongs to a neighbour lying inside the box. Sign, road-marking, roadside and temporary-object boxes are verified one by one against their own label, the classes the ontology lists as confusable with it, "several objects" and "none of these"; sign boxes are also offered shop sign, billboard, the general traffic-sign class (`unreadable_traffic_sign`, named as any other or unreadable sign) and "not a sign" (dropped), on a crop at least 200 frame pixels across; streetlight boxes are also offered "a pole without a lamp" (dropped). Every vehicle traffic-light box is asked which lamp is lit (red, yellow, green, or none visible, which gives the stateless traffic-light class), since the scene model's state was shared by every box of a described light. About 1.2 s per question. A detector box keeps its detector group (the VLM may only pick a finer class of the same group, such as taxi for a car or a light's state), and it is not dropped on a "not seen" answer when the detector was at least 0.7 sure. |
| Signal type | ResNet-18 trained on Mapillary Vistas training signal heads | Decides who each signal head is for: vehicles, pedestrians or cyclists. The VLM cannot tell at this size (median 26 px) and called most pedestrian heads vehicle lights. When the classifier is sure of another type (p >= 0.7; 0.9 for bicycle) the box moves to it and keeps the lamp the VLM read (`traffic_light_red` on a pedestrian head becomes `traffic_light_pedestrian_red`). Trained with `tools/train_signal_type.py`; the checkpoint `annotation_pipeline/models/signal_type/signal_type.pt` is not in git, and without it the step is skipped. |
| Lamp state | ResNet-18 trained on the Bosch Small Traffic Lights training split | Reads which lamp of an upright vehicle light is lit (red, yellow, green or off). The VLM called most red lamps yellow, since lit red lamps on dashcam video are often blown out to orange or white. When the classifier is at least as sure as its threshold (p >= 0.88, fitted on a held-out Bosch sequence) of another state, the box takes it (`traffic_light_yellow` -> `traffic_light_red`). Horizontal heads keep the VLM's state, since their lamp order differs between countries. Trained with `tools/train_light_state.py`; the checkpoint `annotation_pipeline/models/light_state/light_state.pt` is not in git, and without it the step is skipped. |
| Two-wheeler type | ResNet-18 trained on the FGVD training split (Indian roads) | Tells motorcycles from scooters; the VLM called most scooters motorcycles. A motorcycle or scooter box takes the other type when the classifier is at least as sure as its threshold (p >= 0.79, fitted on the FGVD validation split), before riders take their vehicle's class. Trained with `tools/train_two_wheeler.py`; the checkpoint `annotation_pipeline/models/two_wheeler/two_wheeler.pt` is not in git, and without it the step is skipped. |
| Occupant check | Scene VLM | Drivers and passengers seen through a window are boxed as pedestrians. A pedestrian box lying at least 80% inside the box of a vehicle with a cabin (car, bus, truck, auto-rickshaw, ...) is asked "a person inside a vehicle or outside?" in both option orders and dropped when both say inside (`annotation_pipeline/pipeline/occupants.py`). |
| Instance masks | SAM 2.1 Hiera Large | One mask per final box. Cones, posts and bollards are checked against their mask: boxes wider than tall are dropped, and a "cone" that does not narrow becomes `flexible_post`. Of two boxes in the same ontology group whose masks share at least 60% of the smaller mask, the smaller is dropped as a duplicate or fragment. |
| Surface segmentation | `facebook/mask2former-swin-large-mapillary-vistas-semantic` | Per-pixel labels for 26 road and roadside classes: road, sidewalk, curb, bike lane, crossings, lane markings, terrain, vegetation, barriers, bridges and more. Also checks boxes: line markings come from these masks, and a guardrail or barrier whose SAM mask lies mostly on road, sidewalk or curb is dropped. Road, sidewalk and curb boxes are dropped (these areas come from the masks), and roadside boxes need support in the masks: a bollard box is dropped when half of it is Wall or Fence or 90% is Road, a guardrail box when under 10% is Guard Rail, Barrier or Fence, a median box when under 8% is Barrier or Curb; a flexible-post box reaching the top 30% of the frame or wider than 15% of it is a pole, not a post. |
| Road perception (optional) | YOLOPv2 | Drivable area and lane lines. |
| Export | – | COCO instances, COCO-Stuff surfaces and YOLO labels from one source of truth, split by video. |
| High-precision export | `tools/quality_gate.py` | A second copy (`instances_precise.json`) keeps only boxes that pass a confidence cut-off for their group and source (a detector box grounding also found, a detector box alone, or a grounding box alone), fitted on 200 Vistas images for 92% precision, then a small gradient-boosted veto. |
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
  apply_post_steps.py           brings an older export up to date (signal type, lamp state, two-wheeler, riders, occupants)
  baseline_detectors.py         zero-shot Grounding DINO, OWLv2 and YOLO-World baselines
  supervised_baselines.py       YOLO11x / YOLO26x, Mask2Former and their union as baselines
  train_signal_type.py          trains the signal-type classifier
  train_light_state.py          trains the lamp-state classifier
  train_two_wheeler.py          trains the motorcycle / scooter classifier
  crop_training.py              training loop shared by the crop classifiers
  make_ontology_v3.py           builds the v3 ontology; to_ontology_v3.py converts an export
  make_readme_examples.py       builds figures/examples.{png,html} from a run
  make_result_figures.py        builds the result figures from figures/results.json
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
