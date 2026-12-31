# Evaluation

How every number in the [README](../README.md) and [docs/results.md](../docs/results.md) is made.
The teacher pipeline is scored against human labels on four public datasets, and compared with
six baseline detectors scored the same way.

## The idea

The pipeline labels hundreds of fine classes (a `matatu`, a `traffic_light_pedestrian_red`, a
Japanese guide sign with its text). No human-labelled dataset has those classes, so each check
uses what a dataset does label:

| Check | Dataset | What is compared | Script |
|---|---|---|---|
| Boxes | Mapillary Vistas v2.0 validation (worldwide) | about 25 coarse groups: car, person, rider, traffic light, traffic sign, billboard, crosswalk, ... | `vistas/score_groups.py` |
| Boxes, out of domain | IDD Detection validation (India) | twelve groups IDD labels | `vistas/score_groups.py` with a group list |
| Fine classes | Mapillary Vistas | signal type, person or rider type, sign kind, truck or trailer | `vistas/fine_labels.py` |
| Lit lamp | Bosch Small Traffic Lights test | red, yellow, green, off | `bosch/light_state.py` |
| Vehicle type | FGVD test (India) | car, motorcycle, scooter, auto-rickshaw, truck, bus | `fgvd/vehicle_type.py` |
| Teacher vs human labels | Vistas training images | a YOLO detector trained on each | `student/` |

Each dataset is first turned into one ground-truth format, `gt.json`:
`{frame: {width, height, boxes: [{group, name, bbox}]}}` with `bbox` as `[x1, y1, x2, y2]`, and
regions labelled only as a group as `group: "ignore"`. Predictions use a matching group format,
`{frame: [{group, bbox, score?, cls}]}`.

## Matching rules

- A prediction matches the unused ground-truth box of its group with the highest IoU, if that is
  at least 0.5. Streetlights are the exception: Vistas boxes only the lamp head, and the pipeline
  the whole lamp post, so a prediction matches a lamp head lying at least 80% inside it.
- A prediction lying at least half inside an `ignore` region (a row of parked cars, sign backs)
  is neither right nor wrong, as COCO's crowd regions.
- `MIN_SIDE` (0 or 24 px) leaves out boxes whose shorter side is smaller, on both sides. Vistas
  has many objects of a few pixels, so both sizes are reported.
- Baselines give a score per box; `score_sweep.py --sweep` tries thresholds from 0.05 to 0.9 and
  reports the best F1. That threshold is picked on the test images, which favours the baselines.
- `bootstrap_ci.py` resamples images 2,000 times (paired: the same resamples for every method)
  and gives 95% intervals of each F1 and of the gap to the first method.
- Frames of one drive or one video are not independent, so resampling single frames gives an
  interval that is too narrow for such sets. `bootstrap_ci.py --cluster-regex REGEX` resamples
  whole drives or videos instead: images whose names share the regex's first captured group are
  drawn together. `'__(.+)__'` captures the drive of an IDD frame, `'^(.+)_[0-9]+$'` the video
  of a frame named `<video id>_<second>`. On the 500 IDD frames (102 drives) the interval of
  the pipeline's F1 widens from [0.681, 0.712] to [0.676, 0.720]. Without the option nothing
  changes.

## Test sets

| Set | Built with | Size | Note |
|---|---|---|---|
| Vistas | `vistas/prepare.py ~/datasets/mapillary-vistas OUT 2000` | 2,000 sampled, 1,540 labelled by the full run | score on `vistas/heldout_frames.txt` (1,397): the others were in the 200-image sample the pipeline's detector, gate and signal thresholds were fitted on |
| IDD | `idd/prepare.py ~/datasets/idd/IDD_Detection OUT 500` | 500 frames | pass `--groups car,truck,bus,motorcycle,bicycle,other_vehicle,rider,person,animal,traffic_sign,traffic_light,tram --signals-as-lights` |
| Bosch | `bosch/prepare.py ~/datasets/bstld/dataset_test_rgb.zip OUT 300` | 300 frames with an unoccluded light of at least 20 px | Bosch labels only vehicle lights facing the camera |
| FGVD | `fgvd/prepare.py ~/datasets/idd/IDD_FGVD OUT 200` | 200 frames, 948 vehicles | recall and type accuracy only (FGVD labels only motor vehicles) |

## Reproducing the results

Run the pipeline on a test set's `frames/` (as its input images), then convert and score the
export. For Vistas, with `RUN` a finished run folder:

```bash
python evaluation/vistas/coco2groups.py RUN/outputs/COCO_FORMAT/annotations/instances_final.json \
    annotation_pipeline/models/ontology/traffic_ontology_v2.json ours.json
python evaluation/score_sweep.py gt.json ours.json --min-side 24 --frames evaluation/vistas/heldout_frames.txt
```

Older exports are brought up to the current post-verification steps (signal type, lamp state,
two-wheeler type, rider rule, occupant check) without running the pipeline again:

```bash
python tools/apply_post_steps.py --instances RUN/.../instances_final.json --images RUN/random_frames \
    --light-state --two-wheeler --occupants http://127.0.0.1:8011/v1 --out post.json
```

`--occupants` needs a served scene VLM (vLLM); leave it out to skip that step. The high-precision
copy is `python -m tools.quality_gate --instances post.json --min-side 24`.

Baselines:

```bash
python tools/baseline_detectors.py --model owlv2 --images frames --out owlv2.json      # gdino, owlv2, yoloworld
python tools/supervised_baselines.py --model yolo --weights yolo11x.pt --images frames --out yolo.json
python tools/supervised_baselines.py --model m2f --images frames --out m2f.json
python tools/supervised_baselines.py --model union --inputs yolo.json m2f.json --out both.json
python evaluation/score_sweep.py gt.json both.json --min-side 24 --sweep
python evaluation/bootstrap_ci.py gt.json ours.json both.json@0.6 --min-side 24 --frames evaluation/vistas/heldout_frames.txt
```

Fine labels and the other datasets:

```bash
python evaluation/vistas/fine_labels.py gt.json fine.json ours.json
python evaluation/bosch/light_state.py bosch/gt.json RUN*/outputs/COCO_FORMAT/annotations/instances_final.json
python evaluation/fgvd/vehicle_type.py fgvd/gt.json RUN*/outputs/COCO_FORMAT/annotations/instances_final.json
python evaluation/vistas/order_ablation.py . gt.json "RUN/outputs/conflict_check/*.json" \
    annotation_pipeline/models/ontology/traffic_ontology_v2.json
python evaluation/compare_figure.py gt.json frames ours.json both.json@0.6 --random --pick 2 \
    --pool evaluation/vistas/heldout_frames.txt --out compare.jpg
```

Where the boxes come from (detector proposals or the VLM path), and how the
VLM's answers hold up when the image or prompt changes:

```bash
python evaluation/provenance.py gt.json ours.json yolo.json m2f.json --frames evaluation/vistas/heldout_frames.txt
python evaluation/verifier_replay.py --runs RUN [RUN ...] --gt gt.json --per-kind 400 \
    --change none|swap_red_green|grey|mirror_box|blur_box|country=NAME --out answers.json
python evaluation/verifier_replay.py --runs RUN --gt gt.json --backend qwen_drive --model-dir Qwen-Drive-1.0-4B \
    --out answers_drive.json
python evaluation/text_probe.py --gtsrb ~/datasets/gtsrb --out text.json
```

The README figures are drawn from `figures/results.json`, which holds the numbers these
commands printed (`tools/make_result_figures.py`).

## Running the pipeline again: the rerun harness

An ablation, a replay from saved work and a check of a newer commit all have the same three
steps: build run folders, run them, score them against a reference. The scripts in
[tools/rerun/](../tools/rerun/README.md) do these steps on the GPU machine, with parameters
instead of fixed paths.

| Step | Script | What it takes |
|---|---|---|
| Build a run folder | `tools/rerun/setup.sh EXP NAME --code SRC` | The code: a finished run folder, or a commit archived with `git archive` plus `--assets RUN` for the files git does not hold (checkpoints, SAM 2 files, environment links). `--patch JSON` is merged key by key into `config`. `--frames DIR` gives the input images. `--cache RUN` copies the saved scene answers and grounding of a finished folder, and the run then starts at the annotation stage |
| Run | `tools/rerun/run.sh EXP [NAME ...]` | The folders, run in order. Finished folders are skipped, so it can be started again. The VLM server is started only if it is down, and stopped only if this experiment started it and no other job of the project exists |
| Score | `tools/rerun/score.sh EXP LABEL --gt GT.json --ref REF.json RUN ...` | The ground truth and a reference in group format. `--idd` gives the two options IDD needs, `--cluster-regex` resamples drives or videos, `--same-within 0.01` prints PASS or FAIL against the reference |
| Guard a long queue | `tools/rerun/watchdog.sh EXP SESSION` | Ends a run whose log has been silent for two hours |

```bash
bash tools/rerun/setup.sh $EXP off_00 --code TEMPLATE --cache FINISHED/i_00 \
    --patch '{"detector_proposals": {"enabled": false}}'
tmux new -d -s traffcoco-<task id> "bash tools/rerun/run.sh $EXP"
bash tools/rerun/score.sh $EXP idd --gt idd/gt.json --ref reference.json --idd off_00 > $EXP/score_idd.txt
```

`score.sh` runs `vistas/coco2groups.py` on every folder, merges the group files, cuts the run
and the reference to the frames both have, and prints what a result table needs: F1 with 95%
intervals and the paired difference, for objects of at least 24 px and for all sizes, then
precision and recall per group. On the 35 finished folders of the YOLO26x rerun it prints the
same numbers as the hand-written scripts of that experiment did (IDD: reported pipeline 0.696,
rerun 0.701; Vistas held-out: 0.747 and 0.748).

`setup.sh` stops on a missing or empty argument and deletes nothing it did not make. It also
refuses to call a folder ready when a run would silently skip a classifier (a missing
checkpoint), download weights, or drop frames (`num_images` smaller than the number of frames).
The [harness README](../tools/rerun/README.md) has every option; its tests run without a GPU:
`python3 -m unittest discover -s tools/rerun/tests`.

## Folders

| Folder | Contents |
|---|---|
| `vistas/` | Vistas ground truth, group mapping (`groups.py`), scorer, fine-label check, order ablation, held-out list; see [vistas/README.md](vistas/README.md) |
| `idd/` | IDD Detection ground truth |
| `bosch/` | Bosch ground truth and the lamp-state check |
| `fgvd/` | FGVD ground truth and the vehicle-type check |
| `student/` | teacher- vs human-label detector experiment; see [student/README.md](student/README.md) |
| `group_table.py` | per-group precision, recall and F1 of several prediction files side by side, each at its own threshold (`NAME=FILE@T`) |
| `score_sweep.py`, `bootstrap_ci.py`, `compare_figure.py` | scoring with threshold sweeps, bootstrap intervals, comparison figures |
| `provenance.py` | which right and wrong boxes come from the detector proposals and which from the VLM path |
| `dataset_facts.py` | counts over the ontology (places, standards, scoring groups) and over sets of sampled frames (countries, day and night, shared videos) |
| `verifier_replay.py`, `text_probe.py` | the verification questions asked again with another VLM or a changed image or prompt; speed-limit signs with the number redrawn (GTSRB) |
