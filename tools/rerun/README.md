# Rerun harness

Scripts for running the teacher pipeline again on a GPU machine and scoring the result: an ablation,
a replay from saved work, a check that a newer commit still gives the reported numbers. Every such
experiment has the same three steps, and each step is one script:

| Script | What it does |
|---|---|
| `setup.sh` | Builds one run folder: the code, its config with your changes, the input frames and, if wanted, the saved work of an earlier run |
| `run.sh` | Runs the folders one after another, can be started again after a stop, and looks after the VLM server |
| `score.sh` | Turns the exports into group files and compares them with a reference by paired bootstrap |
| `watchdog.sh` | Ends a run whose log has been silent for two hours, so that a long queue does not hang |
| `rerun_helper.py` | The JSON and frame-list work behind the scripts (not called by hand) |

A **run folder** is a copy of the code with `config`, the links `.venv`, `_stub` and `secret`, the input
frames in `random_frames/` and, after a run, `outputs/` and `run.log`. An **experiment folder** holds the run
folders of one experiment, `progress.log`, and the group files and scores in `groups/`. Make one
experiment folder per experiment and give its path to every script.

## Quick start

A replay: the reported code on the frames and saved work of a finished folder, with one config key changed.

```bash
EXP=~/traffcoco-<task id>-<short name>-<date>; mkdir $EXP
bash tools/rerun/setup.sh $EXP off_00 --code TEMPLATE --cache FINISHED/i_00 \
    --patch '{"detector_proposals": {"enabled": false}}'
tmux new -d -s traffcoco-<task id> "bash tools/rerun/run.sh $EXP"
tail -3 $EXP/progress.log                      # poll; the last line is ALL DONE
bash tools/rerun/score.sh $EXP idd --gt IDD/gt.json --ref REFERENCE.json --idd off_00 > $EXP/score_idd.txt
```

`TEMPLATE` is a finished run folder that holds the code to run; `FINISHED/i_00` is the finished folder
whose frames and saved work are used. The scripts run on the GPU machine, from a copy of this
repository's `tools/rerun/` and `evaluation/` folders.

## setup.sh

`setup.sh EXP NAME --code SRC [options]` builds the run folder `EXP/NAME`. `EXP` must exist.

**The code** (`--code`) is one of two things.

- *A finished run folder* (a template). It is copied without `outputs/`, `random_frames/`, `run.log` and
  Python caches. Its links, checkpoints and `config` come along. Use this for anything that must match
  numbers made with that folder's code.
- *A commit*, archived on the laptop and copied over:

  ```bash
  git archive --format=tar.gz -o code.tgz COMMIT && scp code.tgz GPU-MACHINE:EXP/
  bash tools/rerun/setup.sh EXP NAME --code EXP/code.tgz --assets TEMPLATE \
      --add PATH/two_wheeler.pt:annotation_pipeline/models/two_wheeler/two_wheeler.pt
  ```

  Git does not hold everything a run needs. `--assets TEMPLATE` names a run folder that has the rest, and
  setup takes from it: `config`; the links `.venv`, `_stub`, `secret`; the checkpoint of every small
  classifier the commit has (`annotation_pipeline/models/<name>/<name>.pt`, copied); the SAM 2 code and
  weights (`segmentation/sam2_repo`, `sam2*.pt`, linked). A file the template does not have, such as the
  checkpoint of a classifier that is newer than the template, is given with `--add SRC:DEST`. The ontology
  index is never copied: the pipeline builds it on its first run from scratch.

**The config.** `--patch JSON` merges a JSON object into `config` key by key: an object is merged into an
object, any other value replaces the old one, and `null` removes a key. `--patch @FILE` reads the object
from a file, and the option may be repeated. `--config FILE` replaces the whole config first. Setup prints
every key it changed, and writes nothing else into the config.

**The frames.** `--frames DIR` (repeatable) names folders of images; `--frame-list FILE` keeps only the
names listed (one per line, extension optional); `--limit N` keeps the first N. Frames are hard links, so
they cost no disk.

**Saved work.** `--cache RUN` copies `outputs/locate_anything`, `pipeline_cache` and `scene_cache` (the
scene answers and the grounding) from a finished folder, and records that the new folder starts at the
annotation stage. Without `--frames` the frames of `RUN` are used. `--cached-only` keeps only frames that
have saved work. `--cache-parts LIST` replaces the list of parts to copy (add `detector_proposals` to
reuse saved detector proposals instead of computing them again), and `--start-stage STAGE` records another
stage of `main.py`. Saved work is copied, never linked, because a run rewrites parts of it. Without
`--cache` the folder runs from the beginning.

**The check.** Setup ends by checking the folder and stops with exit code 3 if a run would fail, fetch a
file from the internet, or silently skip a step:

- a classifier checkpoint is missing (its step would be skipped without a word, and the scores change);
- the SAM 2 code or weights are missing (the pipeline would try to download them);
- `detector_proposals.yolo_weights` is not the full path of an existing file (a bare name makes
  Ultralytics download the weights);
- there are no frames, or `num_images` is smaller than the number of frames (the rest would be dropped);
- a folder that starts at the annotation stage has no saved work for any of its frames.

`python3 tools/rerun/rerun_helper.py check RUN` runs the same check on any run folder.

**Safety.** The script stops on a missing or empty argument before it creates or deletes anything. It
deletes only with `--replace`, only the folder `EXP/NAME`, and only if that folder was made by setup.sh
(it holds `rerun_setup.txt`) and no process is working in it. It never writes into the folders given as
`--code`, `--assets`, `--cache` or `--frames`. `rerun_setup.txt` records what the folder was built from.

## run.sh

`run.sh EXP [--wait-for SESSION]... [--no-vllm] [NAME ...]` runs the named folders in the order given, or
all folders of `EXP` in name order. Start it inside tmux, as in the quick start.

- Each folder runs from the stage setup recorded, with `HF_HUB_OFFLINE=1`, so a model that is not on the
  machine fails at once and is never fetched.
- `EXP/progress.log` gets `start NAME` and `end NAME EXIT code` lines and ends with `ALL DONE`. Each
  folder's `run.log` ends with `EXIT code`: 0 is success, 98 means the pipeline logged a failed stage
  although it returned 0, 97 means the folder did not pass the check and was not run.
- A folder whose `run.log` ends with `EXIT 0` is skipped, so the script can be started again after a stop.
  The log of an earlier failed attempt is kept as `run.log.prev`.
- `--wait-for SESSION` waits until that tmux session has ended: use it to queue behind another job.
- **The VLM server** (tmux session `traffcoco-vllm`, port 8011) is started only if it does not answer. It is
  stopped at the end only if this experiment started it and no other `traffcoco-*` session exists; the
  script's own session and its watchdog (`<session>-watchdog`) do not count. A server found running is
  left running. No other tmux session is ever stopped or changed. `--no-vllm` skips all of this for runs
  that do not use the server.
- In a run from the annotation stage, a frame whose saved grounding is empty (the grounder found nothing in
  it) logs "Annotation failed for ...". That is expected, and `setup.sh` says beforehand how many such
  frames a folder has; they stay in the export with what the detector proposals give.

## score.sh

`score.sh EXP LABEL --gt GT.json [options] RUN [RUN ...]` scores finished run folders: names inside `EXP`,
or paths of finished folders elsewhere, which are only read. It writes to `EXP/groups/` and prints, for
objects of at least 24 px and for all sizes, the F1 of the reference and of the run with 95% intervals,
their paired difference, and precision and recall per group.

| Option | Meaning |
|---|---|
| `--ref REF.json` | The reference in group format. Both sides are cut to the frames they share. Without it the run is scored alone |
| `--idd` | The two options IDD needs: its twelve groups, and pedestrian signals counted as traffic lights. Without them IDD numbers are wrong |
| `--groups LIST`, `--signals-as-lights` | The same two options one by one, for other test sets |
| `--frames LIST.txt` | Score only the listed frames, for example `evaluation/vistas/heldout_frames.txt` |
| `--cluster-regex RE` | Resample drives or videos instead of frames (see below) |
| `--also FILE[@T]` | One more prediction file in the same bootstrap, for example a baseline at its threshold |
| `--same-within X` | Also print PASS or FAIL: the run is the same as the reference when the F1 difference for objects of at least 24 px is at most X and its interval includes zero |

A rerun with nothing changed still differs from the reference by a few thousandths of F1, because the
models' answers vary a little from run to run. `--same-within 0.01` is the rule used to accept a rerun as
a reproduction.

**Drives and videos.** Frames of one drive or one video are not independent, so an interval from
resampling frames is too narrow. `--cluster-regex` resamples whole clusters: all frames whose names give
the same first captured group. For IDD `'__(.+)__'` captures the drive; for frames named
`<video id>_<second>` use `'^(.+)_[0-9]+$'`. On the 500 IDD frames (102 drives) the interval of the
pipeline's F1 widens from [0.681, 0.712] to [0.676, 0.720].

## watchdog.sh

`watchdog.sh EXP SESSION` runs beside a long queue, in its own tmux session, and ends when `SESSION` is
gone. When the `run.log` of the folder that is running has been silent for two hours (`--limit SECONDS`),
it ends that folder's pipeline process and `run.sh` goes on with the next folder. It ends only a process
of the same user whose command line is `.venv/bin/python main.py` and whose working directory is that
run folder; it never kills by name and touches no tmux session. `--once --dry-run` shows what it would do.

Every queue that uses the GPU starts with its watchdog, in the same step as the queue itself:

```bash
tmux new -d -s <session> "bash EXP/queue.sh"
tmux new -d -s <session>-watchdog "bash tools/rerun/watchdog.sh EXP <session> --limit 3600"
```

One hour of silence is far longer than any normal step (a grounding batch takes a few minutes), so a run that
stays silent that long has stalled. The watchdog writes `watchdog: <run> silent for N s, ending pid ...` into
`progress.log`; a queue can look for that line, keep the ended folder under another name and run it once more.

## Tests

```bash
python3 -m unittest discover -s tools/rerun/tests     # or: pytest tools/rerun/tests
```

The tests need no GPU: tmux, curl and the pipeline are replaced by stand-ins, and the scorers run on a
small made-up export. The watchdog tests need Linux.
