#!/bin/bash
# Builds one run folder of the TraffCOCO pipeline inside an experiment folder (rerun harness; tools/rerun/README.md).
#
#   setup.sh EXP NAME --code SRC [options]
#
#   EXP                 the experiment folder; it must exist (mkdir ~/traffcoco-<task id>-<short name>-<date>)
#   NAME                the run folder to make inside EXP (letters, digits, dot, underscore, hyphen)
#   --code SRC          the code: a finished run folder or template (copied without its results), or a commit
#                       archived with "git archive" (.tar, .tar.gz or .tgz)
#   --assets RUN        with an archive: a run folder that holds what git does not (config, .venv, _stub, secret,
#                       the classifier checkpoints, the SAM 2 code and weights); they are linked or copied from it
#   --add SRC:DEST      one more file that git does not hold, copied to DEST inside the run folder (repeatable)
#   --config FILE       use this config instead of the one that came with the code or with --assets
#   --patch JSON        a JSON object merged key by key into config; null removes a key; @FILE reads a file
#                       (repeatable), for example --patch '{"detector_proposals": {"extra_groups": true}}'
#   --cache RUN         a finished run folder whose saved scene answers and grounding are copied; the new folder
#                       then starts at the annotation stage and, unless --frames is given, gets the frames of RUN
#   --cache-parts LIST  what to copy from RUN/outputs (default: locate_anything pipeline_cache scene_cache)
#   --start-stage STAGE record another stage of main.py to start from (default: annotation with --cache, else none)
#   --frames DIR        a folder of input images (repeatable; the first folder that has a frame wins)
#   --frame-list FILE   take only the frames named in FILE (one per line, extension optional)
#   --cached-only       take only the frames that have saved work in --cache (a file in outputs/pipeline_cache)
#   --limit N           take only the first N frames in name order (for a test)
#   --replace           delete NAME first if it exists and was made by this script
#
# The script stops on a missing or empty argument, deletes nothing but a run folder it made itself (and that only
# with --replace), and never writes into SRC or RUN. Frames are hard links; saved work and checkpoints are copies.
# Exit codes: 0 the folder is ready; 2 wrong arguments, nothing was done; 3 built, but something is missing.

set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
HELPER=$HERE/rerun_helper.py
PY=${RERUN_PYTHON:-python3}
MARK=rerun_setup.txt

die() { echo "setup.sh: $*" >&2; exit 2; }
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}" >&2; exit 2; }
absdir() { (cd "$1" && pwd -P); }
absfile() { echo "$(cd "$(dirname "$1")" && pwd -P)/$(basename "$1")"; }
# Processes whose working directory is inside the folder (Linux; prints nothing where /proc does not exist).
pids_in() {
  local p c
  for p in /proc/[0-9]*; do
    c=$(readlink "$p/cwd" 2>/dev/null) || continue
    case $c in "$1" | "$1"/*) echo "${p#/proc/}" ;; esac
  done
}

[ $# -ge 2 ] || usage
EXP=$1 NAME=$2
shift 2
[ -n "$EXP" ] || die "the experiment folder (first argument) is empty"
[ -n "$NAME" ] || die "the run folder name (second argument) is empty"

CODE='' ASSETS='' CONFIG='' CACHE='' LIST='' LIMIT='' STAGE='' STAGE_SET='' REPLACE='' CACHED_ONLY=''
PARTS="locate_anything pipeline_cache scene_cache"
ADDS=() PATCHES=() FRAMES=() SOURCES=()
while [ $# -gt 0 ]; do
  case $1 in
    --code | --assets | --add | --config | --patch | --cache | --cache-parts | --start-stage | --frames | --frame-list | --limit)
      { [ $# -ge 2 ] && [ -n "$2" ]; } || die "$1 needs a value that is not empty"
      case $1 in
        --code) CODE=$2 ;;
        --assets) ASSETS=$2 ;;
        --add) ADDS+=("$2") ;;
        --config) CONFIG=$2 ;;
        --patch) PATCHES+=("$2") ;;
        --cache) CACHE=$2 ;;
        --cache-parts) PARTS=${2//,/ } ;;
        --start-stage) STAGE=$2 STAGE_SET=1 ;;
        --frames) FRAMES+=("$2") ;;
        --frame-list) LIST=$2 ;;
        --limit) LIMIT=$2 ;;
      esac
      shift 2
      ;;
    --cached-only) CACHED_ONLY=1 && shift ;;
    --replace) REPLACE=1 && shift ;;
    -h | --help) usage ;;
    *) die "unknown argument: $1" ;;
  esac
done

# ---- every argument is checked before anything is made or deleted ----
[[ $NAME =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die "the run folder name '$NAME' may hold only letters, digits, . _ - (no /)"
[ -d "$EXP" ] || die "the experiment folder $EXP does not exist; make it first (mkdir)"
EXP=$(absdir "$EXP")
if [ "$EXP" = / ] || [ "$EXP" = "$(absdir "$HOME")" ]; then die "the experiment folder must not be / or the home folder"; fi
D=$EXP/$NAME

[ -n "$CODE" ] || die "--code is required"
if [ -d "$CODE" ]; then
  KIND=folder CODE=$(absdir "$CODE")
  [ -f "$CODE/main.py" ] || die "--code $CODE has no main.py: not a run folder"
  [ -z "$ASSETS" ] || die "--assets goes with an archive; a folder given as --code already holds those files"
elif [ -f "$CODE" ]; then
  case $CODE in
    *.tar | *.tar.gz | *.tgz) KIND=archive CODE=$(absfile "$CODE") ;;
    *) die "--code $CODE is neither a folder nor a .tar, .tar.gz or .tgz archive" ;;
  esac
  [ -n "$ASSETS" ] || die "an archive needs --assets RUN: a run folder with the files git does not hold"
  [ -d "$ASSETS" ] || die "--assets $ASSETS is not a folder"
  ASSETS=$(absdir "$ASSETS")
  if [ -z "$CONFIG" ] && [ ! -f "$ASSETS/config" ]; then die "--assets $ASSETS has no config; give --config FILE"; fi
else
  die "--code $CODE does not exist"
fi
if [ -n "$CONFIG" ]; then
  [ -f "$CONFIG" ] || die "--config $CONFIG is not a file"
  CONFIG=$(absfile "$CONFIG")
fi
if [ -n "$CACHE" ]; then
  [ -d "$CACHE/outputs" ] || die "--cache $CACHE has no outputs folder: not a finished run folder"
  CACHE=$(absdir "$CACHE")
  [ -n "$PARTS" ] || die "--cache-parts is empty"
  for part in $PARTS; do
    [[ $part =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die "--cache-parts: '$part' is not a folder name"
    [ -d "$CACHE/outputs/$part" ] || die "--cache $CACHE has no outputs/$part"
  done
  [ -n "$STAGE_SET" ] || STAGE=annotation
  if [ ${#FRAMES[@]} -eq 0 ]; then FRAMES=("$CACHE/random_frames"); fi
else
  [ -z "$CACHED_ONLY" ] || die "--cached-only needs --cache RUN"
fi
if [ -n "$CACHED_ONLY" ] && [ ! -d "$CACHE/outputs/pipeline_cache" ]; then die "--cached-only: --cache has no outputs/pipeline_cache"; fi
[[ $STAGE =~ ^[a-z0-9_]*$ ]] || die "--start-stage '$STAGE' is not a stage name of main.py"
for i in ${FRAMES[@]+"${!FRAMES[@]}"}; do
  [ -d "${FRAMES[$i]}" ] || die "--frames ${FRAMES[$i]} is not a folder"
  FRAMES[i]=$(absdir "${FRAMES[$i]}")
done
if [ -n "$LIST" ]; then
  [ -f "$LIST" ] || die "--frame-list $LIST is not a file"
  [ ${#FRAMES[@]} -gt 0 ] || die "--frame-list needs --frames DIR (or --cache RUN)"
  LIST=$(absfile "$LIST")
fi
if [ -n "$LIMIT" ]; then
  [[ $LIMIT =~ ^[1-9][0-9]*$ ]] || die "--limit $LIMIT is not a positive number"
  [ ${#FRAMES[@]} -gt 0 ] || die "--limit needs --frames DIR (or --cache RUN)"
fi
for add in ${ADDS[@]+"${ADDS[@]}"}; do
  src=${add%%:*} dest=${add#*:}
  { [ "$add" != "$src" ] && [ -n "$src" ] && [ -n "$dest" ]; } || die "--add $add is not SRC:DEST"
  [ -f "$src" ] || die "--add: $src is not a file"
  case /$dest/ in //* | */../* | */./*) die "--add: $dest must be a path inside the run folder" ;; esac
done
if [ ${#PATCHES[@]} -gt 0 ]; then
  "$PY" "$HELPER" patch --try "${PATCHES[@]}" || die "a --patch is not a JSON object"
fi
# Nothing may come out of the folder that is built: with --replace it is deleted first.
for add in ${ADDS[@]+"${ADDS[@]}"}; do SOURCES+=("$(absfile "${add%%:*}")"); done
for src in "$CODE" ${ASSETS:+"$ASSETS"} ${CONFIG:+"$CONFIG"} ${CACHE:+"$CACHE"} ${LIST:+"$LIST"} \
  ${FRAMES[@]+"${FRAMES[@]}"} ${SOURCES[@]+"${SOURCES[@]}"}; do
  case $src/ in "$D"/*) die "$src is inside $D, the folder to build: copy it elsewhere first" ;; esac
done

if [ -e "$D" ] || [ -L "$D" ]; then
  [ -n "$REPLACE" ] || die "$D exists already; add --replace to delete it and build it again"
  if [ -L "$D" ] || [ ! -f "$D/$MARK" ]; then die "$D was not made by this script (no $MARK in it): not deleted"; fi
  busy=$(pids_in "$D" | tr '\n' ' ')
  [ -z "$busy" ] || die "a process is working in $D (pid $busy): not deleted"
  [ "$(dirname "$D")" = "$EXP" ] || die "refusing to delete $D: it is not directly inside $EXP"
  rm -rf -- "$D"
  echo "setup.sh: deleted the old $D"
fi

# ---- build ----
fail() { echo "setup.sh: $*; $D is not complete" >&2; exit 3; }
mkdir "$D"
echo "made_by=tools/rerun/setup.sh" > "$D/$MARK"

if [ "$KIND" = folder ]; then
  # A finished folder without its results. Links (.venv, _stub, secret, the SAM 2 files) stay links.
  rsync -a --exclude /outputs --exclude /random_frames --exclude '/run.log*' --exclude "/$MARK" \
    --exclude __pycache__ --exclude .pytest_cache "$CODE"/ "$D"/
else
  tar -xf "$CODE" -C "$D"
  [ -f "$D/main.py" ] || fail "the archive has no main.py at its top (make it with: git archive -o code.tgz COMMIT)"
  # What git does not hold comes from --assets: a link there is copied as a link to the same place, a real
  # folder or large file is linked, the small classifier checkpoints are copied.
  point_to() {
    local rel=$1 src=$ASSETS/$1
    if [ ! -e "$src" ] || [ -e "$D/$rel" ] || [ -L "$D/$rel" ]; then return 0; fi
    mkdir -p "$(dirname "$D/$rel")"
    if [ -L "$src" ]; then src=$(readlink -f "$src"); fi
    ln -s "$src" "$D/$rel"
  }
  for rel in .venv _stub secret; do point_to "$rel"; done
  M=annotation_pipeline/models
  for dir in "$D/$M"/*/; do
    m=$(basename "$dir")
    if [ -f "$dir/${m}_classifier.py" ] && [ -f "$ASSETS/$M/$m/$m.pt" ]; then cp "$ASSETS/$M/$m/$m.pt" "$dir/$m.pt"; fi
  done
  point_to "$M/segmentation/sam2_repo"
  for w in "$ASSETS/$M/segmentation"/sam2*.pt; do
    if [ -e "$w" ]; then point_to "$M/segmentation/$(basename "$w")"; fi
  done
  if [ -z "$CONFIG" ]; then cp "$ASSETS/config" "$D/config"; fi
fi
for add in ${ADDS[@]+"${ADDS[@]}"}; do
  src=${add%%:*} dest=${add#*:}
  mkdir -p "$(dirname "$D/$dest")"
  cp "$src" "$D/$dest"
done
if [ -n "$CONFIG" ]; then cp "$CONFIG" "$D/config"; fi
[ -f "$D/config" ] || fail "there is no config (give --config FILE)"
# Where the code came from, for the run manifest of every export (the folder has no .git).
printf '%s\n' "$(basename "$CODE")" > "$D/CODE_ORIGIN"
# A config from an older template may lack keys the code requires (the code then stops at start): add them from
# the code's own default.config, and say which (a test run failed this way on 2026-12-06).
if [ -f "$D/default.config" ]; then "$PY" "$HELPER" fill "$D/config" "$D/default.config"; fi
if [ ${#PATCHES[@]} -gt 0 ]; then "$PY" "$HELPER" patch "$D/config" "${PATCHES[@]}"; fi

mkdir -p "$D/random_frames" "$D/outputs"
if [ -n "$CACHE" ]; then
  # Copies, never links: a run rewrites parts of its saved work.
  for part in $PARTS; do cp -a "$CACHE/outputs/$part" "$D/outputs/"; done
fi
if [ ${#FRAMES[@]} -gt 0 ]; then
  args=()
  for f in "${FRAMES[@]}"; do args+=(--from "$f"); done
  if [ -n "$LIST" ]; then args+=(--list "$LIST"); fi
  if [ -n "$CACHED_ONLY" ]; then args+=(--cached "$CACHE/outputs/pipeline_cache"); fi
  if [ -n "$LIMIT" ]; then args+=(--limit "$LIMIT"); fi
  "$PY" "$HELPER" frames "$D/random_frames" "${args[@]}" || fail "no frames were selected"
fi

oneline() { printf '%s' "$*" | tr '\n' ' '; }
{
  echo "made=$(date '+%F %T')"
  echo "code=$CODE ($KIND)"
  echo "assets=$ASSETS"
  echo "added=$(oneline ${ADDS[@]+"${ADDS[@]}"})"
  echo "config=${CONFIG:-as it came with the code or the assets}"
  echo "patch=$(oneline ${PATCHES[@]+"${PATCHES[@]}"})"
  echo "cache=$CACHE"
  echo "cache_parts=$([ -n "$CACHE" ] && echo "$PARTS")"
  echo "frames=$(oneline ${FRAMES[@]+"${FRAMES[@]}"})"
  echo "frame_list=$LIST"
  echo "cached_only=$CACHED_ONLY"
  echo "limit=$LIMIT"
  echo "start_stage=$STAGE"
} >> "$D/$MARK"

if "$PY" "$HELPER" check "$D"; then
  echo "setup.sh: $D is ready"
else
  echo "setup.sh: $D is NOT complete (see the problems above); fix the cause and build it again with --replace" >&2
  exit 3
fi
