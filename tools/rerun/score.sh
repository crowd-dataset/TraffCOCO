#!/bin/bash
# Scores finished run folders against human labels and, if given, a reference (rerun harness; tools/rerun/README.md).
#
#   score.sh EXP LABEL --gt GT.json [options] RUN [RUN ...]
#
#   EXP                  the experiment folder; group files are written to EXP/groups/ and nowhere else
#   LABEL                a name for this scoring, for example idd or vistas (prefix of the files in EXP/groups/)
#   RUN ...              finished run folders: names inside EXP, or paths of folders elsewhere (only read)
#   --gt GT.json         the ground truth (evaluation/README.md describes the format)
#   --ref REF.json       the reference in group format; the run and the reference are cut to the frames both have
#                        and compared with the paired bootstrap. Without it the run is scored alone
#   --idd                the two options IDD needs: its twelve groups, and pedestrian signals counted as lights
#   --groups LIST        score only these groups (comma separated)
#   --signals-as-lights  count pedestrian and bicycle signals as traffic lights
#   --frames LIST.txt    score only the frames named in this file (names without extension)
#   --cluster-regex RE   resample drives or videos instead of frames: frames whose names share the regex's first
#                        captured group are drawn together (IDD drive: '__(.+)__'; CROWD video: '^(.+)_[0-9]+$')
#   --also FILE[@T]      one more prediction file for the same bootstrap, for example a baseline (repeatable)
#   --same-within X      also print PASS or FAIL: the run is the same as the reference when the F1 difference for
#                        objects of at least 24 px is at most X and its 95% interval includes zero
#   --ontology FILE      ontology used to map classes to groups (default: traffic_ontology_v2.json of the first RUN)
#   --n N                bootstrap resamples (default 2000)
#   --eval DIR           the repository's evaluation/ folder (default: the one beside tools/)
#
# Prints, for objects of at least 24 px and for all sizes: F1 with a 95% interval for the reference and the run,
# the paired difference, and precision and recall per group. Send the output to a file: > EXP/score_LABEL.txt
# Exit codes: 0 scored; 1 scored but --same-within failed; 2 wrong arguments; 4 scored, but a RUN was left out
# because it has not ended with EXIT 0.

set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
HELPER=$HERE/rerun_helper.py
PY=${RERUN_PYTHON:-python3}
IDD_GROUPS=car,truck,bus,motorcycle,bicycle,other_vehicle,rider,person,animal,traffic_sign,traffic_light,tram

die() { echo "score.sh: $*" >&2; exit 2; }
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}" >&2; exit 2; }
absfile() { echo "$(cd "$(dirname "$1")" && pwd -P)/$(basename "$1")"; }

[ $# -ge 2 ] || usage
EXP=$1 LABEL=$2
shift 2
[ -n "$EXP" ] || die "the experiment folder (first argument) is empty"
[ -n "$LABEL" ] || die "the label (second argument) is empty"

GT='' REF='' GROUPS_LIST='' LIGHTS='' FRAMES='' CLUSTER='' SAME='' ONTOLOGY='' N=2000 EVAL=$HERE/../../evaluation
ALSO=() RUNS=()
while [ $# -gt 0 ]; do
  case $1 in
    --gt | --ref | --groups | --frames | --cluster-regex | --also | --same-within | --ontology | --n | --eval)
      { [ $# -ge 2 ] && [ -n "$2" ]; } || die "$1 needs a value that is not empty"
      case $1 in
        --gt) GT=$2 ;;
        --ref) REF=$2 ;;
        --groups) GROUPS_LIST=$2 ;;
        --frames) FRAMES=$2 ;;
        --cluster-regex) CLUSTER=$2 ;;
        --also) ALSO+=("$2") ;;
        --same-within) SAME=$2 ;;
        --ontology) ONTOLOGY=$2 ;;
        --n) N=$2 ;;
        --eval) EVAL=$2 ;;
      esac
      shift 2
      ;;
    --idd) GROUPS_LIST=$IDD_GROUPS LIGHTS=1 && shift ;;
    --signals-as-lights) LIGHTS=1 && shift ;;
    -h | --help) usage ;;
    -*) die "unknown option: $1" ;;
    *) [ -n "$1" ] || die "an empty run folder name was given"
      RUNS+=("$1")
      shift
      ;;
  esac
done

[[ $LABEL =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die "the label '$LABEL' may hold only letters, digits, . _ -"
[ -d "$EXP" ] || die "the experiment folder $EXP does not exist"
EXP=$(cd "$EXP" && pwd -P)
[ -n "$GT" ] || die "--gt GT.json is required"
[ ${#RUNS[@]} -gt 0 ] || die "give at least one run folder"
for f in "$GT" ${REF:+"$REF"} ${FRAMES:+"$FRAMES"} ${ONTOLOGY:+"$ONTOLOGY"}; do
  [ -f "$f" ] || die "$f is not a file"
done
GT=$(absfile "$GT")
if [ -n "$REF" ]; then REF=$(absfile "$REF"); fi
if [ -n "$FRAMES" ]; then FRAMES=$(absfile "$FRAMES"); fi
[[ $N =~ ^[1-9][0-9]*$ ]] || die "--n $N is not a positive number"
if [ -n "$SAME" ]; then
  [[ $SAME =~ ^[0-9]*\.?[0-9]+$ ]] || die "--same-within $SAME is not a number"
  [ -n "$REF" ] || die "--same-within needs --ref"
fi
[ -f "$EVAL/bootstrap_ci.py" ] || die "$EVAL is not the evaluation folder (no bootstrap_ci.py); give --eval DIR"
EVAL=$(cd "$EVAL" && pwd -P)
for i in ${ALSO[@]+"${!ALSO[@]}"}; do
  file=${ALSO[$i]%@*}
  [ -f "$file" ] || die "--also $file is not a file"
  if [ "$file" = "${ALSO[$i]}" ]; then ALSO[i]=$(absfile "$file"); else ALSO[i]=$(absfile "$file")@${ALSO[$i]##*@}; fi
done

# Run folders: a name inside EXP, or a path. Two folders with the same name would share one group file.
DIRS=() seen=' '
for r in "${RUNS[@]}"; do
  if [ -d "$EXP/$r" ] && [[ $r != */* ]]; then d=$EXP/$r; elif [ -d "$r" ]; then d=$(cd "$r" && pwd -P); else die "run folder $r not found"; fi
  base=$(basename "$d")
  case $base in "${LABEL}_run" | "${LABEL}_ref") die "the run folder name $base collides with the label; choose another label" ;; esac
  case $seen in *" $base "*) die "two run folders are named $base; score them under separate labels" ;; esac
  seen="$seen$base "
  DIRS+=("$d")
done
if [ -z "$ONTOLOGY" ]; then ONTOLOGY=${DIRS[0]}/annotation_pipeline/models/ontology/traffic_ontology_v2.json; fi
[ -f "$ONTOLOGY" ] || die "ontology $ONTOLOGY not found; give --ontology FILE"
ONTOLOGY=$(absfile "$ONTOLOGY")

mkdir -p "$EXP/groups"
cd "$EXP"
left_out=0
FILES=()
for d in "${DIRS[@]}"; do
  base=$(basename "$d")
  if [ ! -f "$d/run.log" ] || [ "$(tail -n 1 "$d/run.log")" != "EXIT 0" ]; then
    echo "LEFT OUT: $d has not ended with EXIT 0"
    left_out=1
    continue
  fi
  "$PY" "$EVAL/vistas/coco2groups.py" "$d/outputs/COCO_FORMAT/annotations/instances_final.json" "$ONTOLOGY" "groups/$base.json"
  FILES+=("groups/$base.json")
done
[ ${#FILES[@]} -gt 0 ] || { echo "score.sh: no finished run folder to score" >&2; exit 4; }

merge=(--gt "$GT" --prefix "groups/$LABEL")
if [ -n "$REF" ]; then merge+=(--ref "$REF"); fi
if [ -n "$FRAMES" ]; then merge+=(--frames "$FRAMES"); fi
if [ -n "$LIGHTS" ]; then merge+=(--signals-as-lights); fi
"$PY" "$HELPER" merge "${merge[@]}" "${FILES[@]}"

PREDS=()
if [ -n "$REF" ]; then PREDS+=("groups/${LABEL}_ref.json"); fi
PREDS+=("groups/${LABEL}_run.json" ${ALSO[@]+"${ALSO[@]}"})
boot=(--frames "groups/${LABEL}_frames.txt" --n "$N")
if [ -n "$GROUPS_LIST" ]; then boot+=(--groups "$GROUPS_LIST"); fi
if [ -n "$LIGHTS" ]; then boot+=(--signals-as-lights); fi
if [ -n "$CLUSTER" ]; then boot+=(--cluster-regex "$CLUSTER"); fi
what="this run"
if [ -n "$REF" ]; then what="the reference, this run"; fi
if [ ${#ALSO[@]} -gt 0 ]; then what="$what, then the files given with --also"; fi

verdict=0
for ms in 24 0; do
  echo "== $LABEL, objects >= $ms px: $what"
  "$PY" "$EVAL/bootstrap_ci.py" "$GT" "${PREDS[@]}" --min-side "$ms" "${boot[@]}" | tee "groups/${LABEL}_bootstrap_$ms.txt"
done
for ms in 24 0; do
  echo "== $LABEL, per group, objects >= $ms px (precision/recall)"
  for kind in ref run; do
    [ -f "groups/${LABEL}_$kind.json" ] || continue
    if [ "$kind" = ref ] && [ -z "$REF" ]; then continue; fi
    echo "-- $kind"
    "$PY" "$EVAL/vistas/score_groups.py" "$GT" "groups/${LABEL}_$kind.json" "$ms" ${GROUPS_LIST:+"$GROUPS_LIST"} | sed -n 1,2p
  done
done
if [ -n "$SAME" ]; then
  "$PY" "$HELPER" verdict --max-diff "$SAME" --label "$LABEL, objects >= 24 px" < "groups/${LABEL}_bootstrap_24.txt" || verdict=1
fi
if [ "$left_out" -ne 0 ]; then exit 4; fi
exit $verdict
