#!/bin/bash
# Runs the run folders of an experiment one after another (rerun harness; tools/rerun/README.md).
#
#   run.sh EXP [--wait-for SESSION]... [--no-vllm] [NAME ...]
#
#   EXP                 the experiment folder
#   NAME ...            run folders made by setup.sh, run in this order (default: all of them, in name order)
#   --wait-for SESSION  first wait until this tmux session has ended (repeatable): queueing behind another job
#   --no-vllm           the runs need no VLM server: do not start, wait for or stop one
#
# Each folder runs from the stage setup.sh recorded: the annotation stage when saved work was copied, otherwise
# from the beginning. A folder whose run.log ends with "EXIT 0" is skipped, so the script can be started again
# after a stop. A run that logged a failed stage ends with EXIT 98, an incomplete folder with EXIT 97.
# Progress goes to EXP/progress.log ("start NAME", "end NAME EXIT code") and ends with the line "ALL DONE".
#
# The VLM server (tmux session traffcoco-vllm, port 8011) is started only if it is down. It is stopped at the end
# only if this experiment started it and no other traffcoco-* session exists (this script's own session and its
# watchdog <session>-watchdog do not count). No other tmux session is ever stopped or changed.
#
# Start it inside tmux:  tmux new -d -s traffcoco-<task id> "bash tools/rerun/run.sh EXP"
# Exit codes: 0 every folder ended with EXIT 0; 1 some did not, or the server did not come up; 2 wrong arguments.

set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
HELPER=$HERE/rerun_helper.py
PY=${RERUN_PYTHON:-python3}
MARK=rerun_setup.txt
# The server's command is the line that is known to work inside tmux; these names can be overridden.
VLLM_SESSION=${VLLM_SESSION:-traffcoco-vllm}
VLLM_PORT=${VLLM_PORT:-8011}
VLLM_BIN=${VLLM_BIN:-$HOME/vllm-venv/bin/vllm}
VLLM_MODEL=${VLLM_MODEL:-Qwen/Qwen3-VL-8B-Instruct}
VLLM_LOG=${VLLM_LOG:-$HOME/vllm-serve.log}
VLLM_WAIT=${VLLM_WAIT:-1800}        # seconds to wait for the server to answer
POLL=${RERUN_POLL:-20}              # seconds between two looks at the server
VLLM_RETRIES=${VLLM_RETRIES:-3}     # new starts after a server that ended before it answered (out of GPU memory)
VLLM_RETRY_WAIT=${VLLM_RETRY_WAIT:-180}  # seconds before such a new start
QUEUE_POLL=${RERUN_QUEUE_POLL:-600} # seconds between two looks at the sessions waited for
FAILURES="Locate Anything grounding failed|Final SAM 2 segmentation failed|Surface segmentation model failed to load"
FAILURES="$FAILURES|Final COCO/YOLO dataset export failed|Detector proposal stage failed"
FAILURES="$FAILURES|Failed to create Scene Understanding model"

die() { echo "run.sh: $*" >&2; exit 2; }
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}" >&2; exit 2; }

{ [ $# -ge 1 ] && [ -n "$1" ]; } || usage
EXP=$1
shift
NAMES=() WAIT=()
NO_VLLM=''
while [ $# -gt 0 ]; do
  case $1 in
    --wait-for)
      { [ $# -ge 2 ] && [ -n "$2" ]; } || die "--wait-for needs a session name"
      WAIT+=("$2")
      shift 2
      ;;
    --no-vllm) NO_VLLM=1 && shift ;;
    -h | --help) usage ;;
    -*) die "unknown option: $1" ;;
    *) [ -n "$1" ] || die "an empty run folder name was given"
      NAMES+=("$1")
      shift
      ;;
  esac
done
[ -d "$EXP" ] || die "the experiment folder $EXP does not exist"
EXP=$(cd "$EXP" && pwd -P)
P=$EXP/progress.log
OWNED=$EXP/.vllm_started_by_this_experiment

if [ ${#NAMES[@]} -eq 0 ]; then
  for m in "$EXP"/*/"$MARK"; do
    if [ -f "$m" ]; then NAMES+=("$(basename "$(dirname "$m")")"); fi
  done
fi
[ ${#NAMES[@]} -gt 0 ] || die "no run folder made by setup.sh in $EXP"
for n in "${NAMES[@]}"; do
  [[ $n =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die "'$n' is not the name of a run folder inside $EXP"
  [ -f "$EXP/$n/$MARK" ] || die "$EXP/$n is not a run folder made by setup.sh (no $MARK in it)"
  grep -q '^start_stage=' "$EXP/$n/$MARK" || die "$EXP/$n/$MARK has no start_stage line: setup.sh did not finish"
done

# This script's own tmux session, if it runs in one.
OWN=''
if [ -n "${TMUX_PANE:-}" ]; then OWN=$(tmux display-message -p -t "$TMUX_PANE" '#{session_name}' 2>/dev/null) || OWN=''; fi
for s in ${WAIT[@]+"${WAIT[@]}"}; do
  [ "$s" != "$OWN" ] || die "--wait-for $s is this script's own session"
done

# One run.sh per experiment: a second start while the first still runs would put two pipelines in one folder.
LOCK=$EXP/.run_sh.pid
old=$(cat "$LOCK" 2>/dev/null)
if [[ $old =~ ^[0-9]+$ ]] && kill -0 "$old" 2>/dev/null && ps -p "$old" -o args= 2>/dev/null | grep -q 'run\.sh'; then
  die "run.sh already runs for this experiment (pid $old)"
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

log() { echo "$(date '+%F %T') $*" >> "$P"; }
finished() { [ -f "$1/run.log" ] && [ "$(tail -n 1 "$1/run.log")" = "EXIT 0" ]; }
session_exists() { tmux has-session -t "=$1" 2>/dev/null; }
# "id created" of a session: tells the server session this experiment started from a later one of the same name.
session_stamp() {
  tmux list-sessions -F '#{session_name} #{session_id} #{session_created}' 2>/dev/null |
    awk -v name="$1" '$1 == name { print $2, $3 }'
}
# Other sessions of the project: every traffcoco-* but the server, this script's session and its watchdog.
other_sessions() {
  tmux list-sessions -F '#{session_name}' 2>/dev/null | grep '^traffcoco-' |
    grep -v -x -F -e "$VLLM_SESSION" ${OWN:+-e "$OWN" -e "$OWN-watchdog"}
}
vllm_up() { curl -s -m 5 "http://127.0.0.1:$VLLM_PORT/v1/models" > /dev/null 2>&1; }
vllm_is_ours() { [ -s "$OWNED" ] && [ "$(cat "$OWNED")" = "$(session_stamp "$VLLM_SESSION")" ]; }

STARTED=''
start_vllm() {
  if vllm_up; then
    if vllm_is_ours; then
      STARTED=1
      log "vLLM up (started by an earlier start of this experiment)"
    else
      rm -f "$OWNED"
      log "vLLM up already (not started by this experiment: it will be left up)"
    fi
    return 0
  fi
  if ! session_exists "$VLLM_SESSION"; then
    # The JSON after --limit-mm-per-prompt must reach vLLM with its quotes: keep this line as it is.
    tmux new -d -s "$VLLM_SESSION" "HF_HUB_OFFLINE=1 $VLLM_BIN serve $VLLM_MODEL --port $VLLM_PORT --max-model-len 16384 --limit-mm-per-prompt '{\"image\":1}' --gpu-memory-utilization 0.3 > $VLLM_LOG 2>&1"
    if [ $? -eq 0 ]; then
      STARTED=1
      session_stamp "$VLLM_SESSION" > "$OWNED"
      log "vLLM started (tmux $VLLM_SESSION, log $VLLM_LOG)"
    elif ! session_exists "$VLLM_SESSION"; then
      log "vLLM could not be started"
      return 1
    fi
  fi
  if [ -z "$STARTED" ]; then
    if vllm_is_ours; then STARTED=1; else rm -f "$OWNED"; fi
    log "vLLM is not answering yet; tmux $VLLM_SESSION exists: waiting for it"
  fi
  local deadline=$(($(date +%s) + VLLM_WAIT))
  until vllm_up; do
    if ! session_exists "$VLLM_SESSION"; then
      log "vLLM: tmux $VLLM_SESSION ended before the server answered (see $VLLM_LOG)"
      STARTED=''
      rm -f "$OWNED"
      return 3
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
      log "vLLM did not answer within $VLLM_WAIT s (see $VLLM_LOG)"
      return 1
    fi
    sleep "$POLL"
  done
  log "vLLM up"
}
stop_vllm() {
  [ -n "$STARTED" ] || return 0
  local others
  others=$(other_sessions | tr '\n' ' ')
  if [ -n "${others// /}" ]; then
    log "vLLM left up: other traffcoco sessions exist ($others)"
  elif vllm_is_ours; then
    tmux kill-session -t "=$VLLM_SESSION" && log "vLLM stopped"
    rm -f "$OWNED"
  else
    rm -f "$OWNED"
    log "vLLM left alone: tmux $VLLM_SESSION is no longer the session this experiment started"
  fi
}

# ---- queue ----
busy=''
for s in ${WAIT[@]+"${WAIT[@]}"}; do
  if session_exists "$s"; then busy="$busy $s"; fi
done
if [ -n "$busy" ]; then log "waiting for tmux$busy to end"; fi
while [ -n "$busy" ]; do
  sleep "$QUEUE_POLL"
  busy=''
  for s in ${WAIT[@]+"${WAIT[@]}"}; do
    if session_exists "$s"; then busy="$busy $s"; fi
  done
done

log "run.sh begins: ${NAMES[*]}"
todo=0
for n in "${NAMES[@]}"; do
  finished "$EXP/$n" || todo=$((todo + 1))
done
if [ "$todo" -gt 0 ] && [ -z "$NO_VLLM" ]; then
  tries=0
  while :; do
    start_vllm
    rc=$?
    [ "$rc" -eq 0 ] && break
    if [ "$rc" -eq 3 ] && [ "$tries" -lt "$VLLM_RETRIES" ]; then
      # A server that dies while starting (another job held the GPU memory) gets a new start; its log is kept.
      tries=$((tries + 1))
      [ -f "$VLLM_LOG" ] && mv "$VLLM_LOG" "$VLLM_LOG.try$tries"
      log "vLLM new start $tries of $VLLM_RETRIES in $VLLM_RETRY_WAIT s (the log of the failed start: $VLLM_LOG.try$tries)"
      sleep "$VLLM_RETRY_WAIT"
      continue
    fi
    stop_vllm
    log "STOPPED: no VLM server, nothing was run"
    exit 1
  done
fi

bad=0
for n in "${NAMES[@]}"; do
  c=$EXP/$n
  if finished "$c"; then continue; fi
  stage=$(sed -n 's/^start_stage=//p' "$c/$MARK" | tail -n 1)
  log "start $n"
  (
    cd "$c" || exit 97
    if [ -f run.log ]; then mv -f run.log run.log.prev; fi
    if ! "$PY" "$HELPER" check "$c" > run.log 2>&1; then
      echo "EXIT 97" >> run.log
      exit 97
    fi
    # This is the command line the watchdog looks for (".venv/bin/python main.py"); keep it as it is.
    PYTHONPATH=$PWD/_stub HF_HUB_OFFLINE=1 nice -n 10 .venv/bin/python main.py ${stage:+--start-stage "$stage"} > run.log 2>&1
    rc=$?
    if [ $rc -eq 0 ] && grep -qE "$FAILURES" run.log; then rc=98; fi
    echo "EXIT $rc" >> run.log
    exit $rc
  )
  rc=$?
  log "end $n EXIT $rc"
  [ $rc -eq 0 ] || bad=1
done
log "ALL DONE"
if [ -z "$NO_VLLM" ]; then stop_vllm; fi
exit $bad
