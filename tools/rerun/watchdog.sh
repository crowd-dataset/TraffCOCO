#!/bin/bash
# Stall watchdog for a queue started with run.sh (rerun harness; tools/rerun/README.md).
#
#   watchdog.sh EXP SESSION [--limit SECONDS] [--poll SECONDS] [--once] [--dry-run]
#
#   EXP              the experiment folder (its progress.log tells which run folder is running)
#   SESSION          the tmux session run.sh runs in; the watchdog ends when that session is gone
#   --limit SECONDS  how long run.log may stay silent before the run is ended (default 7200, two hours)
#   --poll SECONDS   time between two looks (default 300)
#   --once           look once and leave (no tmux session is needed): for a check by hand and for tests
#   --dry-run        only say what would be ended
#
# When the run.log of the folder that is running has not grown for longer than the limit, the watchdog ends the
# pipeline process of that folder: it sends TERM, and KILL if the same process is still there ten minutes later.
# run.sh then writes the folder's EXIT line and goes on with the next folder. Only a process of this user whose
# command line is ".venv/bin/python main.py" AND whose working directory is that very run folder is ended. Nothing
# is killed by name, and no tmux session is touched: the watchdog only asks whether SESSION still exists.
#
# Start it beside the queue:  tmux new -d -s traffcoco-<task id>-watchdog "bash tools/rerun/watchdog.sh EXP SESSION"
# It needs Linux (/proc).

set -u
die() { echo "watchdog.sh: $*" >&2; exit 2; }
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}" >&2; exit 2; }

[ $# -ge 2 ] || usage
EXP=$1 SES=$2
shift 2
[ -n "$EXP" ] || die "the experiment folder (first argument) is empty"
[ -n "$SES" ] || die "the tmux session name (second argument) is empty"
LIMIT=7200 POLL=300 AFTER=${WATCHDOG_AFTER:-600} ONCE='' DRY=''
while [ $# -gt 0 ]; do
  case $1 in
    --limit | --poll)
      { [ $# -ge 2 ] && [[ $2 =~ ^[1-9][0-9]*$ ]]; } || die "$1 needs a number of seconds"
      if [ "$1" = --limit ]; then LIMIT=$2; else POLL=$2; fi
      shift 2
      ;;
    --once) ONCE=1 && shift ;;
    --dry-run) DRY=1 && shift ;;
    -h | --help) usage ;;
    *) die "unknown argument: $1" ;;
  esac
done
[ -d "$EXP" ] || die "the experiment folder $EXP does not exist"
EXP=$(cd "$EXP" && pwd -P)
P=$EXP/progress.log
[ -d /proc/self ] || die "this needs /proc (Linux) to tell which folder a process works in"

log() { echo "$(date '+%F %T') $*" >> "$P"; }
mtime() { stat -c %Y "$1"; }
# The run folder that is running: the last "start NAME" line of progress.log without an "end NAME" after it.
current() {
  [ -f "$P" ] || return 0
  awk '$3 == "start" && NF == 4 { cur = $4 } $3 == "end" && $4 == cur { cur = "" } END { print cur }' "$P"
}
# Pipeline processes of this user whose working directory is exactly the folder.
pipeline_pids() {
  local p
  for p in $(pgrep -u "$(id -u)" -f '\.venv/bin/python main\.py'); do
    if [ "$(readlink "/proc/$p/cwd" 2>/dev/null)" = "$1" ]; then echo "$p"; fi
  done
}

asked=' ' asked_in='' # pids that already got TERM, and the run folder they belong to
while [ -n "$ONCE" ] || tmux has-session -t "=$SES" 2>/dev/null; do
  c=$(current)
  if [ "$c" != "$asked_in" ]; then asked=' ' asked_in=$c; fi
  if [ -n "$c" ] && [[ $c =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] && [ -f "$EXP/$c/run.log" ]; then
    age=$(($(date +%s) - $(mtime "$EXP/$c/run.log")))
    if [ "$age" -gt "$LIMIT" ]; then
      acted=''
      for p in $(pipeline_pids "$EXP/$c"); do
        sig=TERM
        case $asked in *" $p "*) sig=KILL ;; esac
        if [ -n "$DRY" ]; then
          echo "would end pid $p with $sig: $c silent for $age s"
          continue
        fi
        log "watchdog: $c silent for $age s, ending pid $p ($sig)"
        kill "-$sig" "$p"
        asked="$asked$p "
        acted=1
      done
      if [ -n "$acted" ] && [ -z "$ONCE" ]; then sleep "$AFTER"; fi
    fi
  fi
  if [ -n "$ONCE" ]; then break; fi
  sleep "$POLL"
done
