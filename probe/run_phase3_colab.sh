#!/usr/bin/env bash
# One T4 run of phase3.ipynb with the Colab CLI (0.8.1), in WSL. It needs the owner's yes first.
#
#   bash probe/run_phase3_colab.sh SHA256_PREFIX     # at least 16 digits of the approved notebook's digest
#
# Other projects may use Colab at the same time. This script only ever names its own session, and it stops that
# session on every exit. The results are fetched every 10 minutes, so a lost machine does not lose everything.
#
# Exit codes: 0 the run had no error; 1 it had errors, or its result is missing; 2 wrong call, or the output folder
# exists; 3 another notebook than the approved one; 4 no session; 5 the session name is taken or Colab does not
# answer; 6 the session may still be running, stop it by hand.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WANT="${1:-}"
NAME="${PHASE3_SESSION:-gdv2phase3}"
OUT="${PHASE3_OUT:-$HOME/colab-runs/granite-docling-v2-phase3-${WANT:0:16}}"
FETCH_SECONDS="${PHASE3_FETCH_SECONDS:-600}"
LOST_FETCH_SECONDS="${PHASE3_LOST_FETCH_SECONDS:-60}" # after the connection was lost
STALL_SECONDS="${PHASE3_STALL_SECONDS:-600}"
POLL_SECONDS="${PHASE3_POLL_SECONDS:-15}"
RUN_CELL=phase3-7 # the id of the cell that runs phase3.py
RUN_SECONDS="${PHASE3_RUN_SECONDS:-9600}" # 160 minutes; the notebook stops itself after 150
USAGE_SECONDS="${PHASE3_USAGE_SECONDS:-60}"
SILENCE_SECONDS=1800                      # `colab exec --timeout` is the longest silence, not the length of the run
# Its own error line when the connection to the kernel breaks, perhaps after a carriage return or colour codes.
# A line from the notebook that only mentions it does not match: ours start with `[`.
LOST_LINE=$'^\r*(\e\\[[0-9;]*m)*RuntimeError: Connection was lost\\.'
export PATH="$HOME/.local/bin:$PATH"

# Every call of the CLI has a limit, and SIGKILL follows SIGTERM after 10 seconds.
limit() { timeout -k 10 "$@"; }

say() { echo "[$(date -u +%T)] $*"; }
quiet() { grep -vi 'keyring\|^ *$'; }

# The line of our session; nothing when it is not there. Fails when the list cannot be read.
own_line() {
  local list
  list="$(limit 60 colab sessions 2>&1)" || return 1
  grep -q '^\[colab\] No active sessions\|^\[.*\] .* | Hardware:' <<<"$list" || return 1
  grep -F -e "[$NAME] " ${ENDPOINT:+-e "] $ENDPOINT |"} <<<"$list" || true
}

# Through a temporary name, so that a failed download never replaces an earlier good copy. Fails when one did.
fetch() {
  local file failed=0
  for file in "$@"; do
    if limit 300 colab download -s "$NAME" "/content/$file" "$OUT/$file.part" >/dev/null 2>&1 &&
      [ -s "$OUT/$file.part" ]; then
      mv -f "$OUT/$file.part" "$OUT/$file"
      say "fetched $file ($(stat -c %s "$OUT/$file") bytes)"
    else
      rm -f "$OUT/$file.part"
      say "could not fetch $file"
      failed=1
    fi
  done
  return "$failed"
}

# `colab exec` may ignore SIGTERM; `wait` would then block for ever. Once it is reaped its number is
# forgotten, so that no later call can hit another process that got the same number.
end_exec() {
  local try code
  [ -n "${EXEC:-}" ] || return 0
  if kill -0 "$EXEC" 2>/dev/null; then # also true while it is a zombie, whose number is still ours
    kill "$EXEC" 2>/dev/null
    for try in 1 2 3 4 5 6 7 8 9 10; do
      kill -0 "$EXEC" 2>/dev/null || break
      sleep 1
    done
    kill -0 "$EXEC" 2>/dev/null && kill -9 "$EXEC" 2>/dev/null
  fi
  wait "$EXEC"
  code=$?
  EXEC=""
  return "$code"
}

finished() { grep -q '"finished": true' "$OUT/phase3.json" 2>/dev/null; }

release() {
  local code=$? line try
  trap '' INT TERM HUP
  [ -n "${EXEC:-}" ] && end_exec 2>/dev/null
  for try in 1 2 3 4 5; do
    limit 120 colab stop -s "$NAME" 2>&1 | quiet
    sleep "${PHASE3_STOP_SECONDS:-5}"
    if line="$(own_line)" && [ -z "$line" ]; then
      say "RELEASED: $NAME is gone; other sessions were not touched"
      exit "$code"
    fi
    say "not confirmed after stop attempt $try: ${line:-the list of sessions could not be read}"
  done
  say "WARNING: $NAME ${ENDPOINT:-} may still be running and using units. Stop it by hand."
  exit 6
}

[[ "$WANT" =~ ^[0-9a-f]{16,64}$ ]] || { echo "usage: $0 SHA256_PREFIX (16 to 64 digits)"; exit 2; }
[ -e "$OUT" ] && { echo "the output folder exists: $OUT"; exit 2; }
mkdir -p "$OUT" && cp "$HERE/phase3.ipynb" "$OUT/phase3.ipynb" && cd "$OUT" || exit 2
digest="$(sha256sum phase3.ipynb | cut -d ' ' -f 1)"
[ "${digest:0:${#WANT}}" = "$WANT" ] || { echo "the notebook has another digest: $digest"; rm -r "$OUT"; exit 3; }
ENDPOINT=""
line="$(own_line)" || { echo "cannot list the Colab sessions"; rm -r "$OUT"; exit 5; }
# `colab new` with a name in use would replace the record of that session, and nobody could stop it any more.
[ -z "$line" ] || { echo "the session name is taken: $line"; rm -r "$OUT"; exit 5; }
limit "$USAGE_SECONDS" colab usage 2>&1 | quiet

trap release EXIT
trap 'exit 130' INT TERM HUP
say "new session $NAME"
limit 600 colab new -s "$NAME" --gpu T4 2>&1 | quiet
[ "${PIPESTATUS[0]}" = 0 ] || { echo "colab new failed"; exit 4; }
line="$(own_line)" && ENDPOINT="$(sed -n "s/^\[$NAME\] \([^ ]*\) .*/\1/p" <<<"$line" | head -n 1)"
say "exec on ${ENDPOINT:-an unknown endpoint}"
started=$SECONDS next=$((SECONDS + FETCH_SECONDS)) lost=0 size=0 changed=$SECONDS
colab exec -s "$NAME" -f phase3.ipynb --timeout "$SILENCE_SECONDS" >exec.log 2>&1 &
EXEC=$!
while [ $((SECONDS - started)) -lt "$RUN_SECONDS" ]; do
  sleep "$POLL_SECONDS"
  if [ "$lost" = 0 ] && { ! kill -0 "$EXEC" 2>/dev/null || grep -qE "$LOST_LINE" exec.log; }; then
    end_exec
    say "exec ended with exit code $?"
    # Only when the run itself had started and did not report its end can it still be working.
    grep -q "Executing cell .* - $RUN_CELL\.\.\." exec.log && ! grep -q '^phase3 exit code:' exec.log || break
    say "the connection was lost; following the files instead"
    lost=1 next=$SECONDS changed=$SECONDS
  fi
  [ $SECONDS -ge "$next" ] || continue
  fetch phase3.json
  fetch phase3.log && fresh=1 || fresh=0
  tail -n 1 phase3.log 2>/dev/null
  next=$((SECONDS + FETCH_SECONDS))
  [ "$lost" = 1 ] || continue
  next=$((SECONDS + LOST_FETCH_SECONDS))
  finished && break
  line="$(own_line)" && [ -z "$line" ] && { say "the session is gone"; break; }
  # The log gets a line every minute while the run works. Only a log fetched now counts; failed downloads
  # alone never end a run, RUN_SECONDS and the check above do.
  [ "$fresh" = 1 ] || continue
  now="$(stat -c %s phase3.log)"
  [ "$now" = "$size" ] || { size="$now"; changed=$SECONDS; }
  [ $((SECONDS - changed)) -lt "$STALL_SECONDS" ] || { say "the log has stopped growing"; break; }
done
[ "$lost" = 0 ] && [ -n "$EXEC" ] && kill -0 "$EXEC" 2>/dev/null && say "stopped waiting after $RUN_SECONDS seconds"
fetch phase3.json phase3.log phase3_adapter.zip
limit "$USAGE_SECONDS" colab usage 2>&1 | quiet
ls -la "$OUT"
[ -f phase3.log ] && sed -n '/=== Against the plan ===/,$p' phase3.log
finished || { say "there is no finished phase3.json"; exit 1; }
grep -q '"errors": {}' phase3.json || { say "the run had errors; see phase3.json"; exit 1; }
