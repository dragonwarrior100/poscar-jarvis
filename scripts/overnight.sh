#!/usr/bin/env bash
# overnight.sh: run task files one at a time with automatic gates.
# Usage: scripts/overnight.sh task12a task12b task12c
# Never touches main, never pushes. Work lands on a branch named overnight-<stamp>.
set -u
REPO="${REPO:-$HOME/poscar-jarvis}"
cd "$REPO" || exit 1
STAMP=$(date +%Y%m%d-%H%M)
OUT="$HOME/overnight/$STAMP"; mkdir -p "$OUT"
BR="overnight-$STAMP"
DEADLINE_HOURS="${DEADLINE_HOURS:-8}"
PER_TASK_TIMEOUT="${PER_TASK_TIMEOUT:-5400}"
OC_RUN="${OC_RUN:-opencode run --agent backend-coder --auto --archived --print-logs --log-level warn}"
IDLE_SECS="${IDLE_SECS:-600}"
MAX_FILES="${MAX_FILES:-60}"
ALLOW_SAME_COUNT="${ALLOW_SAME_COUNT:-0}"
START=$(date +%s)

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
net_ok() { curl -sS -m 15 -I https://voyager.rc.asu.edu >/dev/null 2>&1; }

run_pytest() {  # prints "<passed> <failed+errors>"
  local out passed failed errors
  out=$(cd "$REPO/backend" && DEV_MOCK=1 ../.venv/bin/pytest -q -p no:warnings 2>&1 | tail -5)
  passed=$(echo "$out" | grep -oE '[0-9]+ passed' | head -1 | grep -oE '[0-9]+')
  failed=$(echo "$out" | grep -oE '[0-9]+ failed' | head -1 | grep -oE '[0-9]+')
  errors=$(echo "$out" | grep -oE '[0-9]+ errors?' | head -1 | grep -oE '[0-9]+')
  echo "${passed:-0} $(( ${failed:-0} + ${errors:-0} ))"
}

GATE_FAIL=""; GATE_P=0
gate_check() {  # args: before_commit before_count task
  local bc="$1" bn="$2" t="$3" diff nfiles P B
  GATE_FAIL=""
  git add -A
  diff=$(git diff --cached --name-status "$bc")
  nfiles=$(echo "$diff" | grep -c .)
  [ "$(git branch --show-current)" = "$BR" ] || GATE_FAIL+="branch changed; "
  [ -f "tasks/blocked_$t.md" ] && GATE_FAIL+="agent reported it was blocked (tasks/blocked_$t.md); "
  echo "$diff" | grep -qE '(\.venv/|node_modules/|\.pyc$|\.egg-info)' && GATE_FAIL+="junk files staged; "
  echo "$diff" | grep -E '^(M|D|R[0-9]*)[[:space:]]+backend/tests/' | grep -q . && GATE_FAIL+="existing test files modified or deleted; "
  echo "$diff" | grep -E '^[A-Z][0-9]*[[:space:]]+(tasks/|AGENTS\.md|SPEC_|\.github/)' | grep -v 'tasks/blocked_' | grep -q . && GATE_FAIL+="protected files touched; "
  [ "$nfiles" -le "$MAX_FILES" ] || GATE_FAIL+="too many files changed ($nfiles); "
  read -r P B <<< "$(run_pytest)"
  GATE_P="$P"
  [ "$B" = "0" ] || GATE_FAIL+="$B failing tests or errors; "
  [ "$P" -ge "$bn" ] || GATE_FAIL+="test count fell ($bn -> $P); "
  if [ "$ALLOW_SAME_COUNT" != "1" ]; then
    [ "$P" -gt "$bn" ] || GATE_FAIL+="no new tests were added; "
  fi
  (cd backend && ../.venv/bin/python -c "import app.main" >/dev/null 2>&1) || GATE_FAIL+="import app.main failed; "
  if echo "$diff" | grep -qE '[[:space:]]frontend/'; then
    (cd frontend && npm run build >/dev/null 2>&1) || GATE_FAIL+="frontend build failed; "
  fi
}

run_agent() {  # args: prompt logfile. Runs the agent in its own process group with an overall timeout and an idle watchdog.
  local prompt="$1" lf="$2" pid start now last
  : > "$lf"
  setsid $OC_RUN "$prompt" > "$lf" 2>&1 &
  pid=$!
  start=$(date +%s)
  while kill -0 "$pid" 2>/dev/null; do
    sleep "${POLL_SECS:-10}"
    now=$(date +%s)
    last=$(stat -c %Y "$lf" 2>/dev/null || echo "$now")
    if [ $(( now - start )) -gt "$PER_TASK_TIMEOUT" ]; then
      log "task timeout after ${PER_TASK_TIMEOUT}s; killing the agent"
      kill -TERM -- "-$pid" 2>/dev/null; sleep 3; kill -KILL -- "-$pid" 2>/dev/null; break
    fi
    if [ $(( now - last )) -gt "$IDLE_SECS" ]; then
      log "no output for ${IDLE_SECS}s; killing the agent (it has finished or is stuck)"
      kill -TERM -- "-$pid" 2>/dev/null; sleep 3; kill -KILL -- "-$pid" 2>/dev/null; break
    fi
  done
  wait "$pid" 2>/dev/null
}

on_branch_or_die() {  # refuse to commit or reset anywhere except the overnight branch
  local now; now=$(git branch --show-current)
  if [ "$now" != "$BR" ]; then
    log "SAFETY STOP: current branch is '$now' but the runner expects '$BR'. NOT committing or resetting anything."
    echo "| (stopped) | branch changed during the run | | | |" >> "$OUT/SUMMARY.md"
    exit 2
  fi
}

save_failed() {  # args: task attempt reason before_commit
  on_branch_or_die
  git add -A
  git commit -qm "FAILED attempt $1 a$2: $3" --no-verify >/dev/null 2>&1
  git branch -f "fail/$STAMP-$1-a$2" >/dev/null 2>&1
  git reset -q --hard "$4"
}

[ $# -ge 1 ] || { echo "usage: $0 task12a task12b ..."; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "working tree is not clean; commit or stash first"; exit 1; }
for T in "$@"; do [ -f "tasks/$T.md" ] || { echo "missing tasks/$T.md"; exit 1; }; done
net_ok || { echo "cannot reach voyager.rc.asu.edu"; exit 1; }
read -r P0 B0 <<< "$(run_pytest)"
{ [ "$B0" = "0" ] && [ "$P0" -gt 0 ]; } || { echo "baseline is not green ($P0 passed, $B0 failing)"; exit 1; }
git switch -q -c "$BR" || exit 1
git tag -f "pre-$STAMP" >/dev/null
log "start: branch $BR, baseline $P0 passed, tasks: $*"
echo "| task | result | tests before -> after | attempts | minutes |" > "$OUT/SUMMARY.md"
echo "|---|---|---|---|---|" >> "$OUT/SUMMARY.md"

EXPIRED=0
for T in "$@"; do
  [ -e "$HOME/overnight/STOP" ] && { log "STOP file found"; break; }
  if [ $(( $(date +%s) - START )) -gt $(( DEADLINE_HOURS * 3600 )) ]; then log "deadline reached, not starting $T"; break; fi
  for i in $(seq 1 30); do net_ok && break; log "no connection to Voyager, waiting ($i/30)"; sleep 60; done
  net_ok || { log "connection never came back"; break; }

  BC=$(git rev-parse HEAD)
  read -r BN _ <<< "$(run_pytest)"
  T0=$(date +%s); ok=0; attempt=1; RETRY_NOTE=""
  while [ $attempt -le 2 ] && [ $ok -eq 0 ]; do
    PROMPT="Read tasks/$T.md and do exactly what it says. Rules for this unattended run: never ask questions (nobody is here); if you are blocked, write what blocked you to tasks/blocked_$T.md and stop. Do not modify or delete any existing test file; only add new test files. Do not edit tasks/, AGENTS.md, SPEC_*.md or .github/. Do not run git commit, git checkout, git switch or git push; the runner commits. Never read whole large files: use grep -n and read only the functions you need. Write tests with literal expectations, not values computed from the code under test. Before finishing run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q -p no:warnings and print the final pytest line. $RETRY_NOTE"
    log "$T attempt $attempt: running"
    run_agent "$PROMPT" "$OUT/$T.attempt$attempt.log"
    if grep -qiE "sign-in has expired|authentication failed" "$OUT/$T.attempt$attempt.log"; then
      log "LOGIN EXPIRED, stopping. Run: opencode auth login voyager"; EXPIRED=1; break
    fi
    gate_check "$BC" "$BN" "$T"
    if [ -z "$GATE_FAIL" ]; then
      on_branch_or_die
      git commit -qm "overnight: $T" --no-verify
      ok=1; log "$T passed the gates ($BN -> $GATE_P tests)"
    else
      log "$T attempt $attempt FAILED gates: $GATE_FAIL"
      save_failed "$T" "$attempt" "$GATE_FAIL" "$BC"
      RETRY_NOTE="A previous attempt failed these automatic checks: $GATE_FAIL The repository has been reset to the start of the task. Do the task again and fix these problems."
      attempt=$((attempt + 1))
    fi
  done
  MIN=$(( ($(date +%s) - T0) / 60 ))
  if [ $ok -eq 1 ]; then
    echo "| $T | PASSED | $BN -> $GATE_P | $attempt | $MIN |" >> "$OUT/SUMMARY.md"
  else
    echo "| $T | FAILED | $BN -> $BN | 2 | $MIN |" >> "$OUT/SUMMARY.md"
    if [ "${CONTINUE_ON_FAIL:-0}" = "1" ]; then log "$T failed; continuing with the next task"; else log "STOPPING: $T did not pass; later tasks may depend on it"; break; fi
  fi
  [ $EXPIRED -eq 1 ] && break
done
[ $EXPIRED -eq 1 ] && echo "| (stopped) | login expired | | | |" >> "$OUT/SUMMARY.md"
log "finished. Summary: $OUT/SUMMARY.md  Branch: $BR  (main untouched, nothing pushed)"
cat "$OUT/SUMMARY.md"
