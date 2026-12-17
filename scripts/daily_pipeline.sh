#!/usr/bin/env bash
#
# Full daily pipeline: update data → patch scores → rebuild dataset →
# export predictions to JSON → git push → triggers Vercel deploy.
#
# Scheduled by launchd (06:00 daily) or run manually.
#
# Usage: daily_pipeline.sh [morning|afternoon]
#   morning   (default, 06:00 Taipei = 18:00 ET the previous day): fetch today's
#             stats table (holds games through two US days ago), scores, odds.
#   afternoon (15:00 Taipei = 03:00 ET, all of yesterday's games final): re-fetch
#             today's stats table so pre-game features include every game through
#             yesterday, refresh lines, re-export. Without it, games tipping before
#             18:00 ET (128 of 1,207 in 2026-27) freeze with a one-day-stale table
#             and 30-hour-old lines.

set -euo pipefail

MODE="${1:-morning}"
case "$MODE" in
    morning|afternoon) ;;
    *) echo "unknown mode: $MODE (morning|afternoon)" >&2; exit 2 ;;
esac

# The 2026-10-19 06:00 run took 2 h 54 min for ~2 min of work: the laptop was asleep on
# battery, launchd started the job inside a 12 s dark wake, and the process was frozen
# between dark wakes (collect_referee_data 06:06 -> 08:19, Create_Games 2426 s vs 67 s).
# Re-exec under caffeinate so the run holds a no-idle-sleep assertion from its first
# step to the final OK line (-i idle, -m disk). It cannot wake a sleeping Mac (that
# needs mains power or a pmset wake schedule), only keep an awake one awake.
# 2026-10-25: ON AC the 06:00 run still took 22 min for ~2 min of work. pmset -g log:
# 06:00:21 DarkWake (AC, 45 s) -> 06:01:06 'Maintenance Sleep' -> 06:09:24 DarkWake
# (45 s) -> 06:10:09 Sleep -> 06:21:32 DarkWake -> 06:22:12 OK. A dark wake ends with a
# *maintenance* sleep that -i (idle sleep only) does not block; -s (PreventSystemSleep)
# does, and it is valid exactly when on AC. On battery -s is ignored (man caffeinate),
# so it costs nothing there and the power line below still explains those mornings.
if [ -z "${NBA_ML_CAFFEINATED:-}" ] && [ -x /usr/bin/caffeinate ] && [ -f "$0" ]; then
    export NBA_ML_CAFFEINATED=1
    exec /usr/bin/caffeinate -i -m -s /bin/bash "$0" "$@"
fi
# bash 3.2 (macOS /bin/bash) + `set -u`: expanding an EMPTY array with "${ARR[@]}"
# is a fatal "unbound variable" (fixed only in bash 4.4). Keep the flag as a plain
# string and expand it unquoted (it holds no spaces), so morning mode passes nothing.
REFRESH_FLAG=""
if [ "$MODE" = "afternoon" ]; then
    REFRESH_FLAG="--refresh-latest"
fi

PROJECT_DIR="/Users/lchao/Documents/projects/NBA-Machine-Learning-Sports-Betting"
LOG_DIR="$HOME/Library/Logs/nba-ml"
mkdir -p "$LOG_DIR"

LOG_FILE="$LOG_DIR/pipeline-$(date +%Y-%m).log"
STAMP=$(date '+%Y-%m-%d %H:%M:%S')
echo "===== $STAMP daily_pipeline start ($MODE) =====" >> "$LOG_FILE"
# On battery a closed MacBook only gets 2 s dark wakes every ~16 min (pmset -g log,
# 2026-10-24: 06:13:30 DarkWake -> 06:13:32 Sleep -> 06:29:36 DarkWake ...), so every
# step below stalls for a multiple of ~960 s. caffeinate -s is AC-only; nothing in
# this script can fix it. Record the power source so the log explains a 3 h run.
# 2026-12-14: no `head -1` here. With a low battery pmset prints an extra
# "Battery Warning" line; head exits first, pmset gets SIGPIPE and pipefail +
# set -e abort the whole run with exit 141 before the first step. sed reads it all.
POWER_SRC="${NBA_ML_POWER_SOURCE:-$( (pmset -g batt 2>/dev/null || true) | sed -n "1s/Now drawing from //p")}"
echo "--- power: $POWER_SRC ---" >> "$LOG_FILE"
# 2026-11-16 06:00 (battery, asleep, 9th of 9 such mornings): Patch_Scores 646 s,
# collect_referee_data 1033 s, Create_Games 2069 s, so Export_JSON finished 07:18,
# after the 23:00Z tips, and two games froze on the previous day's line instead of
# the 22:17Z closing snapshot. On a battery morning skip the two steps the export
# does not read (referee crews, dataset.sqlite rebuild + leak guard); the 15:00 run
# does both anyway. NBA_ML_BATTERY_LEAN=0 turns this off.
BATTERY_LEAN=0
case "$POWER_SRC" in
    *Battery*)
        if [ "$MODE" = "morning" ] && [ "${NBA_ML_BATTERY_LEAN:-1}" != "0" ]; then
            BATTERY_LEAN=1
            echo "--- battery morning: lean run (skip collect_referee_data, Create_Games, leak_guard) ---" >> "$LOG_FILE"
        fi
        ;;
esac

notify_fail() {
    local step="$1"
    /usr/bin/osascript -e "display notification \"Step failed: $step\" with title \"NBA-ML Pipeline\" sound name \"Basso\"" || true
}

# Any exit that is not the final OK line (set -e/-u aborts outside run_step, a kill
# from a sleeping laptop, a missing .venv) gets a FAILED marker in the log and a
# notification; otherwise the log just ends after "start" and nobody notices.
PIPELINE_OK=0
on_exit() {
    local rc=$?
    if [ "$PIPELINE_OK" -ne 1 ]; then
        # bash 3.2 reports rc=0 inside the trap after a set -u abort and would then
        # exit 0 (launchd sees success); force a failure status.
        [ "$rc" -eq 0 ] && rc=1
        echo "===== $(date '+%Y-%m-%d %H:%M:%S') FAILED (exit $rc, unexpected abort) =====" >> "$LOG_FILE"
        notify_fail "unexpected abort (exit $rc)"
        exit "$rc"
    fi
}
trap on_exit EXIT

cd "$PROJECT_DIR"
# shellcheck disable=SC1091
source .venv/bin/activate
export PYTHONPATH="$PROJECT_DIR"

# Each step logs its start time and elapsed seconds: the 2026-10-17 06:00 run took
# 535 s against ~150 s on the two days before and the log could not say which step
# was slow (likely a sluggish stats.nba.com request; see the 30 s timeout in tools.py).
run_step() {
    local name="$1"; shift
    local t0
    t0=$(date +%s)
    echo "--- $name ($(date '+%H:%M:%S')) ---" >> "$LOG_FILE"
    if ! "$@" >> "$LOG_FILE" 2>&1; then
        notify_fail "$name"
        echo "===== $(date '+%Y-%m-%d %H:%M:%S') FAILED at $name after $(( $(date +%s) - t0 )) s =====" >> "$LOG_FILE"
        PIPELINE_OK=1   # already logged + notified; keep the EXIT trap quiet
        exit 1
    fi
    echo "--- $name done in $(( $(date +%s) - t0 )) s ---" >> "$LOG_FILE"
}

# 0. Wait for the network. The 2026-10-23 06:00 run had no DNS for its whole 3 h 17 min
# (every host "nodename nor servname provided"): Get_Advanced_Data and Get_Odds_Data
# burned 28 min in retries, Create_Games rebuilt from stale tables, Git_Push failed and
# the first model slate shipped nothing. Wi-Fi after a wake can take minutes to
# re-associate; probe a host the pipeline needs and wait up to NBA_ML_NET_WAIT_MAX
# seconds (default 10 min) before the first fetch. Never fatal: a run with no network
# still writes its FAILED marker where the steps fail, and the probe is skipped
# when the budget is 0 (tests).
NET_WAIT_MAX="${NBA_ML_NET_WAIT_MAX:-600}"
net_up() {
    /usr/bin/curl -sS -m 8 -o /dev/null -A "Mozilla/5.0" \
        "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json" >/dev/null 2>&1
}
if [ "$NET_WAIT_MAX" -gt 0 ]; then
    t_net=$(date +%s)
    if ! net_up; then
        echo "--- network not reachable at $(date '+%H:%M:%S'); waiting up to ${NET_WAIT_MAX}s ---" >> "$LOG_FILE"
        while ! net_up; do
            if [ $(( $(date +%s) - t_net )) -ge "$NET_WAIT_MAX" ]; then
                echo "WARNING: network still unreachable after ${NET_WAIT_MAX}s; continuing anyway" >> "$LOG_FILE"
                notify_fail "network unreachable for ${NET_WAIT_MAX}s"
                break
            fi
            sleep 20
        done
        echo "--- network wait ended after $(( $(date +%s) - t_net )) s ---" >> "$LOG_FILE"
    fi
fi

# 0b. Battery morning: freeze first. 2026-11-20 06:10 (battery, asleep, the first real
# lean run): Get_Advanced_Data 939 s + Get_Odds_Data 1866 s ran before update_odds
# (06:57, itself 1 h 53 min of 2 s dark wakes), so the export that freezes the
# pre-game lines finished 08:58:42 Taipei -- 78 seconds before four 01:00Z tips. A
# 00:30Z slate would have frozen on the previous afternoon's opener. The freeze needs
# only the line refresh and the export, so on a lean run do those two before any other
# fetch; the normal steps below then repeat them (update_odds skips tipped games, the
# export never rewrites a locked block). Never fatal.
if [ "$BATTERY_LEAN" -eq 1 ]; then
    t_ff=$(date +%s)
    echo "--- freeze_first: update_odds --db-only + Export_JSON ($(date '+%H:%M:%S')) ---" >> "$LOG_FILE"
    python scripts/update_odds.py --db-only >> "$LOG_FILE" 2>&1 || echo "WARNING: freeze_first update_odds failed" >> "$LOG_FILE"
    python scripts/export_predictions.py >> "$LOG_FILE" 2>&1 || echo "WARNING: freeze_first export failed" >> "$LOG_FILE"
    echo "--- freeze_first done in $(( $(date +%s) - t_ff )) s ---" >> "$LOG_FILE"
fi

# 1. Update raw data (regular season + playoff stats snapshots).
cd src/Process-Data
run_step "Get_Data"           python -m Get_Data $REFRESH_FLAG
run_step "Get_Advanced_Data"  python -m Get_Advanced_Data $REFRESH_FLAG   # CRITICAL: 28 ADV_ features for 175-feature ATS model
run_step "Get_Odds_Data"      python -m Get_Odds_Data
run_step "Get_Playoffs_Data"  python -m Get_Playoffs_Data || true
cd "$PROJECT_DIR"

# 2. Patch final scores for recent days (sbrscrape).
run_step "Patch_Scores"  python scripts/patch_scores.py

# 2a. Refresh the lines of unplayed games (non-blocking). Get_Odds_Data only inserts a
# date once, so without this the line frozen pre-tip would be the one captured a day
# or more earlier; also logs odds_history snapshots (spread_first/last/move).
echo "--- update_odds --db-only ($(date '+%H:%M:%S')) ---" >> "$LOG_FILE"
python scripts/update_odds.py --db-only >> "$LOG_FILE" 2>&1 || echo "WARNING: update_odds --db-only failed" >> "$LOG_FILE"

# 2a-2. Real closing lines of finished games (non-blocking, incremental) for the CLV block
# of frozen_record.json. Skipped on a lean battery run; the next run picks them up.
if [ "$BATTERY_LEAN" -eq 0 ]; then
    echo "--- collect_closing_lines ($(date '+%H:%M:%S')) ---" >> "$LOG_FILE"
    python scripts/collect_closing_lines.py >> "$LOG_FILE" 2>&1 || echo "WARNING: collect_closing_lines failed" >> "$LOG_FILE"
fi

# 2b. Collect referee data for recent days (builds historical ATS profiles). Morning only.
if [ "$MODE" = "morning" ] && [ "$BATTERY_LEAN" -eq 0 ]; then
    t_ref=$(date +%s)
    echo "--- collect_referee_data ($(date '+%H:%M:%S')) ---" >> "$LOG_FILE"
    python scripts/collect_referee_data.py --days-back 3 >> "$LOG_FILE" 2>&1 || true
    echo "--- collect_referee_data done in $(( $(date +%s) - t_ref )) s ---" >> "$LOG_FILE"
fi

# 3. Derive playoff series state from updated odds (idempotent).
run_step "Get_Series_State" python src/Process-Data/Get_Series_State.py --all-seasons || true

if [ "$BATTERY_LEAN" -eq 0 ]; then
    # 4. Rebuild the merged dataset (now includes is_playoff + series cols).
    run_step "Create_Games"  python src/Process-Data/Create_Games.py

    # 4b. Leak guard (non-blocking): flag any dataset row whose stats already count its own game.
    echo "--- leak_guard ($(date '+%H:%M:%S')) ---" >> "$LOG_FILE"
    if ! python scripts/audit_feature_leak.py --dataset-only --seasons 2025-26 2026-27 >> "$LOG_FILE" 2>&1; then
        echo "WARNING: leak guard found dataset rows that include their own game" >> "$LOG_FILE"
        /usr/bin/osascript -e 'display notification "Leak guard: dataset rows include their own game" with title "NBA-ML Pipeline"' || true
    fi
fi

# 4c. A lean run still has to rebuild the dataset when Get_Odds_Data just priced games it
# does not hold: the models read dataset.sqlite, so those games would be frozen with lines
# but no prediction (2026-12-15: 10 of 11 games, rebuilt by hand 13 min before tip-off).
# Export first, so the games that do have rows lock the refreshed line even if the
# rebuild stalls in dark wakes. Never fatal: step 5 exports whatever is there.
if [ "$BATTERY_LEAN" -eq 1 ]; then
    rc_missing=0
    python scripts/missing_dataset_games.py >> "$LOG_FILE" 2>&1 || rc_missing=$?
    if [ "$rc_missing" -eq 10 ]; then
        t_lr=$(date +%s)
        echo "--- lean rebuild: priced games without a dataset row ($(date '+%H:%M:%S')) ---" >> "$LOG_FILE"
        python scripts/export_predictions.py >> "$LOG_FILE" 2>&1 || echo "WARNING: pre-rebuild export failed" >> "$LOG_FILE"
        python src/Process-Data/Create_Games.py >> "$LOG_FILE" 2>&1 || echo "WARNING: lean Create_Games failed" >> "$LOG_FILE"
        echo "--- lean rebuild done in $(( $(date +%s) - t_lr )) s ---" >> "$LOG_FILE"
    elif [ "$rc_missing" -ne 0 ]; then
        echo "WARNING: missing_dataset_games failed (exit $rc_missing)" >> "$LOG_FILE"
    fi
fi

# 5. Export predictions to static JSON for Vercel.
run_step "Export_JSON"   python scripts/export_predictions.py

# 6. Git commit & push web/data/ to trigger Vercel deploy.
cd "$PROJECT_DIR"
# 2026-12-14: both runs FAILED at Git_Push after 0 s ("Could not resolve hostname
# github.com") right after a battery wake, although every fetch step before it had
# worked; DNS came back within minutes. Retry the push a few times before giving up,
# and push a commit an earlier run left behind even when this run changed nothing
# (before, a stranded commit waited for the next run that had new data).
PUSH_TRIES="${NBA_ML_PUSH_TRIES:-5}"
PUSH_RETRY_WAIT="${NBA_ML_PUSH_RETRY_WAIT:-60}"
push_retry() {
    local n=1
    until "$@"; do
        if [ "$n" -ge "$PUSH_TRIES" ]; then
            return 1
        fi
        echo "push attempt $n failed at $(date '+%H:%M:%S'); retrying in ${PUSH_RETRY_WAIT}s"
        n=$(( n + 1 ))
        sleep "$PUSH_RETRY_WAIT"
    done
}
HAVE_CHANGES=1
if git diff --quiet web/data/ 2>/dev/null; then
    HAVE_CHANGES=0
fi
AHEAD=$(git rev-list --count origin/master..HEAD 2>/dev/null || echo 0)
if [ "$HAVE_CHANGES" -eq 0 ] && [ "${AHEAD:-0}" -eq 0 ]; then
    echo "No changes in web/data/, skipping push." >> "$LOG_FILE"
else
  if [ "$HAVE_CHANGES" -eq 0 ]; then
    echo "No changes in web/data/, but $AHEAD unpushed commit(s) from an earlier run: pushing." >> "$LOG_FILE"
  else
    git add web/data/
    COMMIT_PREFIX="daily update"
    if [ "$MODE" = "afternoon" ]; then
        COMMIT_PREFIX="afternoon update"
    fi
    git commit -m "$COMMIT_PREFIX $(date +%Y-%m-%d)

Co-Authored-By: Claude <noreply@anthropic.com>" >> "$LOG_FILE" 2>&1
  fi
    # launchd cannot unlock the macOS Keychain, so the HTTPS osxkeychain helper
    # fails with "Device not configured" (-25320). Push over SSH with a dedicated
    # passphrase-less deploy key when it exists; fall back to plain push otherwise.
    DEPLOY_KEY="$HOME/.ssh/nba-ml-deploy"
    if [ -f "$DEPLOY_KEY" ]; then
        # 2026-11-16 06:00 (battery, asleep): the push sat in a dead TCP session from
        # 07:18 until the kernel gave up at 13:22 ("Read from remote host github.com:
        # Operation timed out", 6 h 4 min). ServerAlive* makes ssh drop a silent peer
        # after ~60 s and ConnectTimeout bounds the handshake; run_step then logs the
        # FAILED marker and the 15:00 run pushes the commit (it did today, by luck of
        # the hang ending first).
        export GIT_SSH_COMMAND="ssh -F /dev/null -i $DEPLOY_KEY -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=$HOME/.ssh/nba-ml-known_hosts -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o ServerAliveInterval=15 -o ServerAliveCountMax=4"
        # Push through the named remote (pushurl override) so refs/remotes/origin/master
        # is updated; pushing to a raw URL leaves `git status` showing a phantom "ahead".
        run_step "Git_Push" push_retry git -c remote.origin.pushurl=git@github.com:freshtoastman/NBA-Machine-Learning-Sports-Betting.git push origin HEAD:master
    else
        run_step "Git_Push" push_retry git push
    fi
fi

PIPELINE_OK=1
echo "===== $(date '+%Y-%m-%d %H:%M:%S') daily_pipeline OK ($MODE) =====" >> "$LOG_FILE"
