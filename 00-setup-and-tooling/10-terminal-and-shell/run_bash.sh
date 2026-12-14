#!/usr/bin/env bash
# Git Bash on Windows, launched from the repository root.
set -euo pipefail
shopt -s expand_aliases
lab=00-setup-and-tooling/10-terminal-and-shell
python=.venv/Scripts/python.exe
work="$lab/work/bash"
source "$lab/shell_tools.sh"
mkdir -p "$work"

"$python" -B "$lab/main.py" simulate > "$work/metrics.log" 2> "$work/events.log" &
worker=$!
wait "$worker"
lab_losses "$work/metrics.log" > "$work/losses.txt"
test "$(wc -l < "$work/losses.txt")" -eq 100
lab_tail "$work/metrics.log"
"$python" -B "$lab/main.py" summarize < "$work/metrics.log" | tee "$work/summary.txt"

# wc can successfully count rows from an interrupted producer.
set +o pipefail
"$python" -B "$lab/main.py" simulate --fail-at 4 2> "$work/failure.log" |
    grep '^epoch=' | wc -l > "$work/count.txt"
# Capture both status variables before any other command changes them.
result=("$?" "${PIPESTATUS[@]}")
echo "Default: rows=$(cat "$work/count.txt") statuses=${result[*]:1} pipeline=${result[0]}"
test "${result[*]}" = '0 3 0 0'
test "$(cat "$work/count.txt")" -eq 3

set -o pipefail
status=0
"$python" -B "$lab/main.py" simulate --fail-at 4 2> "$work/failure.log" |
    grep '^epoch=' | wc -l > "$work/count.txt" || status=$?
echo "With pipefail: pipeline=$status"
test "$status" -eq 3
laberrors "$work/failure.log"
