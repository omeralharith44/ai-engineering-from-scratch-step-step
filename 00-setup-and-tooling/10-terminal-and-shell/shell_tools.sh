#!/usr/bin/env bash
# Source these in the current Bash session only.
lab_losses() {
    grep -E '^epoch=[0-9]+ loss=' "$1" | awk -F= '{ sub(/\r$/, "", $NF); print $NF }'
}

lab_tail() {
    tail -n 3 "$1"
}

alias laberrors='grep -E "^ERROR "'
