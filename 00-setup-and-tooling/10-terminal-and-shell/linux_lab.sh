#!/usr/bin/env bash
# Run only in the disposable lesson container.
set -euo pipefail
cd /lab
mkdir work
cd work
touch metrics.log
tmux new-session -d -s training -x 120 -y 36 bash
trap 'tmux kill-session -t training 2>/dev/null || true' EXIT
tmux split-window -h -t training:0.0 htop
tmux split-window -v -t training:0.1 'tail -n 3 -f metrics.log'

# A temporary terminal client lets this check run without a graphical terminal.
check_attachment() {
    script -qec 'tmux attach-session -t training' /dev/null > /dev/null &
    local client=$!
    for attempt in {1..60}; do
        if [[ $(tmux display-message -p -t training '#{session_attached}') == 1 ]]; then
            tmux detach-client -s training
            wait "$client"
            return 0
        fi
        sleep 0.1
    done
    echo 'Could not attach the terminal client.' >&2
    return 1
}

tmux send-keys -t training:0.0 'set -o pipefail && python -u ../main.py simulate --delay 0.03 2> events.log | tee metrics.log && touch complete' Enter
check_attachment
for attempt in {1..120}; do
    if [[ -f complete ]]; then break; fi
    sleep 0.1
done
test -f complete
test "$(tmux display-message -p -t training '#{session_attached}')" -eq 0
python ../main.py summarize < metrics.log
check_attachment
test "$(tmux list-panes -t training | wc -l)" -eq 3
tmux list-panes -t training -F '#{pane_current_command}' | grep -Fx htop
for attempt in {1..40}; do
    if tmux capture-pane -pt training:0.2 | grep -q '^epoch=100 '; then break; fi
    sleep 0.1
done
tmux capture-pane -pt training:0.2 | grep '^epoch=100 '
echo 'tmux: 3 panes, two client attachments, final row visible in tail'
bash ../transfer.sh
