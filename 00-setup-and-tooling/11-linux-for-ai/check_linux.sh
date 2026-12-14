#!/usr/bin/env bash
# Container-only checks. All working files live on the temporary filesystem.
set -euo pipefail
export LC_ALL=C
umask 027
test "$(id -u)" = 10001
test "$(id -g)" = 10001
test -f /.dockerenv
app=$PWD/main.py
source_csv=$PWD/../09-data-management/data/tickets.csv
printf 'Account: %s | UID=%s GID=%s\n' "$(whoami)" "$(id -u)" "$(id -g)"
dpkg-query -W -f='${Package}: ${Status}\n' curl procps
stat -c 'Input: %a %U:%G' "$source_csv"
test -r "$source_csv"
test ! -w "$source_csv"
test "$(stat -c '%a %U:%G' "$source_csv")" = '640 root:lab'
python "$app" mode 640
python "$app" mode 750

cd "$(mktemp -d)"
mkdir -p inbox results
touch results/.pending
cp "$source_csv" inbox/tickets.csv
chmod 640 inbox/tickets.csv

# Directory read permission lists names. Search permission resolves a child name.
chmod 400 inbox
test -r inbox
test ! -x inbox
printf 'Directory %s lists: ' "$(stat -c %a inbox)"
ls -1 inbox
status=0
python "$app" report inbox/tickets.csv > denied.json 2> access.log || status=$?
test "$status" -eq 3
test ! -s denied.json
grep '^Permission denied' access.log
chmod u+x inbox
printf 'Directory %s | file %s\n' "$(stat -c %a inbox)" "$(stat -c %a inbox/tickets.csv)"
test "$(stat -c %a inbox)" = 500
test "$(stat -c %a inbox/tickets.csv)" = 640

# A spelling error now fails differently, even though the directory is traversable.
status=0
python "$app" report inbox/Tickets.csv > missing.json 2> case.log || status=$?
test "$status" -eq 4
grep '^File not found' case.log
find inbox -type f -name '*.csv'
head -n 1 inbox/tickets.csv
tail -n 1 inbox/tickets.csv
python "$app" report inbox/tickets.csv > results/.pending
mv results/.pending results/report.json
test "$(stat -c %a results/report.json)" = 640
cat results/report.json

# Reverse the first experiment. A known filename still works without listing.
chmod u-r inbox
if ls -1 inbox > names.txt 2> listing.log; then
    echo 'Unexpected directory listing.' >&2
    exit 1
fi
grep -q 'Permission denied' listing.log
python "$app" report inbox/tickets.csv > known.json
cmp known.json results/report.json
printf 'Directory %s | listing denied | known file readable\n' "$(stat -c %a inbox)"
chmod u+r inbox

df -h .
du -sh inbox results

# Expose only the report inside the container loopback interface.
python -m http.server 8000 --bind 127.0.0.1 --directory results > server.log 2>&1 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true' EXIT
for attempt in {1..100}; do
    if grep -q '^Serving HTTP on ' server.log; then break; fi
    sleep 0.05
done
if ! grep -q '^Serving HTTP on ' server.log; then
    cat server.log >&2
    echo 'The local server did not become ready.' >&2
    exit 1
fi
curl --silent --show-error --fail --noproxy '*' --max-time 5 \
    http://127.0.0.1:8000/report.json -o received.json
ps -p "$server" -o user=,comm=
test -r "/proc/$server/status"
python -m json.tool received.json > /dev/null
cmp results/report.json received.json
kill -TERM "$server"
status=0
wait "$server" || status=$?
trap - EXIT
test "$status" -eq 143
echo 'HTTP loopback: exact match | server stopped with SIGTERM'
