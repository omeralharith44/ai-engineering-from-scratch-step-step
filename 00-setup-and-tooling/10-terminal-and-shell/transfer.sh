#!/usr/bin/env bash
# Disposable loopback-only transfer. The container uses --network none.
set -euo pipefail
test -f /lab/work/metrics.log
cd /lab/work
mkdir -p /run/sshd
ssh-keygen -q -t ed25519 -N '' -C '' -f host_key
ssh-keygen -q -t ed25519 -N '' -C '' -f client_key
install -m 644 client_key.pub /run/lab_authorized_keys
printf '[127.0.0.1]:2222 ' > known_hosts
cat host_key.pub >> known_hosts
cat > client.conf <<'CONFIG'
Host lab
    HostName 127.0.0.1
    User runner
    Port 2222
    IdentityFile /lab/work/client_key
    IdentitiesOnly yes
    BatchMode yes
    StrictHostKeyChecking yes
    UserKnownHostsFile /lab/work/known_hosts
CONFIG
/usr/sbin/sshd -f /dev/null -h /lab/work/host_key -p 2222 \
    -o ListenAddress=127.0.0.1 -o AllowUsers=runner -o PermitRootLogin=no \
    -o PasswordAuthentication=no -o AuthenticationMethods=publickey \
    -o AuthorizedKeysFile=/run/lab_authorized_keys \
    -o 'Subsystem=sftp internal-sftp' -o PidFile=/run/lab_sshd.pid
ssh -F client.conf lab 'mkdir results'
scp -F client.conf metrics.log lab:results/
rsync -a -e 'ssh -F client.conf' lab:results/ received/
cmp metrics.log received/metrics.log
echo 'SSH loopback: scp upload and rsync download matched byte for byte'
