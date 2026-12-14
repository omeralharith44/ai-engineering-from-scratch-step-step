FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# No SSH server keys are baked into the image.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       tmux htop rsync openssh-client openssh-server util-linux \
    && rm -f /etc/ssh/ssh_host_* \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/sh --password '*' runner

WORKDIR /lab
ENV TERM=xterm-256color PYTHONDONTWRITEBYTECODE=1
COPY main.py linux_lab.sh transfer.sh ./
CMD ["bash", "linux_lab.sh"]
