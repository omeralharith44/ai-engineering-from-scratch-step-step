FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl procps \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 lab \
    && useradd --uid 10001 --gid lab --create-home --shell /bin/bash worker

WORKDIR /lab/11-linux-for-ai
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY --from=ticketdata tickets.csv ../09-data-management/data/tickets.csv
COPY main.py check_linux.sh ./
COPY tests/ ./tests/
RUN chown root:lab ../09-data-management/data/tickets.csv check_linux.sh \
    && chmod 640 ../09-data-management/data/tickets.csv \
    && chmod 750 check_linux.sh

USER worker:lab
CMD ["./check_linux.sh"]
