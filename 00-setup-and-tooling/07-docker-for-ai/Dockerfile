ARG RUNTIME=standard
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS standard

# Only the optional tensor image needs this large dependency layer.
FROM standard AS tensor
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN python -m pip install --no-cache-dir --only-binary=:all: \
    --index-url "$TORCH_INDEX" torch==2.6.0
RUN python -m pip install --no-cache-dir --only-binary=:all: numpy==2.5.5 \
    && python -m pip check

FROM ${RUNTIME} AS service
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY main.py check_db.py ./
USER 10001:10001
EXPOSE 8000
CMD ["python", "main.py", "--serve", "--host", "0.0.0.0"]
