FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libmagic1 libpq5 libxcb1 libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

RUN addgroup --gid 1000 app && adduser --disabled-password --gecos "" --uid 1000 --gid 1000 app
RUN install -d -o app -g app /app/model-releases

WORKDIR /app

FROM base AS dependencies
RUN python -m venv /opt/phosca
ENV PATH="/opt/phosca/bin:$PATH"

ARG TORCH_WHEEL_INDEX=""
COPY backend/requirements.txt /app/requirements.txt
RUN --mount=type=secret,id=registry_ca \
    if [ -f /run/secrets/registry_ca ]; then export PIP_CERT=/run/secrets/registry_ca; fi \
    && pip install --upgrade pip \
    && if [ -n "$TORCH_WHEEL_INDEX" ]; then \
        pip install --index-url "$TORCH_WHEEL_INDEX" torch torchvision \
        && pip install cython wheel \
        && pip install --no-build-isolation --no-deps basicsr==1.4.2; \
    fi \
    && pip install -r /app/requirements.txt

FROM base AS runtime
ENV PATH="/opt/phosca/bin:$PATH"
COPY backend/app /app/app
COPY alembic.ini /app/alembic.ini
COPY alembic /app/alembic
COPY scripts/create_api_key.py scripts/prepare_yolo_dataset.py scripts/validate_yolo_dataset.py /app/scripts/
COPY --from=dependencies /opt/phosca /opt/phosca

ARG PHOSCA_GIT_COMMIT
ARG PHOSCA_SOURCE_MODIFIED
ARG PHOSCA_GITHUB_COMMIT
ARG PHOSCA_GITHUB_BRANCH
ARG PHOSCA_GITHUB_REPOSITORY
ENV PHOSCA_GIT_COMMIT=${PHOSCA_GIT_COMMIT} \
    PHOSCA_SOURCE_MODIFIED=${PHOSCA_SOURCE_MODIFIED} \
    PHOSCA_GITHUB_COMMIT=${PHOSCA_GITHUB_COMMIT} \
    PHOSCA_GITHUB_BRANCH=${PHOSCA_GITHUB_BRANCH} \
    PHOSCA_GITHUB_REPOSITORY=${PHOSCA_GITHUB_REPOSITORY}

USER app

FROM runtime AS trainer
USER root
RUN pip list --format=freeze | grep -Ei '^(numpy|opencv-python(-headless)?|onnxruntime|pillow)==' > /tmp/scanner-versions \
    && pip install -c /tmp/scanner-versions "ultralytics>=8.3,<9" "onnx>=1.16,<2" "onnxslim>=0.1,<1" "filelock>=3.13,<4"
COPY scripts/auto_train.py scripts/detection_comparison.py scripts/customer_training.py scripts/train_segmentation_model.py scripts/export_reviewed_yolo_labels.py /app/scripts/
USER app

FROM runtime AS api
