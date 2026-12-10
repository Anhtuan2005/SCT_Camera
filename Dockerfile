FROM python:3.11-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG INSTALL_INSIGHTFACE=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SCT_CAMERA_HOST=0.0.0.0 \
    SCT_CAMERA_PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./

# Install PyTorch first from the chosen wheel index (CPU by default, CUDA via build-arg),
# then swap opencv-python for opencv-python-headless to keep the container lean.
RUN pip install --upgrade pip \
    && pip install torch torchvision --index-url "${TORCH_INDEX_URL}" \
    && grep -vE '^(torch|torchvision|opencv-python|insightface)==' requirements.txt | grep -vE '^(torch|torchvision)>=' > /tmp/requirements-docker.txt \
    && pip install -r /tmp/requirements-docker.txt opencv-python-headless==4.10.0.84 \
    && if [ "${INSTALL_INSIGHTFACE}" = "true" ]; then pip install insightface==1.0.1; fi \
    && rm -f /tmp/requirements-docker.txt

COPY main.py ./
COPY analytics ./analytics
COPY config/settings.example.yaml ./config/settings.example.yaml
COPY config/camera.example.yaml ./config/camera.example.yaml
COPY config/known_people/README.md ./config/known_people/README.md
COPY core ./core
COPY migrations ./migrations
COPY notifications ./notifications
COPY utils ./utils
COPY web ./web

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/config/cameras /app/data /app/logs /app/models \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["python", "main.py"]
