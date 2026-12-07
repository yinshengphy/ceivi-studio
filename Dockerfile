# syntax=docker/dockerfile:1.7
# PixCake Web Studio — Reproducible CPU-First linux/amd64 Production Image
# Multi-stage build: Node 22 frontend bundle -> Python 3.12-slim FastAPI + ONNX CPU runtime.
# Model weights (~722 MB) are intentionally NOT baked into the app image; mount them via K3s PVC
# at /app/backend/weights (or run the provided K3s initContainer / download_weights.py).

FROM --platform=linux/amd64 node:22-bookworm-slim AS frontend-builder
ARG PIXCAKE_INCLUDE_DEMO_ASSETS=0
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/index.html frontend/tsconfig.json frontend/vite.config.ts ./
COPY frontend/src ./src
COPY frontend/public ./public
RUN if [ "${PIXCAKE_INCLUDE_DEMO_ASSETS}" != "1" ]; then \
      rm -rf ./public/demo && VITE_DISABLE_DEMO_ASSETS=1 npx tsc --noEmit && VITE_DISABLE_DEMO_ASSETS=1 npm run build; \
    else \
      npx tsc --noEmit && npm run build; \
    fi

FROM --platform=linux/amd64 python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIXCAKE_HOST=0.0.0.0 \
    PIXCAKE_PORT=8000 \
    PIXCAKE_DEVICE=cpu \
    PIXCAKE_MATTING_ENGINE=auto \
    PIXCAKE_UNLOAD_HEAVY_AFTER_USE=1 \
    PIXCAKE_CPU_RAM_LIMIT_MB=2400 \
    PIXCAKE_VRAM_LIMIT_MB=4500 \
    PIXCAKE_ENABLE_LAMA=1 \
    PIXCAKE_VERIFY_WEIGHT_SHA256=1 \
    PIXCAKE_AUTH_MODE=off \
    PIXCAKE_MAX_CONCURRENT_HEAVY=2 \
    PIXCAKE_MAX_QUEUED_JOBS=4 \
    PIXCAKE_MAX_UPLOAD_BYTES=33554432 \
    PIXCAKE_MAX_INFLIGHT_UPLOAD_BYTES=67108864 \
    PIXCAKE_WEIGHTS_DIR=/app/backend/weights \
    PIXCAKE_CACHE_DIR=/app/backend/cache \
    NVIDIA_VISIBLE_DEVICES=none

# Minimal native runtime libraries for OpenCV, MediaPipe (links libEGL/libGLESv2 even on CPU), and rawpy (libraw)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libegl1 \
    libgles2 \
    libgomp1 \
    libraw20 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/backend/requirements.txt

COPY backend/app /app/backend/app
COPY backend/core /app/backend/core
COPY backend/weights_manifest.json /app/backend/weights_manifest.json
COPY backend/download_weights.py /app/backend/download_weights.py
COPY start.sh /app/start.sh
COPY --from=frontend-builder /src/frontend/dist /app/frontend/dist

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin pixcake \
    && mkdir -p /app/backend/weights /app/backend/cache \
    && chmod +x /app/start.sh /app/backend/download_weights.py \
    && chown -R pixcake:pixcake /app

USER pixcake
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["python3", "-m", "uvicorn", "app.main:app", "--app-dir", "/app/backend", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips=*"]
