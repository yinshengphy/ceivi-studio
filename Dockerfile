# syntax=docker/dockerfile:1.7
# Ceivi Studio (曦微影像) — Reproducible CPU-First linux/amd64 Production Image
# Multi-stage build: Node 22 frontend bundle -> Python 3.12-slim FastAPI + ONNX CPU runtime.
# Model weights (~722 MB) are intentionally NOT baked into the app image; mount them via K3s PVC
# at /app/backend/weights (or run the provided K3s initContainer / download_weights.py).

ARG CEIVI_RUNTIME_BASE=runtime-base
FROM --platform=linux/amd64 node:22-bookworm-slim AS frontend-builder
ARG CEIVI_INCLUDE_DEMO_ASSETS=0
ARG CEIVI_RUN_FRONTEND_TESTS=0
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/index.html frontend/tsconfig.json frontend/vite.config.ts ./
COPY frontend/src ./src
COPY frontend/public ./public
RUN if [ "${CEIVI_RUN_FRONTEND_TESTS}" = "1" ]; then npm test; fi
RUN if [ "${CEIVI_INCLUDE_DEMO_ASSETS}" != "1" ]; then \
      rm -rf ./public/demo && VITE_DISABLE_DEMO_ASSETS=1 npx tsc --noEmit && VITE_DISABLE_DEMO_ASSETS=1 npm run build; \
    else \
      npx tsc --noEmit && npm run build; \
    fi

FROM --platform=linux/amd64 python:3.12-slim-bookworm AS runtime-base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CEIVI_HOST=0.0.0.0 \
    CEIVI_PORT=8000 \
    CEIVI_DEVICE=cpu \
    CEIVI_MATTING_ENGINE=auto \
    CEIVI_UNLOAD_HEAVY_AFTER_USE=1 \
    CEIVI_CPU_RAM_LIMIT_MB=2400 \
    CEIVI_VRAM_LIMIT_MB=4500 \
    CEIVI_ENABLE_LAMA=1 \
    CEIVI_VERIFY_WEIGHT_SHA256=1 \
    CEIVI_AUTH_MODE=off \
    CEIVI_MAX_CONCURRENT_HEAVY=2 \
    CEIVI_MAX_QUEUED_JOBS=4 \
    CEIVI_MAX_UPLOAD_BYTES=33554432 \
    CEIVI_MAX_INFLIGHT_UPLOAD_BYTES=67108864 \
    CEIVI_WEIGHTS_DIR=/app/backend/weights \
    CEIVI_CACHE_DIR=/app/backend/cache \
    CEIVI_DATA_DIR=/app/backend/data \
    CEIVI_CORS_LOCAL_PORTS=1 \
    NVIDIA_VISIBLE_DEVICES=none

# Minimal native runtime libraries for OpenCV and MediaPipe (links libEGL/libGLESv2 even on CPU)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libegl1 \
    libgles2 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/backend/requirements.txt

# Keep fixed-cost filesystem setup independent of each source change.
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin ceivi \
    && install -d -o 10001 -g 10001 /app/backend/weights /app/backend/cache /app/backend/data

FROM ${CEIVI_RUNTIME_BASE} AS backend-runtime
USER root
ARG CEIVI_PRO_WEIGHTS_REF=76ce9bf
RUN install -d -o 10001 -g 10001 /app/backend/pro_weights \
    && for pair in \
         "colornet_pro_lut_4ch.fp16.onnx:d09a7dd056964fb91ec5e9b1b5a2f549c2085739b98b2e8560860c893b5dd732" \
         "colornet_pro_lut_s1_4ch.fp16.onnx:1741bb370db5fc492d06ab0e2efcf2fbf1fb4ddc8e9296c633e934cfae41c8e3" \
         "colornet_pro_lut_s2_4ch.fp16.onnx:ab29b93ff2106af38ffc8b9341677bf7753187ae808dc5f5c8bb46d1b311732b" \
         "parsematte_tiny_512.fp16.onnx:f0e33a6bbfee205e5c2e6bfde1b9adcb8e09119a46919a6be052e1a8a7533bd2" \
         "retouchnet_pro_512.fp16.onnx:926bf39b5e6907fcf17794a1c33ade9fd3893d841a70fac81caa182a9196953c"; do \
         f="${pair%%:*}"; sha="${pair##*:}"; ok=0; \
         for base in \
           "https://raw.githubusercontent.com/yinshengphy/ceivi-studio/${CEIVI_PRO_WEIGHTS_REF}" \
           "https://ghfast.top/https://raw.githubusercontent.com/yinshengphy/ceivi-studio/${CEIVI_PRO_WEIGHTS_REF}" \
           "https://gh-proxy.com/https://raw.githubusercontent.com/yinshengphy/ceivi-studio/${CEIVI_PRO_WEIGHTS_REF}" \
           "https://github.com/yinshengphy/ceivi-studio/raw/${CEIVI_PRO_WEIGHTS_REF}"; do \
           if curl -fsSL --retry 2 --connect-timeout 12 --speed-limit 16384 --speed-time 15 --max-time 240 \
                -o "/app/backend/pro_weights/${f}.tmp" "${base}/${f}" \
              && echo "${sha}  /app/backend/pro_weights/${f}.tmp" | sha256sum -c -; then \
             mv "/app/backend/pro_weights/${f}.tmp" "/app/backend/pro_weights/${f}"; \
             chown 10001:10001 "/app/backend/pro_weights/${f}"; \
             chmod 644 "/app/backend/pro_weights/${f}"; \
             ok=1; break; \
           fi; \
           rm -f "/app/backend/pro_weights/${f}.tmp"; \
         done; \
         test "${ok}" = "1" || { echo "Failed to fetch verified ${f}" >&2; exit 1; }; \
       done
RUN rm -rf /app/backend/app /app/backend/core /app/backend/migrations
COPY --chown=10001:10001 backend/app /app/backend/app
COPY --chown=10001:10001 backend/core /app/backend/core
COPY --chown=10001:10001 backend/migrations /app/backend/migrations
COPY --chown=10001:10001 backend/weights_manifest.json /app/backend/weights_manifest.json
COPY --chown=10001:10001 --chmod=755 backend/download_weights.py /app/backend/download_weights.py
COPY --chown=10001:10001 --chmod=755 start.sh /app/start.sh

USER ceivi
EXPOSE 8000
ARG CEIVI_SOURCE_REVISION=""
ENV CEIVI_BUILD_REVISION=${CEIVI_SOURCE_REVISION}

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["python3", "-m", "uvicorn", "app.main:app", "--app-dir", "/app/backend", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips=*"]

FROM backend-runtime AS runtime
COPY --chown=10001:10001 --from=frontend-builder /src/frontend/dist /app/frontend/dist
