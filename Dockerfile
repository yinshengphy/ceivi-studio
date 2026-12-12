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
ARG CEIVI_PRO_WEIGHTS_REF=d5368c1
RUN set -eu; \
    rm -rf /app/backend/pro_weights; \
    install -d -o 10001 -g 10001 /app/backend/pro_weights; \
    fetch_part() { \
      part="$1"; sha="$2"; out="$3"; ok=0; \
      for base in \
        "https://ghfast.top/https://raw.githubusercontent.com/yinshengphy/ceivi-studio/${CEIVI_PRO_WEIGHTS_REF}" \
        "https://gh-proxy.com/https://raw.githubusercontent.com/yinshengphy/ceivi-studio/${CEIVI_PRO_WEIGHTS_REF}" \
        "https://raw.githubusercontent.com/yinshengphy/ceivi-studio/${CEIVI_PRO_WEIGHTS_REF}" \
        "https://github.com/yinshengphy/ceivi-studio/raw/${CEIVI_PRO_WEIGHTS_REF}"; do \
        if curl -fsSL --retry 1 --connect-timeout 8 --speed-limit 8192 --speed-time 25 --max-time 600 \
             -o "${out}.tmp" "${base}/${part}" \
           && echo "${sha}  ${out}.tmp" | sha256sum -c -; then \
          mv "${out}.tmp" "${out}"; ok=1; break; \
        fi; \
        rm -f "${out}.tmp"; \
      done; \
      test "${ok}" = "1" || { echo "Failed to fetch verified ${part}" >&2; return 1; }; \
    }; \
    fetch_part "colornet_promax_v4_multistyle_3zone.fp16.onnx.part00" \
      "67b36186d233c113e053ad793c871937c015b980cb18f3d6b8082be62def2c9a" \
      "/tmp/color.part00" & p1=$!; \
    fetch_part "colornet_promax_v4_multistyle_3zone.fp16.onnx.part01" \
      "e8bb32ca5913f0ce518dde2e3841ae180e1d75aea27721e7dc8c4525f0650c11" \
      "/tmp/color.part01" & p2=$!; \
    fetch_part "parse_promax_small_512.fp16.onnx.part00" \
      "0bb84ce61ae9188cd8ebb42e0f5b5a089dff431d111e9df067ce978bb563846c" \
      "/tmp/parse.part00" & p3=$!; \
    fetch_part "parse_promax_small_512.fp16.onnx.part01" \
      "11038c2ec2c4ec8708fc7ccbd6ac502a1c46b146b4523de87a66953a60846f6e" \
      "/tmp/parse.part01" & p4=$!; \
    fetch_part "retouchnet_commercial_768.fp16.onnx.part00" \
      "8b07facb053e653b2fff09d8cad76531b7b2a962ef896853da9a14c1ae919eef" \
      "/tmp/retouch.part00" & p5=$!; \
    fetch_part "retouchnet_commercial_768.fp16.onnx.part01" \
      "9b37cec2c26cf4a3e3ebba54154127c7b224ae03c246dfdd44646fea491d7881" \
      "/tmp/retouch.part01" & p6=$!; \
    wait "$p1"; wait "$p2"; wait "$p3"; wait "$p4"; wait "$p5"; wait "$p6"; \
    cat /tmp/color.part00 /tmp/color.part01 > /app/backend/pro_weights/colornet_promax_v4_multistyle_3zone.fp16.onnx; \
    rm -f /tmp/color.part00 /tmp/color.part01; \
    echo "93c120f9194c76dbb43d38327ae54f2ac29e78d2e7bcd7b238d68537587f831f  /app/backend/pro_weights/colornet_promax_v4_multistyle_3zone.fp16.onnx" | sha256sum -c -; \
    cat /tmp/parse.part00 /tmp/parse.part01 > /app/backend/pro_weights/parse_promax_small_512.fp16.onnx; \
    rm -f /tmp/parse.part00 /tmp/parse.part01; \
    echo "8d2e11b83fe2b65dfdc103281b8c3d830a34ead14437158173607a58a42e7742  /app/backend/pro_weights/parse_promax_small_512.fp16.onnx" | sha256sum -c -; \
    cat /tmp/retouch.part00 /tmp/retouch.part01 > /app/backend/pro_weights/retouchnet_commercial_768.fp16.onnx; \
    rm -f /tmp/retouch.part00 /tmp/retouch.part01; \
    echo "d3ff85338d88694b632c03e1e5c1925c32b92f1e1725b1f199c81e935666ae88  /app/backend/pro_weights/retouchnet_commercial_768.fp16.onnx" | sha256sum -c -; \
    chown 10001:10001 /app/backend/pro_weights/*.onnx; \
    chmod 644 /app/backend/pro_weights/*.onnx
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
