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
ARG CEIVI_PRO_WEIGHTS_REF=a5b54dd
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
    fetch_part "colornet_promax_v5_multistyle_3zone.fp16.onnx.part00" \
      "ee162537075c9112d2f05d037d7aa56c4d6f9e0da62172f0e422c49eb76c7cf0" \
      "/tmp/color.part00" & p1=$!; \
    fetch_part "colornet_promax_v5_multistyle_3zone.fp16.onnx.part01" \
      "852d8787c1f410eabc62ddd2b25f3486b5b5d7624da23c63765e355b3b36c542" \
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
    fetch_part "real_esrgan_x2.fp16.onnx" \
      "e0e9d002a4dabd23e2f87da20a1a676745097f9c77dcd7d32d359b679a55be48" \
      "/app/backend/pro_weights/real_esrgan_x2.fp16.onnx" & p7=$!; \
    fetch_part "gpen_bfr_512.fp16.onnx.part00" \
      "20852e0f83d3f18cb9c50353951628d7f1a1b6884140d74c43a29bfa4b08af59" \
      "/tmp/gpen.part00" & p8=$!; \
    fetch_part "gpen_bfr_512.fp16.onnx.part01" \
      "f3e674e995ab103807f8c21281d8fe059c1818a0ed3ab1f2503c17c64e729bbe" \
      "/tmp/gpen.part01" & p9=$!; \
    fetch_part "gpen_bfr_512.fp16.onnx.part02" \
      "80320f56cb7394eec4d94351af3428eae342170a43b45734bdbf4ae9e285c795" \
      "/tmp/gpen.part02" & p10=$!; \
    fetch_part "yunet_2023mar.onnx" \
      "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4" \
      "/app/backend/pro_weights/yunet_2023mar.onnx" & p11=$!; \
    wait "$p1"; wait "$p2"; wait "$p3"; wait "$p4"; wait "$p5"; wait "$p6"; \
    wait "$p7"; wait "$p8"; wait "$p9"; wait "$p10"; wait "$p11"; \
    cat /tmp/color.part00 /tmp/color.part01 > /app/backend/pro_weights/colornet_promax_v5_multistyle_3zone.fp16.onnx; \
    rm -f /tmp/color.part00 /tmp/color.part01; \
    echo "ee7576327e1d5b98a6b0b495a6d16f3cd8a5297b5887c9def647941f947f08ee  /app/backend/pro_weights/colornet_promax_v5_multistyle_3zone.fp16.onnx" | sha256sum -c -; \
    cat /tmp/parse.part00 /tmp/parse.part01 > /app/backend/pro_weights/parse_promax_small_512.fp16.onnx; \
    rm -f /tmp/parse.part00 /tmp/parse.part01; \
    echo "8d2e11b83fe2b65dfdc103281b8c3d830a34ead14437158173607a58a42e7742  /app/backend/pro_weights/parse_promax_small_512.fp16.onnx" | sha256sum -c -; \
    cat /tmp/retouch.part00 /tmp/retouch.part01 > /app/backend/pro_weights/retouchnet_commercial_768.fp16.onnx; \
    rm -f /tmp/retouch.part00 /tmp/retouch.part01; \
    echo "d3ff85338d88694b632c03e1e5c1925c32b92f1e1725b1f199c81e935666ae88  /app/backend/pro_weights/retouchnet_commercial_768.fp16.onnx" | sha256sum -c -; \
    cat /tmp/gpen.part00 /tmp/gpen.part01 /tmp/gpen.part02 > /app/backend/pro_weights/gpen_bfr_512.fp16.onnx; \
    rm -f /tmp/gpen.part00 /tmp/gpen.part01 /tmp/gpen.part02; \
    echo "4a2ee22e9656bdb37bb7b1a73c0d12030b25e0758507dad885b47dceadf9a487  /app/backend/pro_weights/gpen_bfr_512.fp16.onnx" | sha256sum -c -; \
    chown 10001:10001 /app/backend/pro_weights/*.onnx; \
    chmod 644 /app/backend/pro_weights/*.onnx
ARG CEIVI_V31_WEIGHTS_REF=302c050
RUN set -eu; \
    install -d -o 10001 -g 10001 /app/backend/pro_weights; \
    fetch_v31() { \
      part="$1"; sha="$2"; out="$3"; ok=0; \
      for base in \
        "https://ghfast.top/https://raw.githubusercontent.com/yinshengphy/ceivi-studio/${CEIVI_V31_WEIGHTS_REF}" \
        "https://gh-proxy.com/https://raw.githubusercontent.com/yinshengphy/ceivi-studio/${CEIVI_V31_WEIGHTS_REF}" \
        "https://raw.githubusercontent.com/yinshengphy/ceivi-studio/${CEIVI_V31_WEIGHTS_REF}" \
        "https://github.com/yinshengphy/ceivi-studio/raw/${CEIVI_V31_WEIGHTS_REF}"; do \
        if curl -fsSL --retry 2 --connect-timeout 10 --speed-limit 8192 --speed-time 30 --max-time 600 \
             -o "${out}.tmp" "${base}/${part}" \
           && echo "${sha}  ${out}.tmp" | sha256sum -c -; then \
          mv "${out}.tmp" "${out}"; ok=1; break; \
        fi; \
        rm -f "${out}.tmp"; \
      done; \
      test "${ok}" = "1" || { echo "Failed to fetch verified ${part}" >&2; return 1; }; \
    }; \
    fetch_v31 "facesculpt_promax_256.fp16.onnx.part00" \
      "4616fc40a591955f246340eef46ef1e024e19707e4780d89c85f3a81bb0a1eb7" \
      "/tmp/fsculpt.part00" & p2=$!; \
    fetch_v31 "facesculpt_promax_256.fp16.onnx.part01" \
      "3f6f68335a8c51c0402440d345f4172050e2dc5a708218e69d313e8679180662" \
      "/tmp/fsculpt.part01" & p3=$!; \
    fetch_v31 "bodysculpt_promax_512.fp16.onnx.part00" \
      "74f2aa4a2f274ea84e242464d2ec703219960d9a670800d201ac688e930f3e7a" \
      "/tmp/bsculpt.part00" & p4=$!; \
    fetch_v31 "bodysculpt_promax_512.fp16.onnx.part01" \
      "6cd14ddf0d22b4816f607c8c363fb66b7972b90099a62d6c8a59b6bbc5b5d016" \
      "/tmp/bsculpt.part01" & p5=$!; \
    wait "$p2"; wait "$p3"; wait "$p4"; wait "$p5"; \
    cat /tmp/fsculpt.part00 /tmp/fsculpt.part01 > /app/backend/pro_weights/facesculpt_promax_256.fp16.onnx; \
    rm -f /tmp/fsculpt.part00 /tmp/fsculpt.part01; \
    echo "e3476cad9d07966d49870b55a52a04280edaeb10b134ae370ecedb6e46c8a212  /app/backend/pro_weights/facesculpt_promax_256.fp16.onnx" | sha256sum -c -; \
    cat /tmp/bsculpt.part00 /tmp/bsculpt.part01 > /app/backend/pro_weights/bodysculpt_promax_512.fp16.onnx; \
    rm -f /tmp/bsculpt.part00 /tmp/bsculpt.part01; \
    echo "308767ad817b2f7eb09a9b56673a8174ff55d0c64ca0abafdb9ab012ee20164c  /app/backend/pro_weights/bodysculpt_promax_512.fp16.onnx" | sha256sum -c -; \
    chown 10001:10001 /app/backend/pro_weights/*.onnx; \
    chmod 644 /app/backend/pro_weights/*.onnx
ARG CEIVI_V33_WEIGHTS_REF=f1c6c42
RUN set -eu; \
    install -d -o 10001 -g 10001 /app/backend/pro_weights; \
    rm -rf /tmp/v33_parts && mkdir -p /tmp/v33_parts; \
    fetch_v33() { \
      part="$1"; sha="$2"; out="$3"; ok=0; \
      if [ -n "${https_proxy:-}${HTTPS_PROXY:-}" ]; then \
        bases="https://raw.githubusercontent.com/yinshengphy/ceivi-studio/${CEIVI_V33_WEIGHTS_REF} https://github.com/yinshengphy/ceivi-studio/raw/${CEIVI_V33_WEIGHTS_REF} https://ghfast.top/https://raw.githubusercontent.com/yinshengphy/ceivi-studio/${CEIVI_V33_WEIGHTS_REF} https://gh-proxy.com/https://raw.githubusercontent.com/yinshengphy/ceivi-studio/${CEIVI_V33_WEIGHTS_REF}"; \
      else \
        bases="https://ghfast.top/https://raw.githubusercontent.com/yinshengphy/ceivi-studio/${CEIVI_V33_WEIGHTS_REF} https://gh-proxy.com/https://raw.githubusercontent.com/yinshengphy/ceivi-studio/${CEIVI_V33_WEIGHTS_REF} https://raw.githubusercontent.com/yinshengphy/ceivi-studio/${CEIVI_V33_WEIGHTS_REF} https://github.com/yinshengphy/ceivi-studio/raw/${CEIVI_V33_WEIGHTS_REF}"; \
      fi; \
      for base in ${bases}; do \
        if curl -fsSL --retry 2 --connect-timeout 10 --speed-limit 65536 --speed-time 25 --max-time 300 \
             -o "${out}.tmp" "${base}/${part}" \
           && echo "${sha}  ${out}.tmp" | sha256sum -c - >/dev/null; then \
          mv "${out}.tmp" "${out}"; ok=1; break; \
        fi; \
        rm -f "${out}.tmp"; \
      done; \
      test "${ok}" = "1" || { echo "Failed to fetch verified ${part}" >&2; return 1; }; \
    }; \
    fetch_v33 "SHA256SUMS.txt" \
      "655d968df790dacfa9ef9926d446cd417f6b4887fc90ebca9597982098589519" \
      "/tmp/v33_parts/SHA256SUMS.txt"; \
    pids=""; count=0; \
    while read -r sha fname; do \
      [ -n "${sha}" ] || continue; \
      fetch_v33 "${fname}" "${sha}" "/tmp/v33_parts/${fname}" & \
      pids="${pids} $!"; count=$((count + 1)); \
      if [ "${count}" -ge 6 ]; then \
        for p in ${pids}; do wait "${p}"; done; \
        pids=""; count=0; \
      fi; \
    done < /tmp/v33_parts/SHA256SUMS.txt; \
    for p in ${pids}; do wait "${p}"; done; \
    cat /tmp/v33_parts/yolo11x_seg_800.fp16.onnx.part* > /app/backend/pro_weights/yolo11x_seg_800.fp16.onnx; \
    cat /tmp/v33_parts/sam21_small_encoder.fp16.onnx.part* > /app/backend/pro_weights/sam21_small_encoder.fp16.onnx; \
    mv /tmp/v33_parts/sam21_small_decoder.fp16.onnx /app/backend/pro_weights/sam21_small_decoder.fp16.onnx; \
    cat /tmp/v33_parts/objectclear_cond.fp16.onnx.part* > /app/backend/pro_weights/objectclear_cond.fp16.onnx; \
    cat /tmp/v33_parts/objectclear_vae.fp16.onnx.part* > /app/backend/pro_weights/objectclear_vae.fp16.onnx; \
    mv /tmp/v33_parts/objectclear_unet.int8.onnx /app/backend/pro_weights/objectclear_unet.int8.onnx; \
    cat /tmp/v33_parts/objectclear_unet.int8.onnx.data.part* > /app/backend/pro_weights/objectclear_unet.int8.onnx.data; \
    rm -rf /tmp/v33_parts; \
    printf '%s\n' \
      "e6ac60b68fb921a4301c93a9624456b85bc86d5b663be04b42b1f7c830efb90f  /app/backend/pro_weights/yolo11x_seg_800.fp16.onnx" \
      "c3de2530ef0fe3e49954818406507751fae650bbbc37310d26198efa588eead1  /app/backend/pro_weights/sam21_small_encoder.fp16.onnx" \
      "81efc1386488d126910a2fa27413e43b5b0bd929d27938ae88da3d4f154a607a  /app/backend/pro_weights/sam21_small_decoder.fp16.onnx" \
      "a078073ab85ca9259d3187568d874f79d653ade6a0d25491dd97b0677e3cff57  /app/backend/pro_weights/objectclear_cond.fp16.onnx" \
      "17bfaf616e657ba824273b3136edd82adc08cb0c575a1a3e9e105c27a82548ee  /app/backend/pro_weights/objectclear_vae.fp16.onnx" \
      "677a007b64a5beea436f43707d614cd59bc6be9ae1ea6232e9fe46c6df56a119  /app/backend/pro_weights/objectclear_unet.int8.onnx" \
      "862804d1b6270c15b144388312fe7766b376784dc0c0535d1b2302e0f897c532  /app/backend/pro_weights/objectclear_unet.int8.onnx.data" \
      | sha256sum -c -; \
    chown 10001:10001 /app/backend/pro_weights/*; \
    chmod 644 /app/backend/pro_weights/*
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
