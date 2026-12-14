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
    fetch_v31 "ceivi_clutterseg_m.fp16.onnx" \
      "f54c577028b57ff81cdb15e787614c17b625612c0a9e4572ba763b63023eecd4" \
      "/app/backend/pro_weights/ceivi_clutterseg_m.fp16.onnx" & p1=$!; \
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
    wait "$p1"; wait "$p2"; wait "$p3"; wait "$p4"; wait "$p5"; \
    cat /tmp/fsculpt.part00 /tmp/fsculpt.part01 > /app/backend/pro_weights/facesculpt_promax_256.fp16.onnx; \
    rm -f /tmp/fsculpt.part00 /tmp/fsculpt.part01; \
    echo "e3476cad9d07966d49870b55a52a04280edaeb10b134ae370ecedb6e46c8a212  /app/backend/pro_weights/facesculpt_promax_256.fp16.onnx" | sha256sum -c -; \
    cat /tmp/bsculpt.part00 /tmp/bsculpt.part01 > /app/backend/pro_weights/bodysculpt_promax_512.fp16.onnx; \
    rm -f /tmp/bsculpt.part00 /tmp/bsculpt.part01; \
    echo "308767ad817b2f7eb09a9b56673a8174ff55d0c64ca0abafdb9ab012ee20164c  /app/backend/pro_weights/bodysculpt_promax_512.fp16.onnx" | sha256sum -c -; \
    fetch_v31 "ceivi_erasediff_vae.fp16.onnx.part00" \
      "cadbf578ccf75f407f825f7ff329afe4432d66aa9846892fae4f4242606b5dcf" \
      "/tmp/edvae.part00" & p1=$!; \
    fetch_v31 "ceivi_erasediff_vae.fp16.onnx.part01" \
      "99cf013d65572e3bacfab106f505a39a60b74fa2a1a52258ea481c3910608f5e" \
      "/tmp/edvae.part01" & p2=$!; \
    fetch_v31 "ceivi_erasediff_vae.fp16.onnx.part02" \
      "d0ba870b1264131cf15bcdcdcfbe7e86c913817eccd1c348cec2e1729d9f290c" \
      "/tmp/edvae.part02" & p3=$!; \
    fetch_v31 "ceivi_erasediff_vae.fp16.onnx.part03" \
      "e11ac2ff8333d9b58b008a2c1eecd9b847ce24adbeac2e0108bb24a53c01ec37" \
      "/tmp/edvae.part03" & p4=$!; \
    wait "$p1"; wait "$p2"; wait "$p3"; wait "$p4"; \
    cat /tmp/edvae.part00 /tmp/edvae.part01 /tmp/edvae.part02 /tmp/edvae.part03 > /app/backend/pro_weights/ceivi_erasediff_vae.fp16.onnx; \
    rm -f /tmp/edvae.part*; \
    echo "efc38cb5bc670c80c0ed8955ebb179ca9c28967d2ed48b6dff5d90334f48e4bf  /app/backend/pro_weights/ceivi_erasediff_vae.fp16.onnx" | sha256sum -c -; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part00" "771c6f80077867bb03a34397ba8452b5a507331e1033b604b89f5c9c7589539e" "/tmp/edunet.part00" & p1=$!; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part01" "5271359540e38f212a49adfb05c7768776247c251f9d7a6266ce132569ef8d2f" "/tmp/edunet.part01" & p2=$!; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part02" "7e92fc1468b9215d31cb55a930f3e96e8a69278c16b2c1cbf3b16f6c17ae7ff7" "/tmp/edunet.part02" & p3=$!; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part03" "581bca66b4e5c1e3f35e9c2c7a304c2ec6bb5883cde9534b03911e8cddb0be2d" "/tmp/edunet.part03" & p4=$!; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part04" "370dad09320ec840086e0839096bfebbf9d8cbc53a3e592d50c7a32477aeeafb" "/tmp/edunet.part04" & p5=$!; \
    wait "$p1"; wait "$p2"; wait "$p3"; wait "$p4"; wait "$p5"; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part05" "31fc7474c8c48eb52bb1690023f9bff8a6e09c7e38b85625ff096037ecc74598" "/tmp/edunet.part05" & p1=$!; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part06" "77251ea1dfe0c000c5cb984df7e7f111bdbef6dce7933e7b369a5b481478e3d5" "/tmp/edunet.part06" & p2=$!; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part07" "976f0d40b93e1b1b7a79293ffb226cd7b791bafc90e10bd991443c8219380737" "/tmp/edunet.part07" & p3=$!; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part08" "3f677dc08365febb362394a45d90e56a4cda2621c554ce5428705db5cf84cf92" "/tmp/edunet.part08" & p4=$!; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part09" "f7e1b9d711bb35cf905e2938ac8162053b44df67e887d807c6389f352d686857" "/tmp/edunet.part09" & p5=$!; \
    wait "$p1"; wait "$p2"; wait "$p3"; wait "$p4"; wait "$p5"; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part10" "65c74adfa372eaf962db154b7103e5db5de8a56c22e7dff11c877b87b206fd24" "/tmp/edunet.part10" & p1=$!; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part11" "64ac3821d12c3acaf263095b094577001b16ac6f8cbac3cadac1fb0dacfb3dc3" "/tmp/edunet.part11" & p2=$!; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part12" "4d155abf204f832cac69819de82c8c85fb2c3ff668d5baf98d9e0aad9264935f" "/tmp/edunet.part12" & p3=$!; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part13" "727bebc4da188d08a790b61d36d5aa108d9847d2a21ee25222a8438679f43ebf" "/tmp/edunet.part13" & p4=$!; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part14" "048361978e4619f5600d422c9643ea9e1b38b00db0ae150b1e462ddbec61dd4b" "/tmp/edunet.part14" & p5=$!; \
    wait "$p1"; wait "$p2"; wait "$p3"; wait "$p4"; wait "$p5"; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part15" "d123aaa58a34bd1ae17dc9b1270b204410a9f23e15f182f2c213c3617da10658" "/tmp/edunet.part15" & p1=$!; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part16" "e420eddee84428463dc3f11e72071206bff524b78e8bb68ee52f128730036e8e" "/tmp/edunet.part16" & p2=$!; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part17" "a3e2e640d38429c2e8a50c20c84bd2a675997b5b2e8d32f36f413432dfab4e8c" "/tmp/edunet.part17" & p3=$!; \
    fetch_v31 "ceivi_erasediff_unet.int8.onnx.part18" "abe43e3e577887c444d753fa533dff762d3113ed72e0c0edd3d7f6aeaf5ce946" "/tmp/edunet.part18" & p4=$!; \
    wait "$p1"; wait "$p2"; wait "$p3"; wait "$p4"; \
    cat /tmp/edunet.part00 /tmp/edunet.part01 /tmp/edunet.part02 /tmp/edunet.part03 /tmp/edunet.part04 \
        /tmp/edunet.part05 /tmp/edunet.part06 /tmp/edunet.part07 /tmp/edunet.part08 /tmp/edunet.part09 \
        /tmp/edunet.part10 /tmp/edunet.part11 /tmp/edunet.part12 /tmp/edunet.part13 /tmp/edunet.part14 \
        /tmp/edunet.part15 /tmp/edunet.part16 /tmp/edunet.part17 /tmp/edunet.part18 \
      > /app/backend/pro_weights/ceivi_erasediff_unet.int8.onnx; \
    rm -f /tmp/edunet.part*; \
    echo "4b20ff5e6d694b615b9f02f826ec97a771392ff87b94031f9c0696be3b24c0c8  /app/backend/pro_weights/ceivi_erasediff_unet.int8.onnx" | sha256sum -c -; \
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
