# Ceivi Studio (曦微影像) (`v3.0.0`)

AI 商业人像精修与移动优先暗房工作台 — 前端 **WebGL2 5-Pass 实时渲染引擎（60fps + 原尺寸全像素无损导出）** + 后端 **FastAPI 严格无回退开源视觉推理引擎（自动锁定当前硬件支持的最高规格模型，100% MIT / Apache-2.0 商业安全）**。

## 核心特性

- **严格无回退 · 硬件最高规格策略（v3.0.0）**：
  - **绝不静默降级**：禁止任何模型向弱模型、CUDA 向 CPU、或神经网络向传统 OpenCV 算法静默回退；若所需最高规格模型权重缺失/损坏或推理失败，直接返回明确的 **HTTP 503 (`model_unavailable`)**。
  - **懒分析精简管线**：`/api/analyze/portrait` 与异步 `/api/analyze/portrait/jobs` 仅执行「MediaPipe 人像分割 + 478 点人脸关键点 + 512px EasyPortrait 五官解析 + ABPN 磨皮/祛瑕/祛纹」（不再前置抠图、姿态估计或 `cleanBgPlate`）；发丝级抠图按需在 `/api/matting` 触发。
  - **发丝级抠图（`/api/matting`）**：CUDA GPU（≥2GB 显存，如 RTX 2060 6GB）严格锁定 **BiRefNet-Matting Swin-L 1024px**（2025，MIT，897MB）；低显存 CUDA 锁定 **BEN2 Base 1024px FP16**（2025，MIT）；大内存 CPU 锁定 **BiRefNet-Lite**，4GiB 轻量 CPU 锁定 **MODNet**。
  - **512×512 像素级五官解析**：GPU 与 CPU 全平台严格锁定 **EasyPortrait FPN-ResNet50 512px**（WACV 2024，Apache-2.0），按人脸高分 ROI 输出 8 类软概率掩码（皮肤/左右眉/左右眼/嘴唇/牙齿）。
  - **神经网络磨皮与祛瑕**：严格锁定 **阿里达摩院 ABPN**（`retouch_generator` + `local_detection` + `local_inpainting`，Apache-2.0）；另支持 **可选 RetouchFormer（AAAI 2024，权重 MIT）深度祛瑕**（`deep_retouch=true`，掩码引导低频残差融合，保留原生毛孔；权重未部署时 `/api/health` 上报 `features.deepRetouch: false`，不影响核心严格模式）。
  - **神经网络局部与大面积消除（`/api/inpaint`）**：小/中面积消除笔严格锁定 **Picsart MI-GAN Pipeline v2**（ICCV 2023，MIT），大面积消除严格锁定 **LaMa FP32**（Apache-2.0，因 FFT 算子保持 FP32）。
  - **智能自动调色（`/api/auto-color`）**：基于 CIE L\*a\*b\* 灰世界与高光白块估计的色温/色调/影调平衡建议。
- **CUDA GPU 性能增强**：
  - **离线 FP16 转换**：`backend/tools/convert_fp16.py` 可将安全模型（`birefnet_matting`、`easyportrait_face_parsing`、`abpn_retouch_generator`）转为 `<stem>_fp16.onnx`（`lama_inpaint` 显式保持 FP32）；CUDA 下开启 `CEIVI_PREFER_FP16=1`（默认）时自动加载 FP16 并按 manifest 校验 SHA-256。
  - **cuDNN 卷积搜索调优**：`CEIVI_CUDNN_CONV_ALGO_SEARCH`（默认 `auto`：固定输入形状会话采用 `EXHAUSTIVE`，动态形状会话采用 `HEURISTIC`；可显式指定 `EXHAUSTIVE` 或 `HEURISTIC`）。
- **高频无损残差合成**：WebGL2 引擎为原图生成硬件 Mipmap，在 Pass 1 使用 `textureLod` 按 AI 贴图实际尺度提取低频修正偏移量并保留原生高频毛孔与边缘细节（`applyScaleMatchedDelta`）。
- **公网私有部署与移动端 CORS 基线**：
  - **CORS 白名单**：通过 `CEIVI_CORS_ORIGINS` 配置（逗号分隔），默认允许 Capacitor WebView（`capacitor://localhost`、`ionic://localhost`、`https://localhost`、`http://localhost`）与本地开发端口（可通过 `CEIVI_CORS_LOCAL_PORTS=0` 关闭）。
  - **Fail-Closed 认证中间件**：支持 `CEIVI_AUTH_MODE=cloudflare_access`（RS256 JWKS 验签）或 `proxy_header`（独立认证代理），全量保护上传、`/api/jobs/*` 与 `/api/cache/*`。
    > **TODO（Capacitor WebView 认证）**：原生 Capacitor WebView 跨源访问远端 HTTPS 后端时，`SameSite` `CF_Authorization` Cookie 可能无法透传；上线私有认证移动 App 前需启用基于请求头的令牌认证（如 `Cf-Access-Jwt-Assertion` / Service Token 或后续规划的 Bearer Token 头模式，见 `backend/app/auth.py`）。
  - **硬准入限流与权重完整性校验**：活跃/排队任务数、同步重接口并发、单文件体积、在途上传总内存受硬上限保护；运行时按 `backend/weights_manifest.json` 强制校验 SHA-256（`download_weights.py --verify-only`）。

---

## 硬件最高规格模型矩阵（严禁静默回退）

| 能力 | 环境变量 | CUDA GPU（≥2GB 显存） | CUDA GPU（<2GB 显存） | CPU（≥4GB 预算） | CPU（<4GB 预算） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **人像抠图** | `CEIVI_MATTING_ENGINE` | `birefnet_matting` (Swin-L, MIT) | `ben2` (FP16, MIT) | `birefnet_lite` (MIT) | `modnet` (Apache-2.0) |
| **五官解析** | `CEIVI_FACE_PARSING_ENGINE` | `easyportrait` (512px) | `easyportrait` (512px) | `easyportrait` (512px) | `easyportrait` (512px) |
| **磨皮祛痘** | — | `abpn` (3-model ONNX) | `abpn` (3-model ONNX) | `abpn` (3-model ONNX) | `abpn` (3-model ONNX) |
| **深度祛瑕（可选）** | `CEIVI_RETOUCHFORMER_PRECISION` | `retouchformer` (FP16, MIT) | `retouchformer` (FP16, MIT) | `retouchformer` (FP32, MIT) | `retouchformer` (FP32, MIT) |
| **局部 / 大面积消除** | `CEIVI_INPAINT_ENGINE` | `migan` (局部) + `lama` (FP32) | `migan` + `lama` (FP32) | `migan` + `lama` (FP32) | `migan` + `lama` (FP32) |

> `CEIVI_DEVICE=cuda` 下自动拉取并锁定 **BiRefNet-Matting Swin-L（897MB，MIT）**；离线预下载可执行 `python3 backend/download_weights.py --with-birefnet-matting`。可选 RetouchFormer 导出与验证说明见 [backend/tools/retouchformer/README.md](backend/tools/retouchformer/README.md)。所有 `CEIVI_*` 环境变量均向后兼容旧版 `PIXCAKE_*` 别名。

---

## 保留 API 概览（完整契约见 `docs/mobile-redesign/CONTRACT.md` §3）

- `GET /api/health`（`/api/healthz`）：硬件与模型状态，含 `features.deepRetouch` 与 `optional_models.retouchformer`。
- `POST /api/analyze/portrait` / `POST /api/analyze/portrait/jobs` / `GET /api/jobs/{job_id}`：懒分析（人脸 + 15 类语义蒙版 + ABPN 三贴图），支持可选 `deep_retouch` / `deep_strength`（默认 `0.6`）。
- `POST /api/matting`：按需发丝级抠图与前景去色溢。
- `POST /api/inpaint`：MI-GAN v2 / LaMa 神经消除。
- `POST /api/auto-color`：自动白平衡与曝光/反差参数推荐。

---

## 快速启动

### 1. NVIDIA GPU 一键启动（推荐，需 Linux + NVIDIA Driver ≥ 525 + NVIDIA Container Toolkit）

```bash
cp .env.example .env
docker compose -f docker-compose.gpu.yml up --build -d
# 访问 http://localhost:8000 ，验证 GPU 与模型引擎状态：
curl -fsS http://127.0.0.1:8000/api/health | python3 -m json.tool
```

### 2. CPU-Only 一键启动

```bash
docker compose -f docker-compose.cpu.yml up --build -d
```

### 3. 本地开发（前后端分离）

```bash
# 后端（GPU 环境请改用 backend/requirements-cuda.txt 并设置 CEIVI_DEVICE=cuda）
pip install -r backend/requirements.txt
python3 backend/download_weights.py --with-lama --with-modnet
# （可选）导出 RetouchFormer 深度祛瑕 ONNX：
# python3 backend/download_weights.py --with-retouchformer --retouchformer-python /path/to/torch-venv/bin/python
# （可选，CUDA 加速）离线生成安全模型的 FP16 ONNX 并写入 SHA-256 manifest：
# python3 backend/tools/convert_fp16.py --weights-dir backend/weights --update-manifest --verify
CEIVI_DEVICE=auto python3 -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000

# 前端
cd frontend && npm ci && npm run dev
```

---

## K3s 声明式部署（CPU / GPU + Cloudflare Access）

详细部署、离线权重导入与回滚步骤见 [deploy/K3S_CLOUDFLARE_DEPLOY.md](deploy/K3S_CLOUDFLARE_DEPLOY.md)：

- **CPU 基础部署**：`deploy/k3s/`
- **CPU + Cloudflare Access Fail-Closed 私有试用**：`deploy/k3s-private-trial/cloudflare-access/`
- **GPU (CUDA 12) 部署**：`deploy/k3s-gpu/`（需先构建/导入 `Dockerfile.cuda` 镜像并启用 NVIDIA `runtimeClassName: nvidia`）
- **GPU + Cloudflare Access Fail-Closed 私有试用**：`deploy/k3s-gpu-private-trial/cloudflare-access/`

> **RTX 2060 6GB 与 Ollama 共存提示**：若单卡 6GB 节点同时运行 Ollama，建议在 GPU Overlay 中保持 `CEIVI_UNLOAD_HEAVY_AFTER_USE=1` 并将 `CEIVI_VRAM_LIMIT_MB` 设为 `3600`（或在精修期间暂停重型 LLM 驻留），避免显存竞争 OOM。

---

## 开源模型与许可证说明

全部 AI 权重均受 **MIT / Apache-2.0** 许可保护，运行时自动校验 `backend/weights_manifest.json` 锁定 SHA-256。本仓库不含任何模型权重文件、用户照片、缓存或密钥；示例图归属说明见 [FIXTURE_LICENSES.md](FIXTURE_LICENSES.md)。
