# PixCake Web Studio (`v2.9.0`)

AI 商业人像精修与专业暗房 Web 工作台 — 前端 **WebGL2 5-Pass 实时渲染引擎（60fps + 原尺寸全像素无损导出）** + 后端 **FastAPI 严格无回退开源视觉推理引擎（自动锁定当前硬件支持的最高规格模型，100% MIT / Apache-2.0 商业安全）**。

## 核心特性

- **严格无回退 · 硬件最高规格策略（v2.9.0）**：
  - **绝不静默降级**：禁止任何模型向弱模型、CUDA 向 CPU、或神经网络向传统 OpenCV 算法静默回退；若所需最高规格模型权重缺失/损坏或推理失败，直接返回明确的 **HTTP 503 (`model_unavailable`)**。
  - **发丝级抠图**：CUDA GPU（≥2GB 显存，如 RTX 2060 6GB）严格锁定 **BiRefNet-Matting Swin-L 1024px**（2025，MIT，897MB 专版）；低显存 CUDA 锁定 **BEN2 Base 1024px FP16**（2025，MIT）；大内存 CPU 锁定 **BiRefNet-Lite**，4GiB 轻量 CPU 锁定 **MODNet**。
  - **512×512 像素级五官解析**：GPU 与 CPU 全平台严格锁定 **EasyPortrait FPN-ResNet50 512px**（WACV 2024，Apache-2.0），按人脸高分 ROI 输出 8 类软概率掩码（皮肤/左右眉/左右眼/嘴唇/牙齿）。
  - **多人全身 133 点姿态骨骼**：GPU 与 CPU 全平台严格锁定 **OpenMMLab YOLOX-m HumanArt + RTMW-x Cocktail14 133 点**（2024，Apache-2.0），支持合照多人同步美体液化。
  - **神经网络磨皮与祛痘**：严格锁定 **阿里达摩院 ABPN**（`retouch_generator` + `local_detection` + `local_inpainting`，Apache-2.0），禁止回退至引导滤波 / DoG+Telea。
  - **神经网络局部消除与背景底板**：小/中面积消除笔严格锁定 **Picsart MI-GAN Pipeline v2**（ICCV 2023，MIT），大面积消除与防畸变背景底板严格锁定 **LaMa**（Apache-2.0）。
- **高频无损残差合成（v2.7.0 锐度修复）**：WebGL2 引擎为原图生成硬件 Mipmap，在 Pass 1 使用 `textureLod` 按 AI 贴图实际尺度提取低频修正偏移量并保留原生高频毛孔与边缘细节（`applyScaleMatchedDelta`）；画布预览上限 `2400px`，Pass 5 Unsharp Mask 随输出分辨率自适应缩放。
- **公网私有部署安全基线**：
  - Fail-Closed 认证中间件（`PIXCAKE_AUTH_MODE=cloudflare_access` RS256 JWKS 验签或 `proxy_header` 独立认证代理），全量保护上传、`/api/jobs/*` 与 `/api/cache/*`。
  - 硬准入限流（活跃/排队任务数、同步重接口并发、单文件体积、在途上传总内存），饱和返回可恢复 `429`/`503` 并保持 `/api/health` 无阻塞响应。
  - 运行时权重 SHA-256 强制校验（`backend/weights_manifest.json` + `download_weights.py --verify-only`）。

---

## 硬件最高规格模型矩阵（严禁静默回退）

| 能力 | 环境变量 | CUDA GPU（≥2GB 显存） | CUDA GPU（<2GB 显存） | CPU（≥4GB 预算） | CPU（<4GB 预算） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **人像抠图** | `PIXCAKE_MATTING_ENGINE` | `birefnet_matting` (Swin-L, MIT) | `ben2` (FP16, MIT) | `birefnet_lite` (MIT) | `modnet` (Apache-2.0) |
| **五官解析** | `PIXCAKE_FACE_PARSING_ENGINE` | `easyportrait` (512px) | `easyportrait` (512px) | `easyportrait` (512px) | `easyportrait` (512px) |
| **多人骨骼** | `PIXCAKE_POSE_ENGINE` | `rtmw` (133点多人) | `rtmw` (133点多人) | `rtmw` (133点多人) | `rtmw` (133点多人) |
| **磨皮祛痘** | — | `abpn` (3-model ONNX) | `abpn` (3-model ONNX) | `abpn` (3-model ONNX) | `abpn` (3-model ONNX) |
| **局部消除 / 底板** | `PIXCAKE_INPAINT_ENGINE` | `migan` (局部) + `lama` (大面积) | `migan` + `lama` | `migan` + `lama` | `migan` + `lama` |

> 若希望启用极致发丝抠图 **BiRefNet-Matting Swin-L（897MB，MIT）**：先执行 `python3 backend/download_weights.py --with-birefnet-matting`，再设置 `PIXCAKE_MATTING_ENGINE=birefnet_matting`。

---

## 快速启动

### 1. NVIDIA GPU 一键启动（推荐，需 Linux + NVIDIA Driver ≥ 525 + NVIDIA Container Toolkit）

```bash
cp .env.example .env
docker compose -f docker-compose.gpu.yml up --build -d
# 访问 http://localhost:8000 ，验证 GPU 与新模型引擎状态：
curl -fsS http://127.0.0.1:8000/api/health | python3 -m json.tool
```

### 2. CPU-Only 一键启动

```bash
docker compose -f docker-compose.cpu.yml up --build -d
```

### 3. 本地开发（前后端分离）

```bash
# 后端（GPU 环境请改用 backend/requirements-cuda.txt 并设置 PIXCAKE_DEVICE=cuda）
pip install -r backend/requirements.txt
python3 backend/download_weights.py --with-lama --with-modnet
PIXCAKE_DEVICE=auto python3 -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000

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

> **RTX 2060 6GB 与 Ollama 共存提示**：若单卡 6GB 节点同时运行 Ollama，建议在 GPU Overlay 中保持 `PIXCAKE_UNLOAD_HEAVY_AFTER_USE=1` 并将 `PIXCAKE_VRAM_LIMIT_MB` 设为 `3600`（或在精修期间暂停重型 LLM 驻留），避免显存竞争 OOM。

---

## 开源模型与许可证说明

全部 AI 权重均受 **MIT / Apache-2.0** 许可保护，运行时自动校验 `backend/weights_manifest.json` 锁定 SHA-256。本仓库不含任何模型权重文件、用户照片、缓存或密钥；示例图归属说明见 [FIXTURE_LICENSES.md](FIXTURE_LICENSES.md)。
