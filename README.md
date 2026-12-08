# PixCake Web Studio (`v2.8.0`)

AI 商业人像精修与专业暗房 Web 工作台 — 前端 **WebGL2 5-Pass 实时渲染引擎（60fps + 原尺寸全像素无损导出）** + 后端 **FastAPI 新一代开源视觉推理引擎（支持 NVIDIA CUDA 12 GPU 与 CPU-Only 双模式，100% MIT / Apache-2.0 商业安全模型）**。

## 核心特性

- **新一代开源 AI 模型栈（v2.8.0 全面升级，100% MIT / Apache-2.0 可商用）**：
  - **发丝级抠图**：GPU 模式默认升级为 **BEN2 Base 1024px FP16**（2025.02，MIT，带置信度引导边缘细化 Refiner，212MB 适配 6GB 显存），并支持切换 **BiRefNet-Matting Swin-L 1024px**（2025，MIT，`PIXCAKE_MATTING_ENGINE=birefnet_matting`）、**BiRefNet-Lite** 与 CPU 轻量护耳 **MODNet**。
  - **512×512 像素级五官解析**：新增 **EasyPortrait FPN-ResNet50 512px**（WACV 2024，Apache-2.0），针对每张人脸独立裁剪高分辨率 ROI 输出皮肤、左右眉、左右眼、嘴唇与**牙齿** 8 类软概率掩码，替代粗糙的 256px 粗分割。
  - **多人全身 133 点姿态骨骼**：新增 **OpenMMLab YOLOX-m HumanArt + RTMW-x Cocktail14 133 点**（2024，Apache-2.0），GPU 自动启用、前端支持**合照多人同步美体液化**（瘦腰/长腿/瘦手臂/小头/天鹅颈按最近人脸精准配对），CPU 保持 MediaPipe Pose Lite 轻量回退。
  - **极速局部消除修补**：新增 **Picsart MI-GAN Pipeline v2**（ICCV 2023，MIT，仅 27MB / ~220MB 显存）处理局部消除笔与小瑕疵修补，搭配 **LaMa** 处理大面积全身背景底板重建。
- **高频无损残差合成（v2.7.0 锐度修复）**：WebGL2 引擎为原图生成硬件 Mipmap，在 Pass 1 使用 `textureLod` 按 AI 贴图实际尺度提取低频修正偏移量并保留原生高频毛孔与边缘细节（`applyScaleMatchedDelta`），彻底解决 1024px AI 贴图放大覆盖 4K/6K 原图导致的锐度暴跌；画布预览上限提升至 `2400px`，Pass 5 Unsharp Mask 随输出分辨率自适应缩放。
- **公网私有部署安全基线**：
  - Fail-Closed 认证中间件（`PIXCAKE_AUTH_MODE=cloudflare_access` RS256 JWKS 验签或 `proxy_header` 独立认证代理），全量保护上传、`/api/jobs/*` 与 `/api/cache/*`（自动下发 `Cache-Control: private`）。
  - 硬准入限流（活跃/排队任务数、同步重接口并发、单文件体积、在途上传总内存），饱和返回可恢复 `429`/`503` 并保持 `/api/health` 无阻塞响应。
  - 运行时权重 SHA-256 强制校验（`backend/weights_manifest.json` + `download_weights.py --verify-only`）。
  - 支持脱敏无示例图打包（默认空态导入画布 + 缺失静态资源严格返回 `404`）与示例图启用打包双形态。

---

## 模型与环境变量切换

| 能力 | 环境变量 | 可选值 | GPU 默认 (`auto`) | CPU 默认 (`auto`) |
| :--- | :--- | :--- | :--- | :--- |
| **人像抠图** | `PIXCAKE_MATTING_ENGINE` | `auto` / `ben2` / `birefnet_matting` / `birefnet_lite` / `modnet` | `ben2` (2025, MIT) | `modnet` (Apache-2.0) |
| **五官解析** | `PIXCAKE_FACE_PARSING_ENGINE` | `auto` / `easyportrait` / `mediapipe` | `easyportrait` (512px, Apache-2.0) | `easyportrait` (512px, Apache-2.0) |
| **人体骨骼** | `PIXCAKE_POSE_ENGINE` | `auto` / `rtmw` / `mediapipe` | `rtmw` (133点多人, Apache-2.0) | `mediapipe` (33点轻量) |
| **局部消除** | `PIXCAKE_INPAINT_ENGINE` | `auto` / `migan` / `lama` | `auto` (小中面积 MI-GAN + 大面积 LaMa) | `auto` |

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
