# PixCake Web Studio (`v2.7.0`)

AI 商业人像精修与专业暗房 Web 工作台 — 前端 **WebGL2 5-Pass 实时渲染引擎（60fps + 原尺寸全像素无损导出）** + 后端 **FastAPI 开源视觉推理引擎（支持 NVIDIA CUDA 12 GPU 与 CPU-Only 双模式，100% MIT / Apache-2.0 商业安全模型）**。

## 核心特性

- **高频无损残差合成（v2.7.0 锐度修复）**：WebGL2 引擎为原图生成硬件 Mipmap，在 Pass 1 使用 `textureLod` 按 AI 贴图实际尺度提取低频修正偏移量并保留原生高频毛孔与边缘细节（`applyScaleMatchedDelta`），彻底解决 1024px AI 祛痘/祛纹/祛褶皱贴图放大覆盖 4K/6K 原图导致的锐度暴跌；画布预览上限提升至 `2400px`，Pass 5 Unsharp Mask 随输出分辨率自适应缩放。
- **GPU (CUDA 12) & CPU 双引擎调度**：
  - **GPU 模式**（`Dockerfile.cuda` + `deploy/k3s-gpu/`）：内置 `onnxruntime-gpu` + CUDA 12 / cuDNN 9 运行时库，自动启用 **BiRefNet-Lite 1024px 抠图（~45ms）** 与 **LaMa / ABPN CUDA 加速**，默认 `PIXCAKE_VRAM_LIMIT_MB=4500` + `PIXCAKE_UNLOAD_HEAVY_AFTER_USE=1` 安全适配 RTX 2060 6GB 显存。
  - **CPU 模式**（`Dockerfile` + `deploy/k3s/`）：自动切换护耳版 MODNet（~0.4–2s）与异步任务队列 `POST /api/analyze/portrait/jobs`（`202 Accepted` + 进度轮询），免疫 Cloudflare Tunnel 100s 同步超时。
- **公网私有部署安全基线**：
  - Fail-Closed 认证中间件（`PIXCAKE_AUTH_MODE=cloudflare_access` RS256 JWKS 验签或 `proxy_header` 独立认证代理），全量保护上传、`/api/jobs/*` 与 `/api/cache/*`（自动下发 `Cache-Control: private`）。
  - 硬准入限流（活跃/排队任务数、同步重接口并发、单文件体积、在途上传总内存），饱和返回可恢复 `429`/`503` 并保持 `/api/health` 无阻塞响应。
  - 运行时权重 SHA-256 强制校验（`backend/weights_manifest.json` + `download_weights.py --verify-only`）。
  - 支持脱敏无示例图打包（默认空态导入画布 + 缺失静态资源严格返回 `404`）与示例图启用打包双形态。

---

## 快速启动

### 1. NVIDIA GPU 一键启动（推荐，需 Linux + NVIDIA Driver ≥ 525 + NVIDIA Container Toolkit）

```bash
cp .env.example .env
docker compose -f docker-compose.gpu.yml up --build -d
# 访问 http://localhost:8000 ，验证 GPU 状态：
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
