# Ceivi Studio (曦微影像) — Linux + NVIDIA RTX 2060 (6GB / 12GB) 部署指南 (`v3.0.0`)

本文档面向 **Ubuntu / Debian / Rocky Linux + NVIDIA RTX 2060（按 6GB VRAM 安全基线设计，兼容 12GB 版及任意 Turing / Ampere / Ada GPU）**，提供 **100% 开源模型、零闭源付费 API 依赖** 的开箱即用 GPU 加速部署方案。

---

## 1. 架构特性与 6GB 显存防 OOM 机制

- **严格硬件调度（`backend/core/device.py`）**：通过环境变量 `CEIVI_DEVICE=auto|cuda|cpu` 选择执行设备。
  - 在 Linux + RTX 2060 上启用 `CUDAExecutionProvider`（带显存硬上限 `gpu_mem_limit` 与 `kSameAsRequested` 按需分配策略）；若显式指定 `CEIVI_DEVICE=cuda` 但 CUDA 不可用，严格报错绝不静默回退 CPU。
  - **cuDNN 卷积算法调优（`CEIVI_CUDNN_CONV_ALGO_SEARCH`）**：默认 `auto` 对固定输入形状模型（BiRefNet-Matting、EasyPortrait、ABPN、LaMa、RetouchFormer）采用 `EXHAUSTIVE` 以榨干 Turing Tensor Core 性能，对动态输入形状模型（MI-GAN、MODNet）采用 `HEURISTIC` 避免重复寻优；可通过 `CEIVI_CUDNN_CONV_ALGO_SEARCH=HEURISTIC` 缩短首次冷启动时间。
- **离线 FP16 加速（`backend/tools/convert_fp16.py` + `CEIVI_PREFER_FP16=1`）**：
  - 支持将安全模型（`birefnet_matting`、`easyportrait_face_parsing`、`abpn_retouch_generator`）离线转为 `<stem>_fp16.onnx`（体积减半并启用 FP16 Tensor Core）；
  - **`lama_inpaint` 显式保持 FP32**：LaMa 含 Fast Fourier Convolution (FFT) 算子，FP16 易精度劣化或报错，工具默认拒绝转换。
  - 运行在 CUDA 上且 `<stem>_fp16.onnx` 与原权重同目录共存时自动优先加载 FP16（若已在 `weights_manifest.json` 登记 `variants.fp16` 则强制校验 SHA-256）。
- **6GB 显存安全调度（`backend/core/model_manager.py`）**：
  - 默认设置安全显存预算 `CEIVI_VRAM_LIMIT_MB=4500`（为系统/CUDA Context 预留 ~1.5GB 余量）；
  - **按需/自动淘汰重型模型**：`lama_inpaint`、`abpn_local_*` 与可选 `retouchformer`（强制 `release_after_use: True`）在用完或闲置超过 `CEIVI_HEAVY_IDLE_SEC=120` 秒时自动卸载并 `gc.collect()` 释放显存。

---

## 2. 100% 开源模型清单与 RTX 2060 显存/耗时参考（v3.0.0 精简版）

> 以下 RTX 2060 VRAM 与推理耗时均为基于模型参数量与输入尺度的**工程估算值（estimates）**，实际值以目标 GPU 实测为准。已移除姿态模型（YOLOX / RTMW / MediaPipe Pose）与 RAW/色彩匹配/增强旧接口。

| 模型名称 | 开源协议 | 权重体积 | 常驻策略 (CUDA) | RTX 2060 显存估算 | FP16 支持 | 用途 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `mediapipe_face_landmarker` | Apache-2.0 | 3.6 MB | 常驻 (CPU) | ~180 MB RAM | — | 多人脸检测 + 478 3D 关键点 |
| `mediapipe_selfie_multiclass` | Apache-2.0 | 15.6 MB | 常驻 (CPU) | ~220 MB RAM | — | 6 类人像基础分割（发/肤/衣/背景） |
| `easyportrait_face_parsing` | Apache-2.0 | 109 MB (FP16 ~54 MB) | 常驻 | ~380 MB (~240 MB FP16) | `convert_fp16.py` | 512px 像素级 8 类五官解析 |
| `abpn_retouch_generator` | Apache-2.0 | 51 MB (FP16 ~26 MB) | 常驻 | ~350 MB (~220 MB FP16) | `convert_fp16.py` | ABPN 神经中性灰磨皮（保 100% 毛孔） |
| `abpn_local_detection` + `inpainting` | Apache-2.0 | 69 + 138 MB | 按需加载/卸载 | ~900 MB | FP32 | ABPN 神经局部祛痘/祛斑检测与修复 |
| `birefnet_matting` | MIT | 897 MB (FP16 ~450 MB) | 常驻（按需 `/api/matting`） | ~1,650 MB (~1.0 GB FP16) | `convert_fp16.py` | 1024px Swin-L 发丝级人像抠图（≥2GB 显存主选） |
| `ben2_matting` | MIT | 213 MB (原生 FP16) | 按需（<2GB 显存主选） | ~720 MB | 原生 FP16 | 低显存 CUDA 1024px 发丝抠图 |
| `migan_inpaint` | MIT | 27 MB | 常驻 | ~220 MB | FP32 | 局部画笔消除笔 |
| `lama_inpaint` | Apache-2.0 | 198 MB | 按需加载/卸载 | ~1,850 MB | **强制 FP32 (FFT)** | 大面积结构化消除 |
| `retouchformer` (**可选**) | MIT | 698 MB FP32 / 364 MB FP16 | 按需加载，用后即释放 | ~1.6–2.2 GB FP16 (估算, `--attn-chunks 4`) | `export_onnx.py` | 512px FFHQ 深度祛瑕（掩码引导低频融合） |

---

## 3. Linux + RTX 2060 一键部署步骤

### 3.1 环境前置校验

确保 Linux 已安装 **NVIDIA 驱动 >= 525** 与 **CUDA 12.x + cuDNN 9.x** 运行库（可通过 pip 安装官方 CUDA 12 runtime wheel，无需完整 CUDA Toolkit）：

```bash
nvidia-smi
# 预期输出包含：NVIDIA GeForce RTX 2060 | Driver Version: 525+ | CUDA Version: 12.x
python3 --version   # 需要 Python 3.10 ~ 3.12
node -v             # 需要 Node.js >= 20（构建前端静态包）
```

### 3.2 创建独立 Python 虚拟环境并安装 CUDA GPU 依赖

```bash
cd pixcake-web

# 1. 创建项目专属 venv（start.sh 会自动检测并使用 backend/.venv）
python3 -m venv backend/.venv
source backend/.venv/bin/activate
pip install --upgrade pip

# 2. 安装 Linux CUDA 12.x 开源依赖（含 onnxruntime-gpu 与 CUDA 12 / cuDNN 9 runtime）
pip install -r backend/requirements-cuda.txt
```

> **注意**：请勿在同一虚拟环境中同时安装 `onnxruntime` 与 `onnxruntime-gpu`。如曾装过 CPU 版，先执行 `pip uninstall -y onnxruntime && pip install --force-reinstall onnxruntime-gpu`。

### 3.3 下载核心权重、可选离线转 FP16 与可选 RetouchFormer

```bash
# 1. 下载并 SHA-256 校验 CUDA 核心权重（含 BiRefNet-Matting 与 LaMa）
python3 backend/download_weights.py --with-birefnet-matting --with-lama

# 2. （可选，推荐 RTX 2060）离线转换安全模型为 FP16 并写入 manifest SHA-256
#    在包含 onnx + onnxconverter-common 的工具环境中执行（自动跳过并保护 LaMa FP32）：
python3 backend/tools/convert_fp16.py --weights-dir backend/weights --update-manifest --verify

# 3. （可选）导出 RetouchFormer 深度祛瑕 ONNX（详见 backend/tools/retouchformer/README.md）
# python3 backend/download_weights.py --with-retouchformer --retouchformer-python /tmp/rf_venv/bin/python

# 4. 只读完整性校验
python3 backend/download_weights.py --verify-only
```

### 3.4 构建前端生产包并一键启动服务

```bash
# 构建前端生产静态包至 frontend/dist
cd frontend
npm ci && npm run build
cd ..

# 启用 RTX 2060 CUDA 加速 + FP16 优先 + cuDNN 自动寻优一键启动（默认监听 0.0.0.0:8000）
CEIVI_DEVICE=cuda \
CEIVI_VRAM_LIMIT_MB=4500 \
CEIVI_PREFER_FP16=1 \
CEIVI_CUDNN_CONV_ALGO_SEARCH=auto \
CEIVI_ENABLE_LAMA=1 \
./start.sh --bg
```

> 若通过 Capacitor Android/iOS App 或独立域名访问，请按需配置 `CEIVI_CORS_ORIGINS`（逗号分隔白名单，默认已覆盖 `capacitor://localhost` / `https://localhost` / `http://localhost`）。若同时运行 Ollama，建议保持 `CEIVI_UNLOAD_HEAVY_AFTER_USE=1` 并将 `CEIVI_VRAM_LIMIT_MB=3600`。

### 3.5 验证 GPU 加速与特性状态

```bash
curl -s http://127.0.0.1:8000/api/health | python3 -m json.tool
```

预期关键输出字段：
```json
{
  "status": "ok",
  "version": "3.0.0",
  "device": "cuda",
  "gpu_name": "NVIDIA GeForce RTX 2060",
  "vram_limit_mb": 4500,
  "matting_engine": "birefnet_matting",
  "face_parsing_engine": "easyportrait",
  "inpaint_engine": "auto",
  "features": {
    "deepRetouch": false
  }
}
```
若已导出并放置 `retouchformer_fp16.onnx`（或 `retouchformer_fp32.onnx`）至 `backend/weights/`，`features.deepRetouch` 将自动变为 `true`。

停止后台服务：
```bash
./start.sh --stop
```
