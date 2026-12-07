# PixCake Web Studio (`v2.6.0-k3s-cpu-candidate`) — 全链路自测与发布门禁报告

> **发布状态**：**PASS（CPU-Only Release Candidate 就绪）**  
> **版本标识**：后端 `2.6.0-k3s-cpu-candidate` · 前端 `2.6.0` · 容器镜像 `pixcake-web:2.6.0-cpu-amd64`  
> **验证环境**：Linux `x86_64`（2 核 CPU / 7.8 GiB RAM / 无 GPU）、Python 3.12.16、Node.js 22、Google Chrome Headless + WebGL2 SwiftShader（1440×900）、Docker BuildKit

---

## 一、全链路自测结果总览

| 测试层级 | 命令 / 范围 | 结果 | 实测关键指标与证据 |
| :--- | :--- | :---: | :--- |
| **前端类型检查与单测** | `cd frontend && npx tsc --noEmit && npx vitest run` | **PASS** | 0 TS 错误；**35/35 通过**（`presets.test.ts` 17/17 + `engine.test.ts` 18/18）；已修复 V2 调优预设断言并保留全部作用域隔离校验 |
| **前端生产构建** | `cd frontend && npm run build` | **PASS** | 1,631 modules 打包成功（4.95s），产出 `dist/assets/index-UP-cP0Di.js`（210.56 kB gzip） |
| **后端冷缓存回归测试** | `rm -rf backend/cache/* && PIXCAKE_DEVICE=cpu pytest -v -s` | **PASS** | **13/13 通过**（88.11s），0 OOM；启动 RSS `488.8 MB`；单人冷分析 `14.8–17.5s`（原 161s+OOM）；异步任务提交 `30.1 ms` 返回 `202` |
| **8 套件全冷缓存 Playwright 浏览器 E2E** | `cd tests/e2e && pytest -v -s test_full_app.py` | **PASS** | **37/37 像素与业务检查全绿**；**0 `console.error` / 0 `pageerror` / 0 非预期 HTTP ≥ 400**；覆盖冷异步进度条、模拟 503 故障恢复重试、真实文件导入、编辑、31 预设、批量同步、原尺寸 `896×1200` 导出；测试后稳态 RSS `1,915.5 MB` |
| **受限 `linux/amd64` 容器冒烟验证** | `docker build --platform linux/amd64` + `--read-only --cap-drop=ALL --user 10001:10001 --memory=4g --cpus=2` | **PASS** | 镜像构建成功（`1.97 GB`）；`HEAD /` 与 `GET /` 均 `200 OK`；冷异步 `POST /api/analyze/portrait/jobs` **`44.5 ms` 返回 `202`**，`19.62s` 完成 6 阶段推理，`/api/cache/*` 回读 `200 OK`，任务后 RSS `1,199.0 MB` |
| **K3s 部署包安全与隔离静态审计** | `deploy/k3s/*.yaml` + `deploy/K3S_CLOUDFLARE_DEPLOY.md` | **PASS** | 7 份 YAML 全部解析通过；零特权容器、零 `hostNetwork`、零 `hostPath`、零集群 RBAC、零 GPU 请求、零真实域名/凭据/远端路径 |
| **公网 HTTPS（Cloudflare Tunnel → Traefik）最终门禁** | 由 Codex 在家庭 K3s 集群执行 | **PENDING (Codex Owned)** | 远端云代理未触碰真实宿主机、K3s、Cloudflare Tunnel、Ollama 或 DNS |

---

## 二、本轮定位并闭环修复的真实缺陷

1. **前端预设单测失败（`presets.test.ts:531-543`）**：V2 降曝调优了 `all_wedding_couture` 参数而测试硬编码 V1 旧值；已更新为精确断言 V2 调优值并同步校验 `recipePatch` 与严格作用域隔离，Vitest 恢复 35/35 全绿。
2. **CPU 基线 OOM（Exit 137）与 161s 阻塞**：
   - 根因：`birefnet_lite.onnx`（固定 `1024×1024`）叠加 `enable_cpu_mem_arena=True` 单次 CPU 推理占用 `6.44 GB RSS` 且耗时 `84.45s`，同时重模型未在 CPU 模式下释放；
   - 修复：CPU 模式下关闭 ORT CPU Memory Arena/Pattern、按设备自动路由至耳廓保护融合 MODNet（`0.35–2.2s`，`143 MB RSS`，CUDA 环境自动切换 BiRefNet-Lite `1024px`）、启用重模型用后自动卸载（`PIXCAKE_UNLOAD_HEAVY_AFTER_USE=1`）。
3. **ABPN 局部祛痘 ONNX 维度不匹配（静默异常）**：`local_inpainting.onnx` 要求固定 `576×576` 输入而非 `512×512`，已改为动态探测模型输入尺寸（默认 `576`）并验证生效。
4. **Cloudflare Tunnel 100s 同步超时风险**：新增 `POST /api/analyze/portrait/jobs`（`202 Accepted` < 50ms）+ `GET /api/jobs/{jobId}`（700ms 轮询 6 阶段进度），前端升级进度条与可恢复失败重试横幅，并完成 503 故障注入与恢复重试 E2E 验证。
5. **Debian Slim 容器缺库与 `HEAD /` 405**：通过真实 `linux/amd64` 受限容器冒烟捕获 MediaPipe 1.3.0 缺失 `libEGL.so.1`（已补充 `libegl1` + `libgles2`）及 SPA 路由不支持 `HEAD`（已放开 `GET/HEAD`），复测全绿。
