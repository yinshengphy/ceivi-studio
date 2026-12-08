# Ceivi Studio (曦微影像) (`v2.6.1-k3s-cpu-candidate`) — 单节点 K3s（Linux `amd64` CPU-Only）+ 私有 HTTPS 试用（Fail-Closed 认证）+ Cloudflare Tunnel → Traefik 声明式部署与回滚手册

> **目标节点契约**：Linux `amd64` · 单节点 `K3s v1.36.2+k3s1` · 12 逻辑 CPU · 总计 ~15 GiB RAM（约 ~10 GiB 可用）· 默认 `local-path` SSD 存储（独立数据盘已满，**绝不挂载独立数据盘或 `hostPath`**）· 既有 Traefik Ingress 与既有 Cloudflare Tunnel · RTX 2060 6 GiB 已被 Ollama 独占 · **宿主机无 Docker/构建工具**（直接通过 `sudo k3s ctr images import` 导入已测试的 `linux/amd64` OCI 归档）。  
> **安全与隔离红线**：
> - 独立 Namespace：`ceivi`（无任何集群级 RBAC、`ClusterRole` 或共享基础设施变更）
> - Pod 安全基线：`runAsNonRoot: true`（UID `10001`）、`readOnlyRootFilesystem: true`、`privileged: false`、`allowPrivilegeEscalation: false`、`capabilities.drop: ["ALL"]`、`seccompProfile: RuntimeDefault`、`automountServiceAccountToken: false`、`hostNetwork/hostPID/hostIPC: false`
> - 严格 CPU-Only：`CEIVI_DEVICE=cpu`、`NVIDIA_VISIBLE_DEVICES=none`、零 `nvidia.com/gpu` 请求，**100% 不触碰现有 Ollama GPU 负载**
> - **Fail-Closed 认证**：公网私有试用必须启用 `deploy/k3s-private-trial/cloudflare-access` 或 `deploy/k3s-private-trial/proxy-auth`，未认证请求一律返回 `401`（配置缺失返回 `503`），无法上传图片、查询 `/api/jobs/*` 或读取 `/api/cache/*`
> - **硬准入限流**：默认 `CEIVI_MAX_CONCURRENT_HEAVY=2`、`CEIVI_MAX_QUEUED_JOBS=4`、`CEIVI_MAX_UPLOAD_BYTES=32MiB`、`CEIVI_MAX_INFLIGHT_UPLOAD_BYTES=64MiB`，饱和返回可恢复 `429`/`503`（含 `Retry-After`），保活 `/api/health` 并保留重复提交去重
> - 本发布包不含任何真实域名、宿主机 IP、SSH 信息、Cloudflare Token、Shared Secret 或远端工作区绝对路径。

---

## 1. 流量链路、Fail-Closed 认证与 Cloudflare 100s 超时防护设计

```text
Public HTTPS (https://${CEIVI_PUBLIC_HOST})
   │  Cloudflare Edge TLS + Cloudflare Access（或独立认证代理）
   ▼
Existing cloudflared Tunnel（仅新增 1 条 hostname 路由，不动既有 Ollama / 其他服务）
   │  HTTP Host: ${CEIVI_PUBLIC_HOST} -> Traefik `web` 入口
   ▼
Traefik Ingress (`ingressClassName: traefik`, Namespace `ceivi`)
   │  Middleware: `ceivi-upload-limit` (最大 64 MiB 上传)
   │  ServersTransport: `ceivi-transport` (`responseHeaderTimeout: 90s`)
   ▼
Service `ceivi-studio.ceivi.svc.cluster.local:8000` -> Pod `ceivi-studio` (1 replica, CPU-only)
   ├─ Fail-Closed Auth Middleware: 强制校验 Cf-Access-Jwt-Assertion / CF_Authorization (RS256 JWKS)
   │                               或独立代理 X-Ceivi-Proxy-Secret + X-Forwarded-User
   ├─ Admission Controller: 限制在途上传总内存 / 活动+排队任务数 / 同步重接口并发
   ├─ GET  /api/health, /api/healthz  -> 探针始终异步无阻塞 (< 10ms)，未认证仅返回脱敏摘要
   ├─ POST /api/analyze/portrait/jobs -> 异步入队，< 50ms 返回 202（饱和返回 429 + Retry-After）
   ├─ GET  /api/jobs/{jobId}          -> 认证后每 700ms 轮询真实阶段百分比进度，免疫 Cloudflare 524
   └─ GET  /api/cache/*               -> 认证后返回 `Cache-Control: private, max-age=3600`（禁止共享 CDN 缓存）
```

---

## 2. 持久化、权重 SHA-256 校验与存储留存计划

| 卷名 | 类型与大小上限 | 挂载路径 | 用途与留存策略 |
| :--- | :--- | :--- | :--- |
| `weights` | PVC `ceivi-weights-pvc`（`local-path` SSD，`2Gi` RWO） | `/app/backend/weights` | 存放开源 ONNX/TFLite 权重；**所有下载与加载均对照 `/app/backend/weights_manifest.json` 强制校验 SHA-256**（`CEIVI_VERIFY_WEIGHT_SHA256=1`），损坏/篡改直接拒绝 |
| `cache` | `emptyDir`（`sizeLimit: 1Gi`） | `/app/backend/cache` | SHA-256 语义蒙版与底板 LRU 缓存，`CEIVI_DISK_CACHE_DIRS=64` 自动淘汰（稳态 < 350 MiB）；Pod 重建即清空 |
| `tmp` | `emptyDir`（`sizeLimit: 256Mi`） | `/tmp` | 配合 `readOnlyRootFilesystem: true`，供 `HOME=/tmp`、上传临时缓冲与 Python/MediaPipe 运行时使用 |

> 后端无数据库，用户自定义预设保存在浏览器 `localStorage`（`ceivi_studio_custom_presets_v1`），无服务端用户原图永久落盘。

---

## 3. 无 Docker 宿主机导入已测试 `linux/amd64` OCI 镜像归档

因为目标 K3s 宿主机没有安装 Docker/构建工具，请直接导入本次随包交付的**实际自测通过的 `linux/amd64` 镜像归档** `ceivi-studio-2.6.1-cpu-amd64.oci.tar.gz`（或由校验分片合并还原）：

```bash
# 方式 A：若传输了单文件归档，先核验 SHA-256（与发布报告中记录的值严格一致）
sha256sum ceivi-studio-2.6.1-cpu-amd64.oci.tar.gz

# 方式 B：若通过 100 MiB 分片传输，先校验每个分片再合并校验
cd oci_parts_v261
sha256sum -c SHA256SUMS.txt
cat ceivi-studio-2.6.1-cpu-amd64.oci.tar.gz.part.* > ../ceivi-studio-2.6.1-cpu-amd64.oci.tar.gz
cd ..
sha256sum ceivi-studio-2.6.1-cpu-amd64.oci.tar.gz

# 直接流式解压导入 K3s containerd（命名空间 k8s.io，无需 Docker）
gunzip -c ceivi-studio-2.6.1-cpu-amd64.oci.tar.gz | sudo k3s ctr images import -

# 核验导入结果（预期可见 docker.io/library/ceivi-studio:2.6.1-cpu-amd64）
sudo k3s ctr images ls | grep ceivi-studio
```

> **备选（若在其他有 Docker 的 x86_64 机器上自行重构建）**：
> ```bash
> tar -xzf ceivi-studio-v2.6.1-k3s-cpu-candidate.tar.gz && cd ceivi-studio
> docker build --platform linux/amd64 -t ceivi-studio:2.6.1-cpu-amd64 .
> docker save ceivi-studio:2.6.1-cpu-amd64 | gzip -6 > ceivi-studio-2.6.1-cpu-amd64.oci.tar.gz
> ```

---

## 4. 声明式部署（私有 HTTPS 试用 — Fail-Closed 认证必选）

### 方案 A（推荐）：Cloudflare Access Fail-Closed（RS256 JWKS 验签）

在 Cloudflare Zero Trust 控制面为 `${CEIVI_PUBLIC_HOST}` 创建 Access Application 并记录 **Team Domain** 与 **Application Audience (AUD)**，随后在 K3s 宿主机**带外创建 Secret**（绝不写入 YAML）：

```bash
export CEIVI_PUBLIC_HOST="<your-public-https-hostname>"
export CF_TEAM_DOMAIN="<your-team>.cloudflareaccess.com"
export CF_ACCESS_AUD="<your-cf-access-application-aud>"

# 1. 创建命名空间与带外认证 Secret
kubectl create namespace ceivi --dry-run=client -o yaml | kubectl apply -f -
kubectl -n ceivi create secret generic ceivi-cf-access-config \
  --from-literal=CEIVI_CF_ACCESS_TEAM_DOMAIN="${CF_TEAM_DOMAIN}" \
  --from-literal=CEIVI_CF_ACCESS_AUD="${CF_ACCESS_AUD}" \
  --dry-run=client -o yaml | kubectl apply -f -

# 2. 生成本地 Hostname Overlay（继承 fail-closed cloudflare-access overlay）
mkdir -p deploy/overlay-private-trial
cat <<EOF > deploy/overlay-private-trial/kustomization.yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
resources:
  - ../k3s-private-trial/cloudflare-access
patches:
  - target:
      group: networking.k8s.io
      version: v1
      kind: Ingress
      name: ceivi-studio
      namespace: ceivi
    patch: |-
      - op: replace
        path: /spec/rules/0/host
        value: "${CEIVI_PUBLIC_HOST}"
EOF

# 3. 渲染复核并声明式部署
kubectl kustomize deploy/overlay-private-trial
kubectl apply -k deploy/overlay-private-trial
kubectl -n ceivi rollout status deployment/ceivi-studio --timeout=360s
```

### 方案 B：独立认证代理 Fail-Closed（`proxy_header` 模式，适配 `oauth2-proxy` / Traefik ForwardAuth）

若不使用 Cloudflare Access，可在 `ceivi` Namespace 部署独立认证代理（通过 Traefik `ForwardAuth` 见 `deploy/k3s-private-trial/proxy-auth/forwardauth-middleware-template.yaml`），与后端共享同一个带外 K8s Secret：

```bash
kubectl create namespace ceivi --dry-run=client -o yaml | kubectl apply -f -
SHARED_SECRET=$(openssl rand -hex 32)
kubectl -n ceivi create secret generic ceivi-proxy-auth-secret \
  --from-literal=CEIVI_PROXY_SHARED_SECRET="${SHARED_SECRET}" \
  --dry-run=client -o yaml | kubectl apply -f -
# 本地 Overlay 将 resources 指向 ../k3s-private-trial/proxy-auth 并挂载 ForwardAuth Middleware 即可
```

### 权重 SHA-256 运行时核验（含 ABPN 与可选 RetouchFormer）

`weights-bootstrap` initContainer 会下载并按 `/app/backend/weights_manifest.json` 强制校验核心权重（MediaPipe Face + SelfieMulticlass + EasyPortrait 512px + MI-GAN v2 + MODNet/BiRefNet + LaMa ONNX）；预导出的 ABPN 3 模型需置入权重 PVC。可选的深度祛瑕模型 **RetouchFormer**（`retouchformer_fp32.onnx` / GPU 用 `retouchformer_fp16.onnx`，由 `backend/tools/retouchformer/export_onnx.py` 离线导出）缺失时不会影响健康探针或严格模式，仅将 `/api/health` 中的 `features.deepRetouch` 置为 `false`。可随时执行只读完整性审计：

```bash
POD=$(kubectl -n ceivi get pod -l app=ceivi-studio -o jsonpath='{.items[0].metadata.name}')
kubectl -n ceivi exec "$POD" -- python3 /app/backend/download_weights.py --verify-only
```

> **Capacitor 移动端跨域与认证提示**：后端通过 `CEIVI_CORS_ORIGINS` 默认放行 `capacitor://localhost` / `https://localhost` 与本地开发端口。若在原生 Capacitor WebView 中访问开启 `CEIVI_AUTH_MODE=cloudflare_access` 的远端服务，跨源请求可能无法自动携带 `SameSite` `CF_Authorization` Cookie，后续移动私测版需配合请求头令牌认证（如 `Cf-Access-Jwt-Assertion` / Service Token 或规划中的 Bearer Token 头认证，见 `backend/app/auth.py` TODO）。

---

## 5. 接入既有 Cloudflare Tunnel → Traefik

由 Codex/运维使用本机已认证凭据，在现有 Cloudflare Tunnel 中**仅追加 1 条**公共主机名规则（保持既有 Ollama、DNS 及其他服务完全不变）：

- **Public Hostname**：`${CEIVI_PUBLIC_HOST}`
- **Service**：`http://traefik.kube-system.svc.cluster.local:80`（若 `cloudflared` 运行在宿主机 systemd，则指向 `http://127.0.0.1:80`）
- **HTTP Host Header**：`${CEIVI_PUBLIC_HOST}`

---

## 6. 集群内与公网 HTTPS 门禁验收命令（Codex 最终验收）

```bash
# 1. 未认证直连健康探针：预期 HTTP 200 且仅返回脱敏摘要（不含 RSS/models/cacheStats）
curl -fsS -H "Host: ${CEIVI_PUBLIC_HOST}" http://127.0.0.1/api/health | python3 -m json.tool

# 2. Fail-Closed 认证门禁验收：未认证请求 MUST 返回 401（禁止上传、禁止读任务、禁止读缓存）
curl -s -o /dev/null -w "unauth_upload=%{http_code}\n" -H "Host: ${CEIVI_PUBLIC_HOST}" \
  -X POST -F "image=@/path/to/test.jpg" http://127.0.0.1/api/analyze/portrait/jobs
curl -s -o /dev/null -w "unauth_jobs=%{http_code}\n" -H "Host: ${CEIVI_PUBLIC_HOST}" \
  http://127.0.0.1/api/jobs/job_probe
curl -s -o /dev/null -w "unauth_cache=%{http_code}\n" -H "Host: ${CEIVI_PUBLIC_HOST}" \
  http://127.0.0.1/api/cache/index.json
# 预期全部返回 401！

# 3. 确认宿主机 RTX 2060 仍 100% 归属 Ollama
nvidia-smi

# 4. 经 Cloudflare Access 认证后的公网 HTTPS 异步冷推理与浏览器冒烟验收
# （浏览器完成 Cloudflare Access 登录获取会话 Cookie 后，访问 https://${CEIVI_PUBLIC_HOST}
#   验证：导入照片 -> 可见进度条 -> 202 异步完成无 524 -> 美颜/预设/批量同步 -> 原尺寸导出）
```

---

## 7. 声明式回滚与彻底清理（零副作用）

```bash
# A. 回滚至上一版 Deployment（保留权重 PVC）
kubectl -n ceivi rollout undo deployment/ceivi-studio
kubectl -n ceivi rollout status deployment/ceivi-studio --timeout=180s

# B. 仅切断公网入口（保留 Pod 与日志排障）
kubectl -n ceivi delete ingress ceivi-studio

# C. 完全卸载整个独立 Namespace（不影响任何其他服务、Traefik 或 Ollama）
kubectl delete -k deploy/overlay-private-trial
# 随后在 Cloudflare Tunnel / Access 移除新增的 ${CEIVI_PUBLIC_HOST} 规则即可
```
