# 手机端重构 · 协作契约（v1）

本文件是并行开发的唯一事实来源。各工作流只修改自己负责的目录；需要跨界改动时，先在这里登记，再动代码。

## 0. 产品范围
- **移动优先**：竖屏手机为主；平板和 PC 暂时复用同一布局（画布更大、面板居中，最大宽度约 720px）。完整的平板/PC 布局放到后续迭代。
- **后续会打包为 Android App（Capacitor）**，必须遵守：
  - 所有资源使用相对路径（Vite `base: './'`）；
  - API 根地址可配置：`VITE_API_BASE`，运行时可在「设置」页修改并存入 localStorage；默认同源 `''`；
  - 平台能力全部经 `frontend/src/platform/` 适配层调用：选图、保存到相册、分享、震动反馈、返回键、持久化存储、安全区。业务代码禁止直接调用 `navigator.share`、`<a download>`、`navigator.vibrate` 等平台 API；
  - 不依赖 hover，不依赖键盘；统一使用 Pointer Events；画布设置 `touch-action: none`；
  - 返回键（浏览器 history `popstate`，以后接 Capacitor App 插件）按「关闭弹层 → 退出当前工具 → 返回首页」逐级处理；
  - 监听 WebGL `webglcontextlost` / `webglcontextrestored` 并自动恢复；
  - 编辑时使用代理图（长边：手机 2048 / 平板 3072 / PC 4096，同时受 `MAX_TEXTURE_SIZE` 约束），导出时再用全分辨率，必要时分块渲染（iOS canvas 面积上限约 16.7MP）；
  - 后端需支持 CORS 白名单，至少包含 `capacitor://localhost`、`http://localhost`、`https://localhost`。

## 1. 信息架构（参考效果图 `docs/mobile-redesign/mockups/*.jpg`）
- **首页**：导入照片（主按钮）、最近编辑（IndexedDB 持久化原图 Blob、缩略图和 recipe）、设置（服务器地址、关于）。
- **编辑页**：
  - 顶栏：返回 · 撤销 / 重做 · 导出；
  - 画布：长按或点对比按钮看原图，双指缩放和平移；
  - 底部 6 个 Tab：`预设 | 美颜 | 调整 | 背景 | 裁剪 | 消除`；
  - 每个 Tab 内：横滑工具 chip → 单个滑杆（带数值气泡，双击归零）。

| Tab | 工具 → recipe 字段 / 接口 |
|---|---|
| 预设 | 分类 `人像 / 胶片 / 氛围 / 黑白`；缩略图用当前照片实时渲染；强度滑杆 |
| 美颜 | 一键美颜（组合）· 磨皮 `portrait.skin.neutralGray + smooth` · 祛瑕 `portrait.blemish.acne`，附「深度」开关（RetouchFormer，见 §3）· 美白 `skin.whiten` · 黑眼圈 `blemish.darkCircles` · 法令纹 `blemish.nasolabial` · 亮眼 `eyesTeeth.eyeBright` · 白牙 `eyesTeeth.teethWhiten` · 瘦脸 `liquify.slimFace` · 大眼 `liquify.bigEyes` |
| 调整 | 自动（`/api/auto-color`）· 曝光 · 对比度 · 高光 · 阴影 · 色温 · 色调 · 饱和度 · 自然饱和度 · 清晰度 · 锐化 · 暗角 · 颗粒 · **专业**（打开底部 sheet：曲线 RGB/R/G/B 和 HSL 8 色） |
| 背景 | 进入时自动抠图（`/api/matting`）；原背景 / 虚化（强度）/ 纯色（色板）/ 预设背景 / 自定义图片 |
| 裁剪 | 比例（自由 / 原比例 / 1:1 / 3:4 / 4:3 / 9:16 / 16:9）· 旋转 90° · 水平翻转 · 拉直刻度尺 |
| 消除 | 涂抹 / 橡皮 · 画笔大小 · 一键消除（`/api/inpaint`）；支持触控笔压感 |

- **导出 sheet**：尺寸（原图 / 2K / 1080P）· 格式（JPG / PNG）· 画质 · 保存到相册 · 分享。

## 2. 删除的功能
批量同步、分享码、`.cube`/`.xmp` 导入、自定义预设、胶片栏、星级、虚拟副本、RAW 解码、直方图、快捷键面板、局部蒙版、色轮、色彩匹配、妆容、头发、全身美型（姿态）、衣服去褶、纯色背景清理、AI 增强、重新打光。

## 3. 后端 API（精简后保留的接口）
- `GET /api/health`（及 `/api/healthz`）：包含 `features: { deepRetouch: boolean }`（RetouchFormer 可选权重是否就绪，未认证脱敏响应同样返回；权重缺失不影响 `status="ok"` 或 `missing_required_models`）；完整响应另含 `optional_models.retouchformer: { available, weightPresent, weightFile, loaded, provider, estimatedVramMb, reason }`。
- `POST /api/analyze/portrait`、`POST /api/analyze/portrait/jobs`、`GET /api/jobs/{job_id}`：
  - 懒分析仅执行「MediaPipe 人像分割 + 478 点人脸关键点 + 512px EasyPortrait 五官解析 + ABPN 磨皮/祛瑕/祛纹」，不再在分析阶段执行抠图、姿态或 `cleanBgPlate`；基础响应字段为 `{ photoHash, width, height, faces, masks, deltas: { neutralGrayDelta, blemishDelta, wrinkleDelta }, timingMs }`（不含 `pose` / `poses` / `cleanBgPlate`）。
  - 可选深度祛瑕参数（支持 multipart Form 字段或 URL query 参数，Form 优先）：
    - `deep_retouch`：布尔字符串（`"1" | "true" | "yes" | "on"` 启用，不区分大小写，默认不启用）。
    - `deep_strength`：`0..1` 浮点数，默认 `0.6`（服务端截断到 `[0, 1]` 并按 `0.05` 步长量化以稳定缓存键；非法数值返回 HTTP 400）。
  - 深度祛瑕响应扩展（仅在请求启用 `deep_retouch` 时出现）：
    - `deltas.deepRetouchDelta?: string`（`/api/cache/...` JPEG，构建在 `blemishDelta` 之上的掩码引导低频融合结果，可直接替代 `blemishDelta` 且保留原生高频毛孔；仅推理成功时返回）。
    - `deltas.imperfectionMask?: string`（`/api/cache/...` 灰度 PNG，经皮肤保护门控的软瑕疵掩码；仅推理成功时返回）。
    - `deepRetouch`：`{ requested: true, applied: boolean, available: boolean, strength: number, faces?: number, provider?: string, weightFile?: string, timingMs?: number, params?: { strength, threshold, alpha, lowpassSigma } | { skipped }, reason: string | null }`。
    - 可选降级契约：若请求 `deep_retouch=true` 但权重未部署或运行异常，接口仍返回 HTTP 200 及完整 ABPN 结果，并附带 `deepRetouch: { requested: true, applied: false, available: false, strength, reason }`（运行异常结果不写缓存）。
- `POST /api/matting`（保留全部 4 套抠图引擎：`birefnet_matting` / `ben2` / `birefnet_lite` / `modnet`；返回 `{ photoHash, alphaMatteUrl, decontaminatedFgUrl, timingMs }`）。
- `POST /api/inpaint`（MI-GAN v2 局部 + LaMa 大面积；返回 `{ photoHash, resultUrl, timingMs }`）。
- `POST /api/auto-color`（返回 `{ photoHash, temp, tint, exposure, contrast, highlights, shadows, whites, blacks, timingMs }`）。
- 删除：`/api/clothing-dewrinkle`、`/api/pure-bg-clean`、`/api/color-match`、`/api/enhance`、`/api/decode-raw`、`/api/export/batch-zip`；删除 `yolox_person_det`、`rtmw_wholebody_pose`、`mediapipe_pose_landmarker` 姿态模型。

## 4. 预设模块契约（`frontend/src/presets/` 归预设工作流所有）
- 继续导出：`BUILTIN_PRESETS`、`PRESET_CATEGORIES`、`getLutStripForStyle(styleId)`、`applyPresetToRecipe(recipe, preset, intensity, scope?, stats?)`。
- `PresetCategory` 改为 `'portrait' | 'film' | 'mood' | 'bw'`，只由预设工作流修改 `types/recipe.ts` 中的这一处类型和 `PresetItem`。
- 预设**只修改 `recipe.color`**（含 LUT），不改 portrait / liquify。
- 新增纯函数 `computeAdaptiveBase(stats: ImageStats): Partial<ColorSettings>`，以及 `ImageStats` 类型（亮度均值、分位数 p5/p50/p95、平均色度和 a/b 偏色等）。前端用代理图的 256px 缩略图计算 `ImageStats`，函数 `computeImageStats(imageData)` 由预设工作流在 `presets/imageStats.ts` 中提供。

## 5. 工作流归属
| 工作流 | 目录 |
|---|---|
| 前端 UI 重构 | `frontend/`（`frontend/src/presets/` 除外） |
| 预设重做 | `frontend/src/presets/`、`tools/presets/`、`types/recipe.ts` 中的 PresetCategory/PresetItem |
| 后端 | `backend/`、`deploy/`、`docker*`、`Dockerfile*` |
