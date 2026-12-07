import {
  API_ENDPOINTS,
  type AutoColorResponse,
  type ColorMatchResponse,
  type DeltaResponse,
  type HealthResponse,
  type InpaintResponse,
  type MattingResponse,
  type PortraitAnalyzeResponse,
  type PortraitJobResponse,
  type RawDecodeResponse,
} from '../types/recipe';

export type ImageSourceInput = File | Blob | string;

export interface AnalyzeProgressInfo {
  stage: string;
  stageLabel: string;
  progress: number;
  elapsedMs: number;
}

export interface AnalyzePortraitOptions {
  force?: boolean;
  onProgress?: (info: AnalyzeProgressInfo) => void;
  pollIntervalMs?: number;
  maxWaitMs?: number;
}

class AiClientError extends Error {
  status: number;
  endpoint: string;

  constructor(endpoint: string, status: number, message: string) {
    super(message);
    this.name = 'AiClientError';
    this.status = status;
    this.endpoint = endpoint;
  }
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number
): Promise<Response> {
  const controller = new AbortController();
  const timer = globalThis.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new AiClientError(url, 408, `请求超时 (${Math.round(timeoutMs / 1000)}s)，请重试`);
    }
    throw err;
  } finally {
    globalThis.clearTimeout(timer);
  }
}

function sleepMs(ms: number): Promise<void> {
  return new Promise((resolve) => globalThis.setTimeout(resolve, ms));
}

// Client-side memory cache keyed by `${cacheKey}:${endpoint}` to avoid redundant uploads
const responseCache = new Map<string, unknown>();
const inflightRequests = new Map<string, Promise<unknown>>();
const blobCache = new Map<string, Blob>();

/**
 * Resolve a File, Blob, DataURL, or relative/absolute URL into a Blob suitable for FormData upload.
 */
async function resolveToBlob(
  source: ImageSourceInput,
  fallbackFilename = 'image.jpg'
): Promise<{ blob: Blob; filename: string }> {
  if (source instanceof File) {
    return { blob: source, filename: source.name || fallbackFilename };
  }
  if (source instanceof Blob) {
    return { blob: source, filename: fallbackFilename };
  }
  if (typeof source === 'string') {
    const cached = blobCache.get(source);
    if (cached) {
      return { blob: cached, filename: extractFilename(source, fallbackFilename) };
    }
    const res = await fetch(source);
    if (!res.ok) {
      throw new AiClientError(
        source,
        res.status,
        `无法加载图像资源 (${res.status}): ${source}`
      );
    }
    const contentType = (res.headers.get('content-type') || '').toLowerCase();
    if (contentType.includes('text/html')) {
      throw new AiClientError(
        source,
        404,
        `图像资源不存在或返回了 HTML 页面: ${source}`
      );
    }
    const blob = await res.blob();
    if (!source.startsWith('data:') && blobCache.size < 32) {
      blobCache.set(source, blob);
    }
    return { blob, filename: extractFilename(source, fallbackFilename) };
  }
  throw new Error('Unsupported image source');
}

function extractFilename(url: string, fallback: string): string {
  if (url.startsWith('data:') || url.startsWith('blob:')) {
    return fallback;
  }
  try {
    const clean = url.split('?')[0];
    const seg = clean.split('/').pop();
    return seg && seg.includes('.') ? seg : fallback;
  } catch {
    return fallback;
  }
}

async function computeQuickKey(source: ImageSourceInput): Promise<string> {
  if (typeof source === 'string') {
    if (source.startsWith('data:')) {
      return `data:${source.length}:${source.slice(0, 48)}:${source.slice(-24)}`;
    }
    return `url:${source}`;
  }
  if (source instanceof File) {
    return `file:${source.name}:${source.size}:${source.lastModified}`;
  }
  return `blob:${source.size}:${source.type}`;
}

async function readErrorDetail(response: Response): Promise<string> {
  let detail = response.statusText || '请求失败';
  try {
    const errJson = (await response.json()) as {
      detail?: string | { detail?: string };
      error?: string;
    };
    if (typeof errJson.detail === 'string' && errJson.detail) {
      detail = errJson.detail;
    } else if (errJson.detail && typeof errJson.detail === 'object' && errJson.detail.detail) {
      detail = errJson.detail.detail;
    } else if (errJson.error) {
      detail = errJson.error;
    }
  } catch {
    const text = await response.text().catch(() => '');
    if (text) detail = text.slice(0, 200);
  }
  return detail;
}

async function postFormJson<T>(
  endpoint: string,
  formData: FormData,
  cacheKey?: string,
  timeoutMs = 75_000
): Promise<T> {
  const fullKey = cacheKey ? `${endpoint}::${cacheKey}` : null;
  if (fullKey && responseCache.has(fullKey)) {
    return responseCache.get(fullKey) as T;
  }
  if (fullKey && inflightRequests.has(fullKey)) {
    return inflightRequests.get(fullKey) as Promise<T>;
  }

  const run = (async (): Promise<T> => {
    const response = await fetchWithTimeout(
      endpoint,
      {
        method: 'POST',
        body: formData,
      },
      timeoutMs
    );
    if (!response.ok) {
      const detail = await readErrorDetail(response);
      throw new AiClientError(endpoint, response.status, `${endpoint} 失败 (${response.status}): ${detail}`);
    }
    const data = (await response.json()) as T;
    if (fullKey) {
      responseCache.set(fullKey, data);
    }
    return data;
  })();

  if (fullKey) {
    inflightRequests.set(fullKey, run);
  }
  try {
    return await run;
  } finally {
    if (fullKey) {
      inflightRequests.delete(fullKey);
    }
  }
}

export const aiClient = {
  /**
   * 1. GET /api/health — Backend status, loaded models & cache metrics
   */
  async checkHealth(): Promise<HealthResponse> {
    const res = await fetchWithTimeout(API_ENDPOINTS.HEALTH, { method: 'GET' }, 10_000);
    if (!res.ok) {
      throw new AiClientError(
        API_ENDPOINTS.HEALTH,
        res.status,
        `后端健康检查失败 (${res.status})`
      );
    }
    return (await res.json()) as HealthResponse;
  },

  /**
   * 2. POST /api/analyze/portrait/jobs + GET /api/jobs/{jobId} — Cloudflare-safe async
   * portrait analysis with live stage progress and recoverable failure handling.
   */
  async analyzePortrait(
    image: ImageSourceInput,
    cacheKeyHint?: string,
    options?: AnalyzePortraitOptions
  ): Promise<PortraitAnalyzeResponse> {
    const key = cacheKeyHint || (await computeQuickKey(image));
    const fullKey = `${API_ENDPOINTS.ANALYZE_PORTRAIT}::${key}`;
    if (!options?.force && responseCache.has(fullKey)) {
      return responseCache.get(fullKey) as PortraitAnalyzeResponse;
    }
    if (!options?.force && inflightRequests.has(fullKey)) {
      return inflightRequests.get(fullKey) as Promise<PortraitAnalyzeResponse>;
    }

    const run = (async (): Promise<PortraitAnalyzeResponse> => {
      const { blob, filename } = await resolveToBlob(image, 'portrait.jpg');
      const fd = new FormData();
      fd.append('image', blob, filename);

      options?.onProgress?.({
        stage: 'uploading',
        stageLabel: '上传原图并提交 AI 任务…',
        progress: 5,
        elapsedMs: 0,
      });

      const submitRes = await fetchWithTimeout(
        API_ENDPOINTS.ANALYZE_PORTRAIT_JOBS,
        { method: 'POST', body: fd },
        30_000
      );

      // Graceful fallback to legacy sync route only if server doesn't expose /jobs
      if (submitRes.status === 404) {
        const fdSync = new FormData();
        fdSync.append('image', blob, filename);
        const syncRes = await postFormJson<PortraitAnalyzeResponse>(
          API_ENDPOINTS.ANALYZE_PORTRAIT,
          fdSync,
          undefined,
          90_000
        );
        responseCache.set(fullKey, syncRes);
        return syncRes;
      }

      if (!submitRes.ok) {
        const detail = await readErrorDetail(submitRes);
        if (submitRes.status === 401) {
          throw new AiClientError(
            API_ENDPOINTS.ANALYZE_PORTRAIT_JOBS,
            401,
            `身份验证未通过或已过期 (401)，请刷新页面重新登录: ${detail}`
          );
        }
        if (submitRes.status === 413) {
          throw new AiClientError(
            API_ENDPOINTS.ANALYZE_PORTRAIT_JOBS,
            413,
            `上传图片超出服务端大小上限 (413): ${detail}`
          );
        }
        if (submitRes.status === 429 || submitRes.status === 503) {
          throw new AiClientError(
            API_ENDPOINTS.ANALYZE_PORTRAIT_JOBS,
            submitRes.status,
            `AI 队列繁忙 (${submitRes.status})，请稍候点击重试: ${detail}`
          );
        }
        throw new AiClientError(
          API_ENDPOINTS.ANALYZE_PORTRAIT_JOBS,
          submitRes.status,
          `AI 分析任务提交失败 (${submitRes.status}): ${detail}`
        );
      }

      let job = (await submitRes.json()) as PortraitJobResponse;
      options?.onProgress?.({
        stage: job.stage,
        stageLabel: job.stageLabel,
        progress: job.progress,
        elapsedMs: job.elapsedMs,
      });

      const pollIntervalMs = options?.pollIntervalMs ?? 700;
      const maxWaitMs = options?.maxWaitMs ?? 240_000;
      const started = Date.now();
      let consecutiveErrors = 0;

      while (job.status === 'queued' || job.status === 'running') {
        if (Date.now() - started > maxWaitMs) {
          throw new AiClientError(
            `${API_ENDPOINTS.JOBS}/${job.jobId}`,
            504,
            'CPU 推理耗时超出上限，请点击重试继续恢复'
          );
        }
        await sleepMs(pollIntervalMs);
        try {
          const pollRes = await fetchWithTimeout(
            `${API_ENDPOINTS.JOBS}/${encodeURIComponent(job.jobId)}`,
            { method: 'GET' },
            15_000
          );
          if (!pollRes.ok) {
            if ((pollRes.status === 429 || pollRes.status >= 500) && consecutiveErrors < 4) {
              consecutiveErrors++;
              continue;
            }
            const detail = await readErrorDetail(pollRes);
            throw new AiClientError(
              `${API_ENDPOINTS.JOBS}/${job.jobId}`,
              pollRes.status,
              pollRes.status === 401
                ? `身份验证已过期 (401)，请刷新页面重新登录: ${detail}`
                : `查询 AI 进度失败 (${pollRes.status}): ${detail}`
            );
          }
          consecutiveErrors = 0;
          job = (await pollRes.json()) as PortraitJobResponse;
          options?.onProgress?.({
            stage: job.stage,
            stageLabel: job.stageLabel,
            progress: job.progress,
            elapsedMs: job.elapsedMs,
          });
        } catch (err) {
          const isTerminal =
            err instanceof AiClientError &&
            (err.status === 401 || err.status === 403 || err.status === 404);
          if (consecutiveErrors < 4 && !isTerminal) {
            consecutiveErrors++;
            continue;
          }
          throw err;
        }
      }

      if (job.status === 'failed' || !job.result) {
        throw new AiClientError(
          `${API_ENDPOINTS.JOBS}/${job.jobId}`,
          500,
          job.error || 'AI 神经推理失败，请重试'
        );
      }

      responseCache.set(fullKey, job.result);
      return job.result;
    })();

    inflightRequests.set(fullKey, run);
    try {
      return await run;
    } finally {
      inflightRequests.delete(fullKey);
    }
  },

  /**
   * 3. POST /api/matting — Hair-strand portrait alpha matte & color-decontaminated foreground.
   */
  async runMatting(
    image: ImageSourceInput,
    cacheKeyHint?: string
  ): Promise<MattingResponse> {
    const key = cacheKeyHint || (await computeQuickKey(image));
    const { blob, filename } = await resolveToBlob(image, 'portrait.jpg');
    const fd = new FormData();
    fd.append('image', blob, filename);
    return postFormJson<MattingResponse>(API_ENDPOINTS.MATTING, fd, key);
  },

  /**
   * 4. POST /api/inpaint — Seamless object/passerby removal with user-painted mask.
   */
  async runInpaint(
    image: ImageSourceInput,
    mask: ImageSourceInput
  ): Promise<InpaintResponse> {
    const [imgRes, maskRes] = await Promise.all([
      resolveToBlob(image, 'source.jpg'),
      resolveToBlob(mask, 'mask.png'),
    ]);
    const fd = new FormData();
    fd.append('image', imgRes.blob, imgRes.filename);
    fd.append('mask', maskRes.blob, maskRes.filename);
    // Inpaint masks change dynamically so we don't permanently cache by image only
    return postFormJson<InpaintResponse>(API_ENDPOINTS.INPAINT, fd);
  },

  /**
   * 5. POST /api/clothing-dewrinkle — Three-band garment smoothing preserving print texture.
   */
  async runClothingDewrinkle(
    image: ImageSourceInput,
    clothesMask?: ImageSourceInput | null,
    cacheKeyHint?: string
  ): Promise<DeltaResponse> {
    const key = cacheKeyHint || (await computeQuickKey(image));
    const { blob, filename } = await resolveToBlob(image, 'source.jpg');
    const fd = new FormData();
    fd.append('image', blob, filename);
    if (clothesMask) {
      const maskRes = await resolveToBlob(clothesMask, 'clothes_mask.png');
      fd.append('clothes_mask', maskRes.blob, maskRes.filename);
    }
    return postFormJson<DeltaResponse>(API_ENDPOINTS.CLOTHING_DEWRINKLE, fd, key);
  },

  /**
   * 6. POST /api/pure-bg-clean — Remove footprints, dust, creases from studio backdrop.
   */
  async runPureBgClean(
    image: ImageSourceInput,
    personMask?: ImageSourceInput | null,
    cacheKeyHint?: string
  ): Promise<DeltaResponse> {
    const key = cacheKeyHint || (await computeQuickKey(image));
    const { blob, filename } = await resolveToBlob(image, 'source.jpg');
    const fd = new FormData();
    fd.append('image', blob, filename);
    if (personMask) {
      const maskRes = await resolveToBlob(personMask, 'person_mask.png');
      fd.append('person_mask', maskRes.blob, maskRes.filename);
    }
    return postFormJson<DeltaResponse>(API_ENDPOINTS.PURE_BG_CLEAN, fd, key);
  },

  /**
   * 7. POST /api/color-match — Reference-to-target CIELAB transfer baked as 1089x33 3D LUT.
   */
  async runColorMatch(
    targetImage: ImageSourceInput,
    referenceImage: ImageSourceInput,
    cacheKeyHint?: string
  ): Promise<ColorMatchResponse> {
    const key =
      cacheKeyHint ||
      `${await computeQuickKey(targetImage)}::${await computeQuickKey(referenceImage)}`;
    const [targetRes, refRes] = await Promise.all([
      resolveToBlob(targetImage, 'target.jpg'),
      resolveToBlob(referenceImage, 'reference.jpg'),
    ]);
    const fd = new FormData();
    fd.append('target', targetRes.blob, targetRes.filename);
    fd.append('reference', refRes.blob, refRes.filename);
    return postFormJson<ColorMatchResponse>(API_ENDPOINTS.COLOR_MATCH, fd, key);
  },

  /**
   * 8. POST /api/auto-color — Automatic white balance & dynamic range estimation.
   */
  async runAutoColor(
    image: ImageSourceInput,
    cacheKeyHint?: string
  ): Promise<AutoColorResponse> {
    const key = cacheKeyHint || (await computeQuickKey(image));
    const { blob, filename } = await resolveToBlob(image, 'source.jpg');
    const fd = new FormData();
    fd.append('image', blob, filename);
    return postFormJson<AutoColorResponse>(API_ENDPOINTS.AUTO_COLOR, fd, key);
  },

  /**
   * 9. POST /api/enhance — Edge-preserving AI denoise & clarity enhancement plate.
   */
  async runEnhance(
    image: ImageSourceInput,
    cacheKeyHint?: string
  ): Promise<DeltaResponse> {
    const key = cacheKeyHint || (await computeQuickKey(image));
    const { blob, filename } = await resolveToBlob(image, 'source.jpg');
    const fd = new FormData();
    fd.append('image', blob, filename);
    return postFormJson<DeltaResponse>(API_ENDPOINTS.ENHANCE, fd, key);
  },

  /**
   * 10. POST /api/decode-raw — Decode camera RAW (.dng/.cr2/.cr3/.nef/.arw/.raf) to 2048px proxy JPG + EXIF.
   */
  async decodeRaw(file: File | Blob, filename?: string): Promise<RawDecodeResponse> {
    const fd = new FormData();
    const name = filename || (file instanceof File ? file.name : 'photo.dng');
    fd.append('image', file, name);
    return postFormJson<RawDecodeResponse>(API_ENDPOINTS.DECODE_RAW, fd);
  },

  /**
   * 11. POST /api/export/batch-zip — Server-side batch ZIP packaging (optional fallback alongside JSZip).
   */
  async exportBatchZip(
    files: Array<{ name: string; blob: Blob }>
  ): Promise<Blob> {
    const fd = new FormData();
    for (const item of files) {
      fd.append('files', item.blob, item.name);
    }
    const res = await fetch(API_ENDPOINTS.EXPORT_BATCH_ZIP, {
      method: 'POST',
      body: fd,
    });
    if (!res.ok) {
      throw new AiClientError(
        API_ENDPOINTS.EXPORT_BATCH_ZIP,
        res.status,
        `批量打包导出失败 (${res.status})`
      );
    }
    return res.blob();
  },

  clearCache(): void {
    responseCache.clear();
    blobCache.clear();
  },
};

export { AiClientError };
