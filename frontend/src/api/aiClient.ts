import {
  API_ENDPOINTS,
  type AutoColorResponse,
  type ClarityEnhanceResponse,
  type HealthResponse,
  type InpaintResponse,
  type MattingResponse,
  type PhotoAiAssets,
  type PortraitAnalyzeResponse,
  type PortraitJobResponse,
  type RecommendPresetsResponse,
} from '../types/recipe';
import { apiUrl, resolveAssetUrl } from './config';
import { getAuthHeaders } from './accountClient';

export class AiClientError extends Error {
  status: number;
  endpoint: string;
  constructor(endpoint: string, status: number, message: string) {
    super(message);
    this.name = 'AiClientError';
    this.status = status;
    this.endpoint = endpoint;
  }
}

export interface AnalyzeProgressInfo {
  stage: string;
  stageLabel: string;
  progress: number;
  elapsedMs: number;
}

export interface AnalyzeOptions {
  onProgress?: (info: AnalyzeProgressInfo) => void;
  signal?: AbortSignal;
  pollIntervalMs?: number;
  maxWaitMs?: number;
}

export type AnalyzeResult = PortraitAnalyzeResponse;

function isAbort(err: unknown): boolean {
  return err instanceof DOMException && err.name === 'AbortError';
}

async function fetchWithTimeout(
  path: string,
  init: RequestInit,
  timeoutMs: number,
  outer?: AbortSignal
): Promise<Response> {
  const controller = new AbortController();
  const timer = globalThis.setTimeout(() => controller.abort(), timeoutMs);
  const onOuterAbort = () => controller.abort();
  if (outer) {
    if (outer.aborted) controller.abort();
    else outer.addEventListener('abort', onOuterAbort, { once: true });
  }
  try {
    const headers = new Headers(init.headers);
    for (const [k, v] of Object.entries(getAuthHeaders())) {
      if (!headers.has(k)) headers.set(k, v);
    }
    return await fetch(apiUrl(path), {
      ...init,
      headers,
      credentials: 'include',
      signal: controller.signal,
    });
  } catch (err) {
    if (outer?.aborted) throw new DOMException('Aborted', 'AbortError');
    if (isAbort(err)) {
      throw new AiClientError(path, 408, `请求超时（${Math.round(timeoutMs / 1000)} 秒）`);
    }
    throw new AiClientError(path, 0, '无法连接服务器，请检查网络或在设置中修改服务器地址');
  } finally {
    globalThis.clearTimeout(timer);
    outer?.removeEventListener('abort', onOuterAbort);
  }
}

const INTERNAL_MODEL_LEAK_RE =
  /onnx|cuda|bfc|real-esrgan|gpen|parse-pro|retouchnet|sculptflow|facesculpt|bodysculpt|clutterseg|erasediff|objectclear|yolo|sam\s*2|colornet|modnet|bisenet|mediapipe|ceivi-|strict_model|model_unavailable|模型权重|神经视觉/i;

function sanitizeUserError(raw: string, fallback = '当前 AI 处理暂不可用，请稍后重试'): string {
  const trimmed = raw.trim();
  if (!trimmed) return fallback;
  if (INTERNAL_MODEL_LEAK_RE.test(trimmed)) return fallback;
  return trimmed;
}

async function readErrorDetail(response: Response): Promise<string> {
  let detail = response.statusText || '请求失败';
  try {
    const text = await response.text();
    try {
      const json = JSON.parse(text) as { detail?: unknown; error?: unknown; code?: unknown };
      if (json.code === 'model_unavailable') {
        return '当前 AI 服务暂不可用，请稍后重试';
      }
      if (typeof json.detail === 'string') detail = json.detail;
      else if (typeof json.error === 'string') detail = json.error;
    } catch {
      if (text) detail = text.slice(0, 160);
    }
  } catch {
    /* ignore */
  }
  return sanitizeUserError(detail, '当前 AI 服务暂不可用，请稍后重试');
}

async function postForm<T>(path: string, fd: FormData, timeoutMs: number, signal?: AbortSignal): Promise<T> {
  const res = await fetchWithTimeout(path, { method: 'POST', body: fd }, timeoutMs, signal);
  if (!res.ok) {
    const detail = await readErrorDetail(res);
    throw new AiClientError(path, res.status, `服务暂不可用（${res.status}）：${detail}`);
  }
  return (await res.json()) as T;
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const t = globalThis.setTimeout(resolve, ms);
    signal?.addEventListener(
      'abort',
      () => {
        globalThis.clearTimeout(t);
        reject(new DOMException('Aborted', 'AbortError'));
      },
      { once: true }
    );
  });
}

export const aiClient = {
  async checkHealth(signal?: AbortSignal): Promise<HealthResponse> {
    const res = await fetchWithTimeout(API_ENDPOINTS.HEALTH, { method: 'GET' }, 8_000, signal);
    if (!res.ok) throw new AiClientError(API_ENDPOINTS.HEALTH, res.status, `服务器状态异常（${res.status}）`);
    return (await res.json()) as HealthResponse;
  },

  /** Async job flow (`/jobs` + polling) with fallback to the sync route on 404. */
  async analyzePortrait(image: Blob, opts: AnalyzeOptions = {}): Promise<AnalyzeResult> {
    const makeForm = () => {
      const fd = new FormData();
      fd.append('image', image, 'portrait.jpg');
      return fd;
    };
    opts.onProgress?.({ stage: 'uploading', stageLabel: '正在上传照片…', progress: 0, elapsedMs: 0 });

    const submit = await fetchWithTimeout(
      API_ENDPOINTS.ANALYZE_PORTRAIT_JOBS,
      { method: 'POST', body: makeForm() },
      30_000,
      opts.signal
    );
    if (submit.status === 404) {
      return postForm<AnalyzeResult>(API_ENDPOINTS.ANALYZE_PORTRAIT, makeForm(), 120_000, opts.signal);
    }
    if (!submit.ok) {
      const detail = await readErrorDetail(submit);
      throw new AiClientError(API_ENDPOINTS.ANALYZE_PORTRAIT_JOBS, submit.status, `人像分析提交失败（${submit.status}）：${detail}`);
    }
    let job = (await submit.json()) as PortraitJobResponse;
    const started = Date.now();
    const poll = opts.pollIntervalMs ?? 350;
    const maxWait = opts.maxWaitMs ?? 240_000;
    let errors = 0;
    while (job.status === 'queued' || job.status === 'running') {
      opts.onProgress?.({
        stage: job.stage,
        stageLabel: job.stageLabel,
        progress: job.progress,
        elapsedMs: job.elapsedMs,
      });
      if (Date.now() - started > maxWait) {
        throw new AiClientError(API_ENDPOINTS.JOBS, 504, '人像分析超时，请重试');
      }
      await sleep(poll, opts.signal);
      try {
        const res = await fetchWithTimeout(
          `${API_ENDPOINTS.JOBS}/${encodeURIComponent(job.jobId)}`,
          { method: 'GET' },
          15_000,
          opts.signal
        );
        if (!res.ok) {
          if ((res.status === 429 || res.status >= 500) && errors < 4) {
            errors++;
            continue;
          }
          throw new AiClientError(API_ENDPOINTS.JOBS, res.status, `查询分析进度失败（${res.status}）`);
        }
        errors = 0;
        job = (await res.json()) as PortraitJobResponse;
      } catch (err) {
        if (isAbort(err)) throw err;
        if (err instanceof AiClientError && [401, 403, 404].includes(err.status)) throw err;
        if (errors++ >= 4) throw err;
      }
    }
    if (job.status === 'failed' || !job.result) {
      throw new AiClientError(
        API_ENDPOINTS.JOBS,
        500,
        sanitizeUserError(job.error || '', '人像分析失败，请重试')
      );
    }
    return job.result as AnalyzeResult;
  },

  async runMatting(image: Blob, signal?: AbortSignal, taskId?: string): Promise<MattingResponse> {
    const fd = new FormData();
    fd.append('image', image, 'portrait.jpg');
    if (taskId) fd.append('task_id', taskId);
    const res = await postForm<MattingResponse>(API_ENDPOINTS.MATTING, fd, 120_000, signal);
    return {
      ...res,
      alphaMatteUrl: resolveAssetUrl(res.alphaMatteUrl) ?? '',
      decontaminatedFgUrl: resolveAssetUrl(res.decontaminatedFgUrl) ?? '',
    };
  },

  async runInpaint(
    image: Blob | null,
    mask: Blob,
    signal?: AbortSignal,
    taskId?: string,
    sourceAiFile?: string,
    protectMask?: Blob | null
  ): Promise<InpaintResponse> {
    const fd = new FormData();
    if (image !== null) {
      fd.append('image', image, 'source.jpg');
    }
    fd.append('mask', mask, 'mask.png');
    if (protectMask) fd.append('protect_mask', protectMask, 'protect_mask.png');
    if (taskId) fd.append('task_id', taskId);
    if (sourceAiFile) fd.append('source_ai_file', sourceAiFile);
    const res = await postForm<InpaintResponse>(API_ENDPOINTS.INPAINT, fd, 120_000, signal);
    return {
      ...res,
      resultUrl: resolveAssetUrl(res.resultUrl) ?? '',
      effectiveMaskUrl: res.effectiveMaskUrl
        ? (resolveAssetUrl(res.effectiveMaskUrl) ?? res.effectiveMaskUrl)
        : undefined,
    };
  },

  async detectEraseClutter(
    image: Blob,
    opts: { conf?: number; signal?: AbortSignal } = {}
  ): Promise<import('../types/recipe').EraseDetectResponse> {
    const fd = new FormData();
    fd.append('image', image, 'source.jpg');
    if (typeof opts.conf === 'number') {
      fd.append('conf', String(opts.conf));
    }
    return postForm<import('../types/recipe').EraseDetectResponse>(
      API_ENDPOINTS.ERASE_DETECT,
      fd,
      45_000,
      opts.signal
    );
  },

  async runAutoColor(image: Blob, signal?: AbortSignal, style?: number): Promise<AutoColorResponse> {
    const fd = new FormData();
    fd.append('image', image, 'source.jpg');
    if (style !== undefined && Number.isInteger(style) && style >= 0 && style <= 4) {
      fd.append('style', String(style));
    }
    return postForm<AutoColorResponse>(API_ENDPOINTS.AUTO_COLOR, fd, 60_000, signal);
  },

  async recommendPresets(image: Blob, signal?: AbortSignal): Promise<RecommendPresetsResponse> {
    const fd = new FormData();
    fd.append('image', image, 'source.jpg');
    return postForm<RecommendPresetsResponse>(API_ENDPOINTS.RECOMMEND_PRESETS, fd, 45_000, signal);
  },

  async enhanceClarity(
    image: Blob,
    opts: { mode?: 'auto' | 'force'; faceBlend?: number; taskId?: string; signal?: AbortSignal } = {}
  ): Promise<ClarityEnhanceResponse> {
    const fd = new FormData();
    fd.append('image', image, 'source.jpg');
    fd.append('mode', opts.mode ?? 'auto');
    if (typeof opts.faceBlend === 'number') {
      fd.append('face_blend', String(Math.max(0, Math.min(1, opts.faceBlend))));
    }
    if (opts.taskId) {
      fd.append('task_id', opts.taskId);
    }
    const res = await postForm<ClarityEnhanceResponse>(
      API_ENDPOINTS.ENHANCE_CLARITY,
      fd,
      120_000,
      opts.signal
    );
    return {
      ...res,
      resultUrl: res.resultUrl ? (resolveAssetUrl(res.resultUrl) ?? res.resultUrl) : null,
    };
  },

  async initFreeTrialSession(signal?: AbortSignal): Promise<{
    enabled: boolean;
    guestId: string;
    ipTag: string;
    dailyLimit: number;
    unlimited: boolean;
    remaining: number | null;
    maxUploadMb: number;
    ratePerMinute: number;
  }> {
    const res = await fetchWithTimeout(API_ENDPOINTS.FREE_SESSION, { method: 'POST' }, 10_000, signal);
    if (!res.ok) {
      const detail = await readErrorDetail(res);
      throw new AiClientError(API_ENDPOINTS.FREE_SESSION, res.status, detail);
    }
    return (await res.json()) as {
      enabled: boolean;
      guestId: string;
      ipTag: string;
      dailyLimit: number;
      unlimited: boolean;
      remaining: number | null;
      maxUploadMb: number;
      ratePerMinute: number;
    };
  },
};

/** Convert an analysis payload into engine AI assets with absolute asset URLs. */
export function analysisToAssets(res: AnalyzeResult): Partial<PhotoAiAssets> {
  const masks: Record<string, string> = {};
  for (const [k, v] of Object.entries(res.masks || {})) {
    const u = resolveAssetUrl(v);
    if (u) masks[k] = u;
  }
  const sculptFlow = res.sculptFlow
    ? {
        ...res.sculptFlow,
        bgRevealMaskUrl: res.sculptFlow.bgRevealMaskUrl
          ? resolveAssetUrl(res.sculptFlow.bgRevealMaskUrl)
          : null,
      }
    : null;
  return {
    photoHash: res.photoHash,
    faces: res.faces || [],
    pose: null,
    poses: [],
    masks,
    neutralGrayDelta: resolveAssetUrl(res.deltas?.neutralGrayDelta),
    blemishDelta: resolveAssetUrl(res.deltas?.blemishDelta),
    wrinkleDelta: resolveAssetUrl(res.deltas?.wrinkleDelta),
    cleanBgPlate: resolveAssetUrl(res.cleanBgPlate),
    sculptFlow,
    recommendedBeauty: res.recommendedBeauty ?? null,
    timingMs: res.timingMs,
  };
}

export { isAbort as isAbortError };
