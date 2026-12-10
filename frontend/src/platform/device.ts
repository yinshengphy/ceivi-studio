/**
 * Device capability helpers: device class, GPU texture limits, proxy & export sizing.
 */

export type DeviceClass = 'phone' | 'tablet' | 'desktop';

export interface DeviceEnv {
  screenWidth: number;
  screenHeight: number;
  coarsePointer: boolean;
}

export const PROXY_LONG_EDGE: Record<DeviceClass, number> = {
  phone: 2048,
  tablet: 3072,
  desktop: 4096,
};

/** Analysis uploads are downscaled to this long edge (backend works at 1024 anyway). */
export const ANALYSIS_LONG_EDGE = 1024;
/** Thumbnails: short edge 256px (long edge capped at 512px). */
export const THUMB_SHORT_EDGE = 256;
export const THUMB_MAX_LONG_EDGE = 512;

export function readDeviceEnv(): DeviceEnv {
  if (typeof window === 'undefined') {
    return { screenWidth: 1920, screenHeight: 1080, coarsePointer: false };
  }
  const coarse =
    typeof window.matchMedia === 'function' ? window.matchMedia('(pointer: coarse)').matches : false;
  return {
    screenWidth: window.screen?.width || window.innerWidth || 1920,
    screenHeight: window.screen?.height || window.innerHeight || 1080,
    coarsePointer: coarse,
  };
}

export function detectDeviceClass(env: DeviceEnv = readDeviceEnv()): DeviceClass {
  const shortEdge = Math.min(env.screenWidth, env.screenHeight);
  if (env.coarsePointer) {
    if (shortEdge < 600) return 'phone';
    if (shortEdge < 1100) return 'tablet';
  }
  return shortEdge < 600 ? 'phone' : 'desktop';
}

/** Proxy long edge for the device, capped by the GPU's MAX_TEXTURE_SIZE. */
export function computeProxyLongEdge(deviceClass: DeviceClass, maxTextureSize: number): number {
  const cap = maxTextureSize > 0 ? maxTextureSize : 4096;
  return Math.max(256, Math.min(PROXY_LONG_EDGE[deviceClass], cap));
}

/** Fit (w, h) into a long edge without upscaling. */
export function fitLongEdge(w: number, h: number, longEdge: number): { width: number; height: number; scale: number } {
  const long = Math.max(w, h, 1);
  const scale = Math.min(1, longEdge / long);
  return {
    width: Math.max(1, Math.round(w * scale)),
    height: Math.max(1, Math.round(h * scale)),
    scale,
  };
}

/** Thumbnail size: short edge 256 (never upscaled), long edge capped. */
export function thumbSize(w: number, h: number): { width: number; height: number } {
  const short = Math.max(1, Math.min(w, h));
  let scale = Math.min(1, THUMB_SHORT_EDGE / short);
  scale = Math.min(scale, THUMB_MAX_LONG_EDGE / Math.max(w, h, 1));
  return { width: Math.max(1, Math.round(w * scale)), height: Math.max(1, Math.round(h * scale)) };
}

export const MAX_PHONE_EXPORT_PIXELS = 16_777_216;
export const MAX_TABLET_EXPORT_PIXELS = 33_554_432;
export const MAX_DESKTOP_EXPORT_PIXELS = 67_108_864;

export interface ExportLimits {
  /** Max long edge of the working texture (GPU limit). */
  maxEdge: number;
  /** Max working & output canvas pixels (device-tier safe memory cap). */
  maxPixels: number;
}

export function getExportLimits(deviceClass: DeviceClass, maxTextureSize: number): ExportLimits {
  const tex = maxTextureSize > 0 ? maxTextureSize : 4096;
  if (deviceClass === 'phone') {
    return {
      maxEdge: Math.min(tex, 8192),
      maxPixels: MAX_PHONE_EXPORT_PIXELS,
    };
  }
  if (deviceClass === 'tablet') {
    return {
      maxEdge: Math.min(tex, 8192),
      maxPixels: MAX_TABLET_EXPORT_PIXELS,
    };
  }
  return {
    maxEdge: Math.min(tex, 16384),
    maxPixels: MAX_DESKTOP_EXPORT_PIXELS,
  };
}

/**
 * Scale applied to the original image for export so the working texture respects the
 * GPU/memory limits and (optionally) a requested output long edge.
 * `outputFraction` = output long edge / source long edge for scale 1 (crop / turns aware).
 */
export function computeExportScale(
  srcW: number,
  srcH: number,
  limits: ExportLimits,
  targetLongEdge: number,
  outputLongEdgeAtScale1: number
): { scale: number; capped: boolean } {
  let scale = 1;
  if (targetLongEdge > 0 && outputLongEdgeAtScale1 > targetLongEdge) {
    scale = targetLongEdge / outputLongEdgeAtScale1;
  }
  const requested = scale;
  scale = Math.min(scale, limits.maxEdge / Math.max(srcW, srcH, 1));
  scale = Math.min(scale, Math.sqrt(limits.maxPixels / Math.max(1, srcW * srcH)));
  scale = Math.max(0.01, Math.min(1, scale));
  return { scale, capped: scale < requested - 1e-6 };
}

let cachedMaxTextureSize: number | null = null;

/** Probe MAX_TEXTURE_SIZE once with a throwaway WebGL2 context. */
export function getMaxTextureSize(): number {
  if (cachedMaxTextureSize !== null) return cachedMaxTextureSize;
  let size = 4096;
  try {
    if (typeof document !== 'undefined') {
      const c = document.createElement('canvas');
      const gl = c.getContext('webgl2') as WebGL2RenderingContext | null;
      if (gl) {
        size = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 4096;
        gl.getExtension('WEBGL_lose_context')?.loseContext();
      }
    }
  } catch {
    size = 4096;
  }
  cachedMaxTextureSize = size;
  return size;
}

export function hasWebGL2(): boolean {
  try {
    const c = document.createElement('canvas');
    const gl = c.getContext('webgl2');
    if (gl) {
      (gl as WebGL2RenderingContext).getExtension('WEBGL_lose_context')?.loseContext();
      return true;
    }
  } catch {
    /* ignore */
  }
  return false;
}
