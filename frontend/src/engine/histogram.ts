import type { HistogramData } from '../types/recipe';

const MAX_HIST_DIM = 256;

let cachedScratchCanvas: HTMLCanvasElement | null = null;
let cachedScratchCtx: CanvasRenderingContext2D | null = null;

function getScratchContext(w: number, h: number): CanvasRenderingContext2D | null {
  if (typeof document === 'undefined') return null;
  if (!cachedScratchCanvas) {
    cachedScratchCanvas = document.createElement('canvas');
    cachedScratchCtx = cachedScratchCanvas.getContext('2d', {
      willReadFrequently: true,
    });
  }
  if (cachedScratchCanvas.width !== w || cachedScratchCanvas.height !== h) {
    cachedScratchCanvas.width = w;
    cachedScratchCanvas.height = h;
  }
  return cachedScratchCtx;
}

export function createEmptyHistogram(): HistogramData {
  return {
    r: new Array<number>(256).fill(0),
    g: new Array<number>(256).fill(0),
    b: new Array<number>(256).fill(0),
    luma: new Array<number>(256).fill(0),
    clippedHighlights: false,
    clippedShadows: false,
  };
}

/**
 * Pure RGBA buffer histogram computation (256-bin R, G, B, Rec.709 Luma normalized to 0..1).
 * Ideal for both runtime canvas analysis and Node/Vitest unit testing.
 */
export function computeHistogramFromRgba(
  rgba: Uint8ClampedArray | Uint8Array
): HistogramData {
  const pixelCount = Math.floor(rgba.length / 4);
  if (pixelCount <= 0) return createEmptyHistogram();

  const rBins = new Uint32Array(256);
  const gBins = new Uint32Array(256);
  const bBins = new Uint32Array(256);
  const lBins = new Uint32Array(256);

  let hiClipCount = 0;
  let shClipCount = 0;
  let validPixels = 0;

  for (let i = 0; i < rgba.length; i += 4) {
    const a = rgba[i + 3];
    if (a < 16) continue;
    const r = rgba[i];
    const g = rgba[i + 1];
    const b = rgba[i + 2];
    const l = Math.min(255, Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b));

    rBins[r]++;
    gBins[g]++;
    bBins[b]++;
    lBins[l]++;
    validPixels++;

    if (r >= 254 && g >= 254 && b >= 254) hiClipCount++;
    if (r <= 1 && g <= 1 && b <= 1) shClipCount++;
  }

  if (validPixels === 0) return createEmptyHistogram();

  // Normalize to 0..1 using maximum interior bin count across channels (fallback to overall max)
  let maxInterior = 0;
  let maxOverall = 1;
  for (let i = 0; i < 256; i++) {
    const m = Math.max(rBins[i], gBins[i], bBins[i], lBins[i]);
    if (m > maxOverall) maxOverall = m;
    if (i >= 2 && i <= 253 && m > maxInterior) maxInterior = m;
  }
  const denom = maxInterior > 0 ? maxInterior : maxOverall;

  const r = new Array<number>(256);
  const g = new Array<number>(256);
  const b = new Array<number>(256);
  const luma = new Array<number>(256);

  for (let i = 0; i < 256; i++) {
    r[i] = Math.min(1, rBins[i] / denom);
    g[i] = Math.min(1, gBins[i] / denom);
    b[i] = Math.min(1, bBins[i] / denom);
    luma[i] = Math.min(1, lBins[i] / denom);
  }

  const clipThreshold = validPixels * 0.004; // 0.4% pixels clipped triggers warning indicator
  return {
    r,
    g,
    b,
    luma,
    clippedHighlights: hiClipCount >= clipThreshold,
    clippedShadows: shClipCount >= clipThreshold,
  };
}

/**
 * Downsample a WebGL2 or 2D canvas to <= 256x256 and compute live RGB + Luma histogram.
 */
export function computeHistogram(
  canvas: HTMLCanvasElement | OffscreenCanvas | null
): HistogramData {
  if (!canvas || canvas.width <= 0 || canvas.height <= 0) {
    return createEmptyHistogram();
  }

  const scale = Math.min(1, MAX_HIST_DIM / Math.max(canvas.width, canvas.height));
  const w = Math.max(1, Math.round(canvas.width * scale));
  const h = Math.max(1, Math.round(canvas.height * scale));

  const ctx = getScratchContext(w, h);
  if (!ctx) return createEmptyHistogram();

  try {
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(canvas as CanvasImageSource, 0, 0, w, h);
    const imgData = ctx.getImageData(0, 0, w, h);
    return computeHistogramFromRgba(imgData.data);
  } catch {
    return createEmptyHistogram();
  }
}
