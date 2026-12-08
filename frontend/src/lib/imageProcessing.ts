import { getAuthHeaders } from '../api/accountClient';
import { fitLongEdge, thumbSize } from '../platform/device';

/**
 * Client-side image decoding / resizing helpers (proxy, thumbnails, upload downscale).
 */

export class ImageDecodeError extends Error {
  constructor(message = '无法解码该图片格式') {
    super(message);
    this.name = 'ImageDecodeError';
  }
}

export type DecodedImage = ImageBitmap | HTMLImageElement;

export function decodedSize(img: DecodedImage): { width: number; height: number } {
  if ('naturalWidth' in img) return { width: img.naturalWidth || img.width, height: img.naturalHeight || img.height };
  return { width: img.width, height: img.height };
}

function loadImageElement(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new ImageDecodeError());
    img.src = url;
  });
}

/** Decode a blob honoring EXIF orientation. Throws ImageDecodeError (e.g. HEIC on Chrome). */
export async function decodeImage(blob: Blob): Promise<DecodedImage> {
  if (typeof createImageBitmap === 'function') {
    try {
      return await createImageBitmap(blob, { imageOrientation: 'from-image' });
    } catch {
      /* fall back to <img> (Safari HEIC etc.) */
    }
  }
  const url = URL.createObjectURL(blob);
  try {
    const img = await loadImageElement(url);
    if (!img.naturalWidth || !img.naturalHeight) throw new ImageDecodeError();
    return img;
  } finally {
    // Keep URL alive until decode finished; HTMLImageElement keeps the decoded data.
    URL.revokeObjectURL(url);
  }
}

export function releaseDecoded(img: DecodedImage): void {
  if ('close' in img && typeof img.close === 'function') img.close();
}

export function canvasToBlob(canvas: HTMLCanvasElement, type = 'image/jpeg', quality = 0.92): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error('图片编码失败'))),
      type,
      type === 'image/png' ? undefined : quality
    );
  });
}

export function createCanvas(width: number, height: number): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(width));
  c.height = Math.max(1, Math.round(height));
  return c;
}

export function drawResized(src: CanvasImageSource, width: number, height: number): HTMLCanvasElement {
  const c = createCanvas(width, height);
  const ctx = c.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D 不可用');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, 0, 0, c.width, c.height);
  return c;
}

export interface ResizedBlob {
  blob: Blob;
  width: number;
  height: number;
}

export async function resizeToBlob(
  src: DecodedImage | HTMLCanvasElement,
  longEdge: number,
  type = 'image/jpeg',
  quality = 0.92
): Promise<ResizedBlob> {
  const size = 'naturalWidth' in src || 'close' in src ? decodedSize(src as DecodedImage) : { width: src.width, height: src.height };
  const fit = fitLongEdge(size.width, size.height, longEdge);
  const canvas = drawResized(src, fit.width, fit.height);
  const blob = await canvasToBlob(canvas, type, quality);
  canvas.width = canvas.height = 0;
  return { blob, width: fit.width, height: fit.height };
}

export interface ImportedImage {
  original: Blob;
  mimeType: string;
  width: number;
  height: number;
  proxy: ResizedBlob;
  thumb: ResizedBlob;
}

const BROWSER_NATIVE_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);

/**
 * Import pipeline: decode once, generate the editing proxy (device long edge) and the
 * 256px thumbnail. Full originals are never used as thumbnails.
 */
export async function importImage(blob: Blob, proxyLongEdge: number): Promise<ImportedImage> {
  const decoded = await decodeImage(blob);
  try {
    const { width, height } = decodedSize(decoded);
    if (width < 8 || height < 8) throw new ImageDecodeError('图片尺寸过小');
    const native = BROWSER_NATIVE_TYPES.has(blob.type);
    let proxy: ResizedBlob;
    if (native && Math.max(width, height) <= proxyLongEdge && blob.type !== 'image/png') {
      // Small JPEG/WebP: reuse the original bytes as proxy (no generation loss).
      proxy = { blob, width, height };
    } else {
      proxy = await resizeToBlob(decoded, proxyLongEdge, 'image/jpeg', 0.92);
    }
    const t = thumbSize(width, height);
    const thumbCanvas = drawResized(decoded, t.width, t.height);
    const thumb: ResizedBlob = {
      blob: await canvasToBlob(thumbCanvas, 'image/jpeg', 0.85),
      width: t.width,
      height: t.height,
    };
    // Keep the original for full-resolution export. Non-native formats (HEIC decoded by
    // Safari) are re-encoded so every engine can decode them later.
    const original = native ? blob : (await resizeToBlob(decoded, Math.max(width, height), 'image/jpeg', 0.95)).blob;
    return { original, mimeType: native ? blob.type : 'image/jpeg', width, height, proxy, thumb };
  } finally {
    releaseDecoded(decoded);
  }
}

/** Downscale any blob for analysis uploads (JPEG, long edge `maxEdge`). */
export async function downscaleBlob(blob: Blob, maxEdge: number, quality = 0.9): Promise<Blob> {
  const decoded = await decodeImage(blob);
  try {
    const { width, height } = decodedSize(decoded);
    if (Math.max(width, height) <= maxEdge && blob.type === 'image/jpeg') return blob;
    return (await resizeToBlob(decoded, maxEdge, 'image/jpeg', quality)).blob;
  } finally {
    releaseDecoded(decoded);
  }
}

export function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result));
    r.onerror = () => reject(r.error ?? new Error('读取失败'));
    r.readAsDataURL(blob);
  });
}

export async function urlToBlob(url: string): Promise<Blob> {
  const isLocal = url.startsWith('data:') || url.startsWith('blob:');
  const res = await fetch(
    url,
    isLocal ? undefined : { credentials: 'include', headers: getAuthHeaders() }
  );
  if (!res.ok) throw new Error(`下载失败（${res.status}）`);
  return res.blob();
}

/** Read RGBA pixels of a small blob (thumbnail) for statistics. */
export async function blobToImageData(blob: Blob): Promise<ImageData> {
  const decoded = await decodeImage(blob);
  try {
    const { width, height } = decodedSize(decoded);
    const c = createCanvas(width, height);
    const ctx = c.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Canvas 2D 不可用');
    ctx.drawImage(decoded, 0, 0);
    return ctx.getImageData(0, 0, c.width, c.height);
  } finally {
    releaseDecoded(decoded);
  }
}
