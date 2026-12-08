import { outputSize } from '../lib/geometry';
import {
  computeExportScale,
  detectDeviceClass,
  getExportLimits,
  getMaxTextureSize,
  platform,
} from '../platform';
import type {
  EditRecipe,
  ExportFormat,
  ExportOptions,
  PhotoAiAssets,
  PhotoItem,
} from '../types/recipe';
import { CeiviEngine } from './CeiviEngine';

/** iOS / mobile Safari hard canvas backing-store area limit (~16.7 MP). */
export const MAX_SAFE_CANVAS_PIXELS = 16_777_216;
/** Maximum WebGL drawingBuffer tile edge used during tiled PASS5 export. */
export const EXPORT_TILE_MAX_EDGE = 2048;

export interface ExportPhotoMetadata {
  blob: Blob;
  filename: string;
  width: number;
  height: number;
  mimeType: string;
  /** True when output was downscaled to respect mobile canvas/GPU memory caps. */
  capped?: boolean;
}

const FORMAT_MIME: Record<ExportFormat, string> = {
  jpeg: 'image/jpeg',
  png: 'image/png',
  webp: 'image/webp',
};

const FORMAT_EXT: Record<ExportFormat, string> = {
  jpeg: 'jpg',
  png: 'png',
  webp: 'webp',
};

/**
 * Generate a clean commercial output filename for an exported photo.
 */
export function buildExportFilename(photoName: string, format: ExportFormat): string {
  const base = (photoName || 'ceivi_export')
    .replace(/\.[^/.]+$/, '')
    .replace(/[\\/:*?"<>|]+/g, '_')
    .trim();
  return `${base || 'ceivi_export'}_ceivi.${FORMAT_EXT[format] ?? 'jpg'}`;
}

/**
 * Compute final output dimensions (cropped, quarter-turn aware) bounded by:
 * 1) requested `targetLongEdge` (0 = full original),
 * 2) mobile safe 2D canvas area limit (~16.7MP), and
 * 3) maximum texture edge.
 */
export function computeSafeExportDimensions(
  natW: number,
  natH: number,
  recipe: EditRecipe,
  targetLongEdge: number,
  maxCanvasPixels = MAX_SAFE_CANVAS_PIXELS,
  maxEdge = 8192
): { width: number; height: number; capped: boolean } {
  const fullOut = outputSize(recipe.geometry, natW, natH, false);
  let scale = 1;
  if (targetLongEdge > 0 && Math.max(fullOut.w, fullOut.h) > targetLongEdge) {
    scale = targetLongEdge / Math.max(fullOut.w, fullOut.h);
  }
  const requestedScale = scale;
  scale = Math.min(scale, maxEdge / Math.max(fullOut.w, fullOut.h, 1));
  scale = Math.min(scale, Math.sqrt(maxCanvasPixels / Math.max(1, fullOut.w * fullOut.h)));
  scale = Math.max(0.01, Math.min(1, scale));
  return {
    width: Math.max(1, Math.round(fullOut.w * scale)),
    height: Math.max(1, Math.round(fullOut.h * scale)),
    capped: scale < requestedScale - 1e-6,
  };
}

function drawWatermark(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  options: ExportOptions
): void {
  const text = (options.watermarkText || '').trim();
  if (!options.watermarkEnabled || !text) return;

  const opacity = Math.max(0.05, Math.min(1, (options.watermarkOpacity ?? 45) / 100));
  const position = options.watermarkPosition ?? 'bottom-right';
  const shortEdge = Math.min(width, height);
  const fontSize = Math.max(14, Math.round(shortEdge * 0.032));
  const padX = Math.max(18, Math.round(width * 0.032));
  const padY = Math.max(16, Math.round(height * 0.028));

  ctx.save();
  ctx.globalAlpha = opacity;
  ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, "PingFang SC", "Segoe UI", sans-serif`;
  ctx.fillStyle = '#FFFFFF';
  ctx.shadowColor = 'rgba(0, 0, 0, 0.55)';
  ctx.shadowBlur = Math.max(4, Math.round(fontSize * 0.25));
  ctx.shadowOffsetX = 0;
  ctx.shadowOffsetY = Math.max(1, Math.round(fontSize * 0.06));

  if (position === 'center') {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, width * 0.5, height * 0.5);
  } else if (position === 'bottom-left') {
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText(text, padX, height - padY);
  } else {
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.fillText(text, width - padX, height - padY);
  }
  ctx.restore();
}

function canvasToBlob(
  canvas: HTMLCanvasElement,
  mimeType: string,
  quality: number
): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error(`Failed to encode exported canvas as ${mimeType}`));
      },
      mimeType,
      mimeType === 'image/png' ? undefined : quality
    );
  });
}

function probeImageDimensions(url: string): Promise<{ width: number; height: number }> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    if (!url.startsWith('data:') && !url.startsWith('blob:')) {
      img.crossOrigin = 'anonymous';
    }
    img.decoding = 'async';
    img.onload = () =>
      resolve({ width: img.naturalWidth || img.width || 1, height: img.naturalHeight || img.height || 1 });
    img.onerror = () => reject(new Error('无法读取原图尺寸'));
    img.src = url;
  });
}

/**
 * High-resolution WYSIWYG offline exporter with safe mobile memory limits & tiled PASS5 output:
 * - Respects GPU MAX_TEXTURE_SIZE and mobile canvas pixel area cap (~16.7MP on iOS).
 * - Runs PASS1..PASS4 once at safe working resolution, then tiles PASS5 whenever output exceeds
 *   `EXPORT_TILE_MAX_EDGE` (2048px) so the WebGL drawingBuffer stays lean while producing full-res output.
 */
export async function exportPhotoWithMetadata(
  photo: Pick<PhotoItem, 'originalUrl' | 'name'> & { originalBlob?: Blob | null },
  recipe: EditRecipe,
  aiAssets: PhotoAiAssets | null,
  options: ExportOptions
): Promise<ExportPhotoMetadata> {
  const ownedUrl = photo.originalBlob ? URL.createObjectURL(photo.originalBlob) : null;
  const sourceUrl = ownedUrl ?? photo.originalUrl;

  const deviceClass = detectDeviceClass();
  const maxTex = getMaxTextureSize();
  const limits = getExportLimits(deviceClass, maxTex);

  const glCanvas = document.createElement('canvas');
  let engine: CeiviEngine | null = null;
  const outCanvas = document.createElement('canvas');

  try {
    const nat = await probeImageDimensions(sourceUrl);
    const fullOut = outputSize(recipe.geometry, nat.width, nat.height, false);
    const { scale: workScale, capped: workCapped } = computeExportScale(
      nat.width,
      nat.height,
      limits,
      options.maxEdge || 0,
      Math.max(fullOut.w, fullOut.h)
    );
    const loadMaxEdge = Math.max(
      256,
      Math.min(limits.maxEdge, Math.round(Math.max(nat.width, nat.height) * workScale))
    );

    const safeOut = computeSafeExportDimensions(
      nat.width,
      nat.height,
      recipe,
      options.maxEdge || 0,
      MAX_SAFE_CANVAS_PIXELS,
      limits.maxEdge
    );

    engine = new CeiviEngine(glCanvas, { maxPreviewEdge: loadMaxEdge });
    await engine.loadImage(sourceUrl, { maxEdge: loadMaxEdge });
    if (aiAssets) {
      await engine.setAiAssets(aiAssets);
    }
    engine.setRecipe(recipe, {
      bypassEdits: false,
      showMaskOverlay: false,
      ignoreCrop: false,
    });
    await engine.waitForPendingAssets();

    const outW = safeOut.width;
    const outH = safeOut.height;
    outCanvas.width = outW;
    outCanvas.height = outH;
    const ctx = outCanvas.getContext('2d');
    if (!ctx) {
      throw new Error('Failed to create 2D export canvas context');
    }
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';

    const tileEdge = Math.min(EXPORT_TILE_MAX_EDGE, engine.getCapabilities().maxTextureSize);
    const needsTiling = outW > tileEdge || outH > tileEdge;

    if (needsTiling) {
      const prepared = engine.preparePassesForExport(recipe, {
        bypassEdits: false,
        showMaskOverlay: false,
        ignoreCrop: false,
      });
      if (!prepared) {
        throw new Error('导出渲染失败，请重试');
      }
      for (let ty = 0; ty < outH; ty += tileEdge) {
        const th = Math.min(tileEdge, outH - ty);
        for (let tx = 0; tx < outW; tx += tileEdge) {
          const tw = Math.min(tileEdge, outW - tx);
          engine.renderPass5Tile(outW, outH, tx, ty, tw, th);
          ctx.drawImage(glCanvas, 0, 0, tw, th, tx, ty, tw, th);
        }
      }
    } else {
      engine.renderNow();
      ctx.drawImage(glCanvas, 0, 0, outW, outH);
    }

    drawWatermark(ctx, outW, outH, options);

    const mimeType = FORMAT_MIME[options.format] ?? 'image/jpeg';
    const quality = Math.max(0.5, Math.min(1, (options.quality ?? 92) / 100));
    const blob = await canvasToBlob(outCanvas, mimeType, quality);

    return {
      blob,
      filename: buildExportFilename(photo.name, options.format),
      width: outW,
      height: outH,
      mimeType,
      capped: safeOut.capped || workCapped,
    };
  } finally {
    engine?.dispose(true);
    outCanvas.width = 0;
    outCanvas.height = 0;
    glCanvas.width = 0;
    glCanvas.height = 0;
    if (ownedUrl) URL.revokeObjectURL(ownedUrl);
  }
}

/**
 * Primary WYSIWYG photo exporter returning an encoded JPG/PNG/WebP Blob.
 */
export async function exportPhotoBlob(
  photo: Pick<PhotoItem, 'originalUrl' | 'name'> & { originalBlob?: Blob | null },
  recipe: EditRecipe,
  aiAssets: PhotoAiAssets | null,
  options: ExportOptions
): Promise<Blob> {
  const res = await exportPhotoWithMetadata(photo, recipe, aiAssets, options);
  return res.blob;
}

/** Save an exported Blob via the platform adapter (never touches DOM directly in business code). */
export function triggerBlobDownload(blob: Blob, filename: string): void {
  void platform.saveImage(blob, filename);
}
